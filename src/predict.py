"""
predict.py – Inference pipeline for the trained Myanmar+English NER model.

Two inference modes
-------------------
1. **Pipeline mode** – uses HF ``pipeline("ner", ...)`` for quick one-shot
   predictions.  Simple but gives less control over Myanmar pre-tokenisation.

2. **Manual mode** (recommended for Myanmar+English) – applies the same
   pre-tokenisation used during training, runs the model forward pass, and
   maps subword predictions back to original tokens via ``word_ids()``.
   This ensures Myanmar syllable boundaries are respected.

Both modes include BIO span reconstruction that converts per-token labels
into structured entity spans with type, surface text, and token offsets.

Usage
-----
::

    # Single sentence
    uv run python -m src.predict --text "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည်"

    # Interactive REPL
    uv run python -m src.predict --interactive

    # Pipeline mode (simpler, less Myanmar-aware)
    uv run python -m src.predict --text "..." --mode pipeline

    # Custom model directory
    uv run python -m src.predict --model-dir artifacts/models/my-checkpoint

Reference
---------
https://huggingface.co/docs/transformers/en/tasks/token_classification
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    pipeline,
)

from src.config import (
    FINAL_MODEL_DIR,
    IGNORE_INDEX,
    LABEL_LIST,
    LABEL_LIST_PATH,
    MAX_LENGTH,
)
from src.utils import bio_decode, normalise_text, tokenise_sentence


# ──────────────────────────────────────────────
# Model / tokenizer loading
# ──────────────────────────────────────────────


def load_model(
    model_dir: Optional[str] = None,
) -> Tuple[PreTrainedTokenizerBase, AutoModelForTokenClassification, List[str]]:
    """Load the tokenizer, model, and label list from a saved directory.

    Parameters
    ----------
    model_dir:
        Path to the directory containing saved model weights, tokenizer
        files, and (optionally) ``label_list.json``.  Defaults to
        :data:`src.config.FINAL_MODEL_DIR`.

    Returns
    -------
    tuple[PreTrainedTokenizerBase, AutoModelForTokenClassification, list[str]]
        ``(tokenizer, model, label_list)`` — model is already in eval mode.
    """
    model_path = Path(model_dir) if model_dir else FINAL_MODEL_DIR

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_path}\n"
            "  Have you trained a model yet?\n"
            "  Run:  uv run python -m src.train --demo"
        )

    # Load tokenizer from the canonical HF model name — the vocabulary
    # doesn't change during fine-tuning, and loading from a locally-saved
    # tokenizer.json triggers a spurious "incorrect regex pattern" warning
    # in transformers >= 4.57.
    from src.config import MODEL_CHECKPOINT
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    assert tokenizer.is_fast, (
        f"Tokenizer for {MODEL_CHECKPOINT} is not a fast tokenizer. "
        "word_ids() requires a fast (Rust-backed) tokenizer. "
        "Install `sentencepiece` and `protobuf` and retry."
    )
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    model.eval()

    # Load label list — check model dir first, then shared location, then config
    label_list = LABEL_LIST
    for ll_path in [model_path / "label_list.json", LABEL_LIST_PATH]:
        if ll_path.exists():
            with open(ll_path, "r", encoding="utf-8") as fh:
                label_list = json.load(fh)
            break

    return tokenizer, model, label_list


# ──────────────────────────────────────────────
# Pipeline mode (simplest, less Myanmar-aware)
# ──────────────────────────────────────────────


def predict_pipeline(
    text: str,
    model_dir: Optional[str] = None,
    aggregation_strategy: str = "simple",
) -> List[Dict[str, Any]]:
    """Run NER using the HuggingFace ``pipeline("ner", ...)``.

    This is the simplest inference path.  It handles tokenisation
    internally but does **not** use the Myanmar syllable pre-tokeniser,
    so entity boundaries in Myanmar text may be less precise.

    Parameters
    ----------
    text:
        Raw input text (any mix of Myanmar + English).
    model_dir:
        Path to saved model.  Defaults to :data:`FINAL_MODEL_DIR`.
    aggregation_strategy:
        How to aggregate subword predictions into word-level entities.
        Options: ``"none"``, ``"simple"``, ``"first"``, ``"average"``,
        ``"max"``.

    Returns
    -------
    list[dict]
        Each dict has keys like ``entity_group``, ``score``, ``word``,
        ``start``, ``end`` (character offsets into *text*).
    """
    model_path = str(Path(model_dir) if model_dir else FINAL_MODEL_DIR)
    ner_pipe = pipeline(
        "ner",
        model=model_path,
        aggregation_strategy=aggregation_strategy,
    )
    return ner_pipe(normalise_text(text))


# ──────────────────────────────────────────────
# Manual mode (recommended for Myanmar+English)
# ──────────────────────────────────────────────


def predict_manual(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    model: AutoModelForTokenClassification,
    label_list: List[str],
    max_length: int = MAX_LENGTH,
) -> Tuple[List[str], List[str], List[dict]]:
    """Run NER with full control over pre-tokenisation and alignment.

    Processing steps:

    1. Normalise text (NFC).
    2. Pre-tokenise with the Myanmar+English syllable/word tokeniser
       (same tokenisation used during training).
    3. Subword-tokenise with ``is_split_into_words=True``.
    4. Run the model forward pass to get logits.
    5. ``argmax`` → predicted label IDs per subword.
    6. Map predictions back to **original** tokens via ``word_ids()`` —
       only the first subword's prediction is kept per original token.
    7. Decode BIO sequences into structured entity spans.

    Parameters
    ----------
    text:
        Raw input text (Myanmar, English, or mixed).
    tokenizer:
        The subword tokenizer (same one used during training).
    model:
        The trained token-classification model (already in eval mode).
    label_list:
        List of label names, indexed by label ID.
    max_length:
        Maximum subword sequence length (should match training config).

    Returns
    -------
    tuple[list[str], list[str], list[dict]]
        ``(tokens, labels, spans)`` where:

        - *tokens* — original pre-tokens from the Myanmar+English tokeniser
        - *labels* — predicted BIO label strings (same length as *tokens*)
        - *spans*  — decoded entity spans (see :func:`src.utils.bio_decode`)
    """
    # 1. Normalise
    text = normalise_text(text)

    # 2. Pre-tokenise (Myanmar → syllables, English → words)
    tokens = tokenise_sentence(text)
    if not tokens:
        return [], [], []

    # 3. Subword tokenise
    device = next(model.parameters()).device
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    # 4. Forward pass
    with torch.no_grad():
        logits = model(**encoded).logits  # (1, seq_len, num_labels)

    # 5. Argmax → predicted label IDs per subword position
    pred_ids: List[int] = torch.argmax(logits, dim=2)[0].cpu().tolist()

    # Also extract confidence scores for the predicted labels
    probs = torch.softmax(logits, dim=2)[0].cpu()
    pred_confidences: List[float] = [
        probs[i, pred_ids[i]].item() for i in range(len(pred_ids))
    ]

    # 6. Align subword predictions back to original tokens via word_ids()
    word_ids: List[Optional[int]] = encoded["input_ids"]  # placeholder, re-derive below
    # Re-run tokenizer on CPU without tensors to access word_ids()
    encoded_for_alignment = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    word_ids_list: List[Optional[int]] = encoded_for_alignment.word_ids(
        batch_index=0
    )

    # For each original token, take the prediction from the FIRST subword
    aligned_labels: List[str] = ["O"] * len(tokens)
    aligned_scores: List[float] = [0.0] * len(tokens)
    seen_word_ids: set[int] = set()

    for subword_idx, word_idx in enumerate(word_ids_list):
        if word_idx is None:
            # [CLS], [SEP], or padding — skip
            continue
        if word_idx not in seen_word_ids:
            # First subword of this original token — take its prediction
            pred_label_id = pred_ids[subword_idx]
            if 0 <= pred_label_id < len(label_list):
                aligned_labels[word_idx] = label_list[pred_label_id]
            else:
                aligned_labels[word_idx] = "O"
            aligned_scores[word_idx] = pred_confidences[subword_idx]
            seen_word_ids.add(word_idx)

    # 7. BIO span decode
    spans = bio_decode(tokens, aligned_labels)

    # Enrich spans with confidence scores (average over span tokens)
    for span in spans:
        span_scores = aligned_scores[span["start"] : span["end"]]
        span["confidence"] = (
            sum(span_scores) / len(span_scores) if span_scores else 0.0
        )

    return tokens, aligned_labels, spans


# ──────────────────────────────────────────────
# Batch prediction
# ──────────────────────────────────────────────


def predict_batch(
    texts: List[str],
    tokenizer: PreTrainedTokenizerBase,
    model: AutoModelForTokenClassification,
    label_list: List[str],
    max_length: int = MAX_LENGTH,
) -> List[Tuple[List[str], List[str], List[dict]]]:
    """Run NER on multiple texts.

    This is a simple loop wrapper around :func:`predict_manual`.  For
    truly high-throughput inference, consider batched forward passes with
    padding — but for most NER workloads this is sufficient.

    Parameters
    ----------
    texts:
        List of raw input texts.

    Returns
    -------
    list[tuple[list[str], list[str], list[dict]]]
        One ``(tokens, labels, spans)`` tuple per input text.
    """
    results = []
    for text in texts:
        result = predict_manual(
            text,
            tokenizer=tokenizer,
            model=model,
            label_list=label_list,
            max_length=max_length,
        )
        results.append(result)
    return results


# ──────────────────────────────────────────────
# Pretty-printing
# ──────────────────────────────────────────────


def format_result(
    tokens: List[str],
    labels: List[str],
    spans: List[dict],
    show_all_tokens: bool = True,
) -> str:
    """Format prediction results for terminal display.

    Parameters
    ----------
    tokens:
        Original pre-tokens.
    labels:
        Predicted BIO labels (same length as *tokens*).
    spans:
        Decoded entity spans from :func:`bio_decode`.
    show_all_tokens:
        If ``True``, print every token with its label.  If ``False``,
        only show entity tokens and a summary.

    Returns
    -------
    str
        Multi-line formatted string ready for ``print()``.
    """
    lines: List[str] = []

    if show_all_tokens:
        lines.append("Token-level predictions:")
        lines.append("─" * 50)
        for tok, lbl in zip(tokens, labels):
            if lbl == "O":
                lines.append(f"    {tok:25s}  {lbl}")
            else:
                lines.append(f"  → {tok:25s}  {lbl}")
        lines.append("")

    if spans:
        lines.append("Entity spans:")
        lines.append("─" * 50)
        for sp in spans:
            conf_str = ""
            if "confidence" in sp:
                conf_str = f"  (conf: {sp['confidence']:.3f})"
            lines.append(
                f'  [{sp["entity"]:4s}]  "{sp["text"]}"'
                f"  tokens[{sp['start']}:{sp['end']}]{conf_str}"
            )
    else:
        lines.append("  (no entities detected)")

    return "\n".join(lines)


def format_spans_json(spans: List[dict]) -> str:
    """Format entity spans as a JSON string."""
    # Strip confidence floats to 4 decimals for readability
    clean = []
    for sp in spans:
        entry = dict(sp)
        if "confidence" in entry:
            entry["confidence"] = round(entry["confidence"], 4)
        clean.append(entry)
    return json.dumps(clean, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────
# Demo texts
# ──────────────────────────────────────────────

_DEMO_TEXTS = [
    "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည်",
    "Aung San Suu Kyi visited Mandalay yesterday",
    "KBZ ဘဏ် သည် မန္တလေး တွင် ရုံးခွဲ ဖွင့်လှစ် ခဲ့ သည်",
    "Microsoft and UNDP signed an agreement in Naypyidaw",
    "ပုဂံ နှင့် Inle Lake သည် ခရီးသွား အများဆုံး နေရာများ ဖြစ်သည်",
]


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────


def main() -> None:
    """CLI entry point for NER inference."""
    parser = argparse.ArgumentParser(
        description="Run NER inference on Myanmar+English text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  uv run python -m src.predict --text "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည်"\n'
            "  uv run python -m src.predict --interactive\n"
            "  uv run python -m src.predict --mode pipeline --text \"test sentence\"\n"
            "  uv run python -m src.predict  # runs demo texts"
        ),
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to run NER on",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter interactive REPL mode",
    )
    parser.add_argument(
        "--mode",
        choices=["manual", "pipeline"],
        default="manual",
        help="Inference mode: 'manual' (recommended) or 'pipeline' (default: manual)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help=f"Path to saved model directory (default: {FINAL_MODEL_DIR})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output entity spans as JSON instead of formatted text",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Only show entity spans, not all token labels",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  NEA NER Inference")
    print("=" * 60)

    # ── Load model ──
    try:
        tokenizer, model, label_list = load_model(args.model_dir)
    except FileNotFoundError as exc:
        print(f"\n✗ {exc}", file=sys.stderr)
        sys.exit(1)

    model_dir_display = args.model_dir or str(FINAL_MODEL_DIR)
    print(f"\nModel loaded from: {model_dir_display}")
    print(f"Labels ({len(label_list)}): {label_list}")

    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device: {device}")
    print(f"Mode: {args.mode}\n")

    # ── Dispatch based on CLI arguments ──

    if args.text:
        _run_single(args, tokenizer, model, label_list)

    elif args.interactive:
        _run_interactive(args, tokenizer, model, label_list)

    else:
        # No text and not interactive → run demo texts
        _run_demo(args, tokenizer, model, label_list)


def _run_single(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerBase,
    model: AutoModelForTokenClassification,
    label_list: List[str],
) -> None:
    """Process a single --text argument."""
    text = args.text

    if args.mode == "pipeline":
        results = predict_pipeline(text, model_dir=args.model_dir)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
        else:
            print("Pipeline results:")
            print("─" * 50)
            for ent in results:
                print(f"  [{ent.get('entity_group', ent.get('entity', '?')):4s}]  "
                      f"\"{ent.get('word', '')}\"  "
                      f"score={ent.get('score', 0):.3f}")
    else:
        tokens, labels, spans = predict_manual(
            text, tokenizer, model, label_list
        )
        if args.json:
            print(format_spans_json(spans))
        else:
            print(format_result(tokens, labels, spans, show_all_tokens=not args.compact))


def _run_interactive(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerBase,
    model: AutoModelForTokenClassification,
    label_list: List[str],
) -> None:
    """Interactive REPL mode."""
    print("Interactive NER mode.  Commands:")
    print("  Type a sentence to run NER")
    print("  :json     — toggle JSON output")
    print("  :compact  — toggle compact display")
    print("  :mode     — toggle manual/pipeline mode")
    print("  :quit     — exit")
    print()

    json_output = args.json
    compact = args.compact
    mode = args.mode

    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not text:
            continue

        # Commands
        if text.lower() in (":quit", ":q", ":exit", "quit", "exit"):
            print("Goodbye!")
            break
        if text.lower() == ":json":
            json_output = not json_output
            print(f"  JSON output: {'ON' if json_output else 'OFF'}")
            continue
        if text.lower() == ":compact":
            compact = not compact
            print(f"  Compact display: {'ON' if compact else 'OFF'}")
            continue
        if text.lower() == ":mode":
            mode = "pipeline" if mode == "manual" else "manual"
            print(f"  Mode: {mode}")
            continue

        # Run inference
        if mode == "pipeline":
            results = predict_pipeline(text, model_dir=args.model_dir)
            if json_output:
                print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
            else:
                for ent in results:
                    print(f"  [{ent.get('entity_group', ent.get('entity', '?')):4s}]  "
                          f"\"{ent.get('word', '')}\"  "
                          f"score={ent.get('score', 0):.3f}")
        else:
            tokens, labels, spans = predict_manual(
                text, tokenizer, model, label_list
            )
            if json_output:
                print(format_spans_json(spans))
            else:
                print(format_result(tokens, labels, spans, show_all_tokens=not compact))

        print()


def _run_demo(
    args: argparse.Namespace,
    tokenizer: PreTrainedTokenizerBase,
    model: AutoModelForTokenClassification,
    label_list: List[str],
) -> None:
    """Run demo texts when no --text or --interactive is given."""
    print("Running on demo texts …\n")

    for i, text in enumerate(_DEMO_TEXTS):
        print(f"[{i + 1}/{len(_DEMO_TEXTS)}] Input: {text}")
        print()

        if args.mode == "pipeline":
            results = predict_pipeline(text, model_dir=args.model_dir)
            if args.json:
                print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
            else:
                for ent in results:
                    print(f"  [{ent.get('entity_group', ent.get('entity', '?')):4s}]  "
                          f"\"{ent.get('word', '')}\"  "
                          f"score={ent.get('score', 0):.3f}")
        else:
            tokens, labels, spans = predict_manual(
                text, tokenizer, model, label_list
            )
            if args.json:
                print(format_spans_json(spans))
            else:
                print(format_result(
                    tokens, labels, spans, show_all_tokens=not args.compact
                ))

        print()
        print("═" * 60)
        print()

    print("✓ Demo complete.  Use --text or --interactive for custom input.")


if __name__ == "__main__":
    main()
