"""
eval.py – Evaluation metrics using seqeval.

Provides :func:`compute_metrics` compatible with HF ``Trainer``, plus a
standalone CLI for post-training evaluation on a saved model + test set.

Key design points
-----------------
* **-100 filtering** – positions with ``label == IGNORE_INDEX`` (special
  tokens, continuation subwords) are stripped before passing to seqeval so
  they don't pollute precision / recall / F1.
* **Per-entity-type breakdown** – in addition to overall P / R / F1 /
  accuracy, per-type scores (e.g. ``f1_LOC``, ``precision_PER``) are
  returned so you can spot weak entity categories.
* **Standalone CLI** – you can evaluate a saved checkpoint against the
  tokenised test set without rerunning the full training script::

      uv run python -m src.eval
      uv run python -m src.eval --model-dir artifacts/models/distilbert-mm-en-ner-final
      uv run python -m src.eval --split test

Reference
---------
https://huggingface.co/docs/transformers/en/tasks/token_classification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    DATA_PROCESSED_DIR,
    FINAL_MODEL_DIR,
    IGNORE_INDEX,
    LABEL_LIST,
    LABEL_LIST_PATH,
    NUM_LABELS,
)


# ──────────────────────────────────────────────
# Lazy-load seqeval (avoid import cost when unused)
# ──────────────────────────────────────────────

_seqeval = None


def _get_seqeval():
    """Load the seqeval metric via the ``evaluate`` library (cached)."""
    global _seqeval
    if _seqeval is None:
        import evaluate

        _seqeval = evaluate.load("seqeval")
    return _seqeval


# ──────────────────────────────────────────────
# Core metric computation
# ──────────────────────────────────────────────


def compute_metrics(eval_preds: Any) -> Dict[str, float]:
    """Compute seqeval metrics — drop-in for ``Trainer(compute_metrics=...)``.

    Parameters
    ----------
    eval_preds : ``EvalPrediction``
        Namedtuple-like object with two fields:

        * ``predictions`` — ``np.ndarray`` of shape
          ``(batch, seq_len, num_labels)`` (raw logits).
        * ``label_ids``   — ``np.ndarray`` of shape ``(batch, seq_len)``
          with integer ground-truth label IDs (``-100`` for masked
          positions).

    Returns
    -------
    dict[str, float]
        Flat dictionary with overall metrics **and** per-entity-type
        scores.  Keys include at minimum:

        * ``precision``, ``recall``, ``f1``, ``accuracy`` — overall
        * ``f1_LOC``, ``precision_LOC``, ``recall_LOC``   — per type
        * ``f1_PER``, ``precision_PER``, ``recall_PER``   — …
        * (etc. for every entity type present in the predictions)
    """
    seqeval = _get_seqeval()
    predictions, labels = eval_preds

    # logits → predicted label IDs  (argmax over the label dimension)
    pred_ids = np.argmax(predictions, axis=2)

    # Build parallel lists of *string* labels, skipping -100 positions
    true_predictions: List[List[str]] = []
    true_labels: List[List[str]] = []

    for pred_seq, label_seq in zip(pred_ids, labels):
        seq_preds: List[str] = []
        seq_labels: List[str] = []
        for p, l in zip(pred_seq, label_seq):
            if l == IGNORE_INDEX:
                continue
            seq_preds.append(LABEL_LIST[p])
            seq_labels.append(LABEL_LIST[l])
        true_predictions.append(seq_preds)
        true_labels.append(seq_labels)

    results = seqeval.compute(
        predictions=true_predictions,
        references=true_labels,
    )

    # ── Flatten into a simple {str: float} dict ──
    flat: Dict[str, float] = {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

    # Per-entity-type breakdown  (seqeval returns dicts for each type)
    for key, val in results.items():
        if isinstance(val, dict) and "f1" in val:
            flat[f"f1_{key}"] = val["f1"]
            flat[f"precision_{key}"] = val["precision"]
            flat[f"recall_{key}"] = val["recall"]
            flat[f"number_{key}"] = val["number"]

    return flat


# ──────────────────────────────────────────────
# Detailed evaluation report (for post-training)
# ──────────────────────────────────────────────


def compute_detailed_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_list: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute a full evaluation report with per-entity-type tables.

    Unlike :func:`compute_metrics` (designed for ``Trainer``), this
    function accepts raw numpy arrays directly and returns the **full**
    seqeval results dict (including per-type support counts) plus the
    flattened version.

    Parameters
    ----------
    predictions:
        Shape ``(batch, seq_len, num_labels)`` — raw logits **or** shape
        ``(batch, seq_len)`` — already-argmaxed label IDs.
    labels:
        Shape ``(batch, seq_len)`` — ground-truth label IDs with ``-100``
        for masked positions.
    label_list:
        Optional override for label names.  Defaults to
        :data:`src.config.LABEL_LIST`.

    Returns
    -------
    dict
        ``{"overall": {...}, "per_type": {...}, "flat": {...}}``
    """
    seqeval = _get_seqeval()
    ll = label_list or LABEL_LIST

    # Handle both logits and pre-argmaxed inputs
    if predictions.ndim == 3:
        pred_ids = np.argmax(predictions, axis=2)
    else:
        pred_ids = predictions

    true_predictions: List[List[str]] = []
    true_labels: List[List[str]] = []

    for pred_seq, label_seq in zip(pred_ids, labels):
        seq_preds: List[str] = []
        seq_labels: List[str] = []
        for p, l in zip(pred_seq, label_seq):
            if l == IGNORE_INDEX:
                continue
            # Clamp to valid range in case of unexpected IDs
            p_idx = int(p) if 0 <= int(p) < len(ll) else 0
            l_idx = int(l) if 0 <= int(l) < len(ll) else 0
            seq_preds.append(ll[p_idx])
            seq_labels.append(ll[l_idx])
        true_predictions.append(seq_preds)
        true_labels.append(seq_labels)

    raw_results = seqeval.compute(
        predictions=true_predictions,
        references=true_labels,
    )

    # Separate overall from per-type
    overall = {
        "precision": raw_results["overall_precision"],
        "recall": raw_results["overall_recall"],
        "f1": raw_results["overall_f1"],
        "accuracy": raw_results["overall_accuracy"],
    }

    per_type: Dict[str, Dict[str, Any]] = {}
    for key, val in raw_results.items():
        if isinstance(val, dict):
            per_type[key] = val

    # Build flat version (same as compute_metrics output)
    flat: Dict[str, float] = dict(overall)
    for etype, scores in per_type.items():
        for metric_name in ("f1", "precision", "recall", "number"):
            if metric_name in scores:
                flat[f"{metric_name}_{etype}"] = scores[metric_name]

    return {
        "overall": overall,
        "per_type": per_type,
        "flat": flat,
    }


# ──────────────────────────────────────────────
# Pretty-printing
# ──────────────────────────────────────────────


def format_report(detailed: Dict[str, Any]) -> str:
    """Format the output of :func:`compute_detailed_metrics` as a readable table.

    Returns
    -------
    str
        Multi-line string ready for ``print()``.
    """
    lines: List[str] = []

    # Overall
    ov = detailed["overall"]
    lines.append("Overall Metrics")
    lines.append("─" * 50)
    lines.append(f"  Precision : {ov['precision']:.4f}")
    lines.append(f"  Recall    : {ov['recall']:.4f}")
    lines.append(f"  F1        : {ov['f1']:.4f}")
    lines.append(f"  Accuracy  : {ov['accuracy']:.4f}")
    lines.append("")

    # Per-type table
    per_type = detailed.get("per_type", {})
    if per_type:
        lines.append("Per-Entity-Type Breakdown")
        lines.append("─" * 50)
        header = f"  {'Entity':12s}  {'Prec':>8s}  {'Rec':>8s}  {'F1':>8s}  {'Support':>8s}"
        lines.append(header)
        lines.append("  " + "-" * 48)

        for etype in sorted(per_type.keys()):
            scores = per_type[etype]
            lines.append(
                f"  {etype:12s}  {scores['precision']:8.4f}  "
                f"{scores['recall']:8.4f}  {scores['f1']:8.4f}  "
                f"{scores['number']:8d}"
            )
        lines.append("")

    return "\n".join(lines)


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────


def main_cli() -> None:
    """CLI entry point: evaluate a saved model on the tokenised test set."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained NER model using seqeval"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help=(
            "Path to the saved model directory. "
            f"Defaults to {FINAL_MODEL_DIR}"
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Which dataset split to evaluate on (default: test)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for inference (default: 32)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write metrics as JSON",
    )
    args = parser.parse_args()

    # Lazy imports — only needed for CLI, not for Trainer usage
    import torch
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
    )

    from src.tokenize_align import get_tokenizer, tokenize_dataset

    print("=" * 60)
    print("  NEA Model Evaluation")
    print("=" * 60)

    # ── Load label list ──
    label_list = LABEL_LIST
    if LABEL_LIST_PATH.exists():
        with open(LABEL_LIST_PATH, "r", encoding="utf-8") as fh:
            label_list = json.load(fh)
        print(f"Label list loaded from {LABEL_LIST_PATH}")
    print(f"Labels ({len(label_list)}): {label_list}")

    # ── Load model ──
    model_dir = args.model_dir or str(FINAL_MODEL_DIR)
    print(f"\nLoading model from {model_dir} …")
    tokenizer = get_tokenizer(checkpoint=model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device: {device}")

    # ── Load dataset ──
    tokenized_path = DATA_PROCESSED_DIR / "mm_en_ner_tokenized"
    raw_path = DATA_PROCESSED_DIR / "mm_en_ner"

    if tokenized_path.exists():
        print(f"\nLoading tokenised dataset from {tokenized_path} …")
        tok_dd = load_from_disk(str(tokenized_path))
    elif raw_path.exists():
        print(f"\nTokenised dataset not found. Tokenizing from {raw_path} …")
        dd = load_from_disk(str(raw_path))
        tok_dd = tokenize_dataset(dd, tokenizer)
    else:
        print(
            f"\n✗ No dataset found at {raw_path} or {tokenized_path}.\n"
            "  Run  uv run python -m src.data_prep  first."
        )
        return

    if args.split not in tok_dd:
        print(f"\n✗ Split '{args.split}' not found. Available: {list(tok_dd.keys())}")
        return

    eval_dataset = tok_dd[args.split]
    print(f"Evaluating on '{args.split}' split: {len(eval_dataset)} samples")

    # ── Collate and run inference ──
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer, return_tensors="pt"
    )

    # Collect all predictions and labels
    all_predictions: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    # Process in batches
    eval_dataset.set_format("torch")
    dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    print(f"Running inference ({len(dataloader)} batches, batch_size={args.batch_size}) …")

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            labels_batch = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            logits = outputs.logits.cpu().numpy()

            all_predictions.append(logits)
            all_labels.append(labels_batch)

            if (batch_idx + 1) % 10 == 0 or batch_idx == len(dataloader) - 1:
                print(f"  Batch {batch_idx + 1}/{len(dataloader)}")

    # Pad arrays to the same seq_len before stacking (batches may differ)
    max_seq_len = max(p.shape[1] for p in all_predictions)
    num_labels = all_predictions[0].shape[2]

    padded_preds: List[np.ndarray] = []
    padded_labels: List[np.ndarray] = []

    for pred_batch, label_batch in zip(all_predictions, all_labels):
        batch_size, seq_len, _ = pred_batch.shape
        if seq_len < max_seq_len:
            pad_width = max_seq_len - seq_len
            pred_batch = np.pad(
                pred_batch,
                ((0, 0), (0, pad_width), (0, 0)),
                constant_values=0.0,
            )
            label_batch = np.pad(
                label_batch,
                ((0, 0), (0, pad_width)),
                constant_values=IGNORE_INDEX,
            )
        padded_preds.append(pred_batch)
        padded_labels.append(label_batch)

    predictions_all = np.concatenate(padded_preds, axis=0)
    labels_all = np.concatenate(padded_labels, axis=0)

    # ── Compute metrics ──
    print("\nComputing metrics …")
    detailed = compute_detailed_metrics(
        predictions_all, labels_all, label_list=label_list
    )

    print()
    print(format_report(detailed))

    # ── Optionally save to JSON ──
    output_path = args.output_json
    if output_path is None:
        # Default: save next to the model
        output_path = str(Path(model_dir) / f"eval_{args.split}_metrics.json")

    def _json_default(obj):
        """Handle numpy int/float types that stdlib json can't serialize."""
        import numpy as _np
        if isinstance(obj, (_np.integer,)):
            return int(obj)
        if isinstance(obj, (_np.floating,)):
            return float(obj)
        if isinstance(obj, _np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "split": args.split,
                "num_samples": len(eval_dataset),
                "model_dir": model_dir,
                "overall": detailed["overall"],
                "per_type": detailed["per_type"],
            },
            fh,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
    print(f"Metrics saved → {output_path}")
    print("\n✓ Evaluation complete.")


if __name__ == "__main__":
    main_cli()
