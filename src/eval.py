"""
eval.py – Evaluation metrics using seqeval (fast, no HF Hub dependency).

Provides :func:`compute_metrics` compatible with HF ``Trainer``, plus a
standalone CLI for post-training evaluation on a saved model + test set.

Key design points
-----------------
* **Direct seqeval import** – uses ``seqeval.metrics`` directly instead of
  ``evaluate.load("seqeval")``, eliminating a HF Hub download on first
  call.  The ``seqeval`` package is already a local dependency.
* **Vectorised label extraction** – NumPy boolean masking replaces nested
  Python ``for`` loops (420K+ iterations → single vectorised op per
  sample), giving a dramatic speedup on the Trainer eval step.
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

Performance comparison
----------------------
+-----------------------------------+--------------------------------------+------------------------------------------+
| Before (slow)                     | After (fast)                         | Why                                      |
+===================================+======================================+==========================================+
| ``evaluate.load("seqeval")``      | ``from seqeval.metrics import ...``  | No HF Hub download on first eval         |
+-----------------------------------+--------------------------------------+------------------------------------------+
| ``for p, l in zip(pred, label)``  | ``mask = labels[i] != IGNORE_INDEX`` | NumPy boolean indexing replaces 420K+    |
|                                   | ``pred_ids[i][mask]``                | Python iterations with one vectorised op |
+-----------------------------------+--------------------------------------+------------------------------------------+
| ``LABEL_LIST[p]`` in a loop       | ``_LABEL_ARRAY[p_valid].tolist()``   | NumPy fancy indexing for int→str         |
+-----------------------------------+--------------------------------------+------------------------------------------+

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
from seqeval.metrics import (
    accuracy_score as seqeval_accuracy_score,
    classification_report as seqeval_classification_report,
    f1_score as seqeval_f1_score,
    precision_score as seqeval_precision_score,
    recall_score as seqeval_recall_score,
)
from seqeval.scheme import IOB2

from src.config import (
    DATA_PROCESSED_DIR,
    FINAL_MODEL_DIR,
    IGNORE_INDEX,
    LABEL_LIST,
    LABEL_LIST_PATH,
    NUM_LABELS,
)

# ──────────────────────────────────────────────
# Pre-built numpy array for vectorised int→str label conversion
# ──────────────────────────────────────────────

_LABEL_ARRAY: np.ndarray = np.array(LABEL_LIST, dtype=object)


# ──────────────────────────────────────────────
# Vectorised helpers
# ──────────────────────────────────────────────


def _extract_valid_labels(
    pred_ids: np.ndarray,
    label_ids: np.ndarray,
    label_array: np.ndarray,
) -> Tuple[List[List[str]], List[List[str]]]:
    """Convert 2-D integer arrays to parallel lists of string labels, fast.

    Uses NumPy boolean masking to skip ``IGNORE_INDEX`` positions and
    fancy indexing for int→string conversion — no Python-level inner loop.

    Parameters
    ----------
    pred_ids:
        Shape ``(batch, seq_len)`` — predicted label IDs (already argmaxed).
    label_ids:
        Shape ``(batch, seq_len)`` — ground-truth label IDs with ``-100``
        for masked positions.
    label_array:
        1-D object array of label strings, indexed by label ID.

    Returns
    -------
    tuple[list[list[str]], list[list[str]]]
        ``(true_predictions, true_labels)`` — parallel per-sentence lists
        of string labels with masked positions removed.
    """
    batch_size = pred_ids.shape[0]
    true_predictions: List[List[str]] = []
    true_labels: List[List[str]] = []

    for i in range(batch_size):
        # Boolean mask: True where label is NOT the ignore index
        mask = label_ids[i] != IGNORE_INDEX

        # Fancy-index the valid positions and clamp to valid range
        p_valid = pred_ids[i][mask]
        l_valid = label_ids[i][mask]

        # Clamp out-of-range IDs to 0 (safety net)
        np.clip(p_valid, 0, len(label_array) - 1, out=p_valid)
        np.clip(l_valid, 0, len(label_array) - 1, out=l_valid)

        # Vectorised int → string via numpy fancy indexing, then .tolist()
        true_predictions.append(label_array[p_valid].tolist())
        true_labels.append(label_array[l_valid].tolist())

    return true_predictions, true_labels


# ──────────────────────────────────────────────
# Core metric computation (seqeval direct)
# ──────────────────────────────────────────────


def _compute_seqeval_results(
    true_predictions: List[List[str]],
    true_labels: List[List[str]],
) -> Dict[str, Any]:
    """Run seqeval metrics directly and return a unified results dict.

    Mirrors the structure returned by ``evaluate.load("seqeval").compute()``
    so downstream code doesn't need to change.

    Returns
    -------
    dict
        Keys: ``overall_precision``, ``overall_recall``, ``overall_f1``,
        ``overall_accuracy``, plus per-entity-type dicts like
        ``{"LOC": {"precision": ..., "recall": ..., "f1": ..., "number": ...}, ...}``.
    """
    overall_precision = seqeval_precision_score(
        true_labels, true_predictions, mode="strict", scheme=IOB2, zero_division=0,
    )
    overall_recall = seqeval_recall_score(
        true_labels, true_predictions, mode="strict", scheme=IOB2, zero_division=0,
    )
    overall_f1 = seqeval_f1_score(
        true_labels, true_predictions, mode="strict", scheme=IOB2, zero_division=0,
    )
    overall_accuracy = seqeval_accuracy_score(true_labels, true_predictions)

    results: Dict[str, Any] = {
        "overall_precision": overall_precision,
        "overall_recall": overall_recall,
        "overall_f1": overall_f1,
        "overall_accuracy": overall_accuracy,
    }

    # Per-entity-type breakdown via classification_report as dict
    report_str = seqeval_classification_report(
        true_labels, true_predictions,
        mode="strict", scheme=IOB2, zero_division=0, output_dict=True,
    )

    # seqeval's output_dict=True returns e.g.:
    #   {"LOC": {"precision": .., "recall": .., "f1-score": .., "support": ..}, ...}
    # plus "micro avg", "macro avg", "weighted avg" keys.
    # We normalise the per-type dicts to use "f1" and "number" for
    # backward-compatibility with the evaluate library's output format.
    skip_keys = {"micro avg", "macro avg", "weighted avg"}
    for entity_type, scores in report_str.items():
        if entity_type in skip_keys:
            continue
        if not isinstance(scores, dict):
            continue
        results[entity_type] = {
            "precision": scores.get("precision", 0.0),
            "recall": scores.get("recall", 0.0),
            "f1": scores.get("f1-score", 0.0),
            "number": int(scores.get("support", 0)),
        }

    return results


# ──────────────────────────────────────────────
# Trainer-compatible compute_metrics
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
    predictions, labels = eval_preds

    # logits → predicted label IDs  (argmax over the label dimension)
    pred_ids = np.argmax(predictions, axis=2)

    # Vectorised extraction of valid (non-masked) string labels
    true_predictions, true_labels = _extract_valid_labels(
        pred_ids, labels, _LABEL_ARRAY,
    )

    results = _compute_seqeval_results(true_predictions, true_labels)

    # ── Flatten into a simple {str: float} dict ──
    flat: Dict[str, float] = {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

    # Per-entity-type breakdown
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
    ll = label_list or LABEL_LIST
    label_array = np.array(ll, dtype=object)

    # Handle both logits and pre-argmaxed inputs
    if predictions.ndim == 3:
        pred_ids = np.argmax(predictions, axis=2)
    else:
        pred_ids = predictions

    # Vectorised extraction
    true_predictions, true_labels = _extract_valid_labels(
        pred_ids, labels, label_array,
    )

    results = _compute_seqeval_results(true_predictions, true_labels)

    # Separate overall from per-type
    overall = {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

    per_type: Dict[str, Dict[str, Any]] = {}
    for key, val in results.items():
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
    tokenizer = get_tokenizer()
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
    num_labels_dim = all_predictions[0].shape[2]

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
