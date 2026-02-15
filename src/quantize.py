"""
quantize.py – Post-training model compression for the fine-tuned NER model.

Three compression / quantization backends are supported:

1. **FP16 half-precision** (``--method fp16``)  ← **recommended default**
   - Converts all model weights from FP32 to FP16 (half precision).
   - Zero extra dependencies, works on both CPU and GPU.
   - Exact 2× size reduction (e.g. 1.08 GB → 540 MB).
   - Negligible accuracy degradation — DeBERTa's disentangled attention
     is numerically stable in fp16 (training already uses fp16 via AMP).

2. **ONNX Runtime quantization** (``--method onnx``)
   - Exports the model to ONNX, then applies dynamic INT8 quantization
     via ``optimum`` / ``onnxruntime``.
   - Cross-platform, production-grade, supports both CPU and GPU runtimes.
   - Requires: ``pip install optimum[onnxruntime] onnxruntime``
     (declared in ``pyproject.toml`` under ``[project.optional-dependencies.onnx]``).

3. **PyTorch dynamic INT8 quantization** (``--method torch-int8``)
   - ⚠ **NOT recommended for DeBERTa** — the disentangled attention
     mechanism is extremely sensitive to INT8 quantization of Linear
     layers, causing predictions to collapse to all-O.  Included only
     for architectures where it works (e.g. DistilBERT, BERT).

Usage
-----
::

    # FP16 conversion (recommended, no extra deps)
    uv run python -m src.quantize --method fp16 --verify

    # FP16 with custom model directory
    uv run python -m src.quantize --method fp16 \\
        --model-dir artifacts/models/mdeberta-v3-mm-en-ner-final

    # Evaluate quantized model on test set
    uv run python -m src.quantize --method fp16 --eval

    # ONNX Runtime quantization (requires optimum + onnxruntime)
    uv run python -m src.quantize --method onnx --verify

    # Latency benchmark
    uv run python -m src.quantize --benchmark

Reference
---------
- PyTorch FP16: https://pytorch.org/docs/stable/generated/torch.Tensor.half.html
- ONNX Runtime + Optimum:
  https://huggingface.co/docs/optimum/onnxruntime/usage_guides/quantization
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.config import (
    FINAL_MODEL_DIR,
    IGNORE_INDEX,
    LABEL_LIST,
    LABEL_LIST_PATH,
    MAX_LENGTH,
    MODEL_CHECKPOINT,
    ONNX_MODEL_DIR,
    QUANTIZED_MODEL_DIR,
)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _dir_size_mb(path: Path) -> float:
    """Return total size of all files under *path* in megabytes."""
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 * 1024)


def _load_label_list(model_dir: Path) -> List[str]:
    """Load label list from model dir, shared path, or fall back to config."""
    for candidate in [model_dir / "label_list.json", LABEL_LIST_PATH]:
        if candidate.exists():
            with open(candidate, "r", encoding="utf-8") as fh:
                return json.load(fh)
    return list(LABEL_LIST)


def _sample_texts() -> List[str]:
    """Return a few sample sentences for verification."""
    return [
        "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည်",
        "Aung San Suu Kyi visited Mandalay yesterday",
        "KBZ ဘဏ် သည် မန္တလေး တွင် ရုံးခွဲ ဖွင့်လှစ် ခဲ့ သည်",
    ]


def _run_inference_on_tokens(
    model: torch.nn.Module,
    tokenizer: Any,
    tokens: List[str],
    label_list: List[str],
    device: torch.device,
) -> Tuple[List[str], List[str]]:
    """Run inference on pre-tokenised input and return (tokens, aligned_labels)."""
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits

    pred_ids = torch.argmax(logits, dim=2)[0].cpu().tolist()

    # Re-derive word_ids on CPU for alignment
    encoded_cpu = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )
    word_ids = encoded_cpu.word_ids(batch_index=0)

    aligned = ["O"] * len(tokens)
    seen: set = set()
    for sw_idx, w_idx in enumerate(word_ids):
        if w_idx is not None and w_idx not in seen:
            pid = pred_ids[sw_idx]
            if 0 <= pid < len(label_list):
                aligned[w_idx] = label_list[pid]
            seen.add(w_idx)

    return tokens, aligned


# ──────────────────────────────────────────────
# FP16 half-precision conversion  (RECOMMENDED)
# ──────────────────────────────────────────────


def quantize_fp16(
    model_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verify: bool = False,
) -> Path:
    """Convert model weights from FP32 to FP16 (half precision).

    This is the **recommended** compression method for DeBERTa-family
    models.  FP16 is safe because:
      - Training already used fp16 via AMP (mixed precision).
      - DeBERTa's disentangled attention is numerically stable in fp16.
      - Exact 2× size reduction with negligible quality loss.

    Parameters
    ----------
    model_dir:
        Directory containing the trained FP32 model.  Defaults to
        :data:`FINAL_MODEL_DIR`.
    output_dir:
        Where to save the FP16 model.  Defaults to
        :data:`QUANTIZED_MODEL_DIR`.
    verify:
        If ``True``, run a quick sanity-check inference after conversion.

    Returns
    -------
    Path
        The directory containing the FP16 model.
    """
    model_dir = model_dir or FINAL_MODEL_DIR
    output_dir = output_dir or QUANTIZED_MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  FP16 Half-Precision Conversion")
    print("=" * 60)

    # ── Load original model ─────────────────────────
    print(f"\n▸ Loading FP32 model from {model_dir} …")
    model = AutoModelForTokenClassification.from_pretrained(
        str(model_dir), use_safetensors=True,
    )
    model.eval()

    original_size = _dir_size_mb(model_dir)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Original model directory size: {original_size:.1f} MB")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Original dtype: {next(model.parameters()).dtype}")

    # ── Convert to FP16 ─────────────────────────────
    print("\n▸ Converting weights to FP16 (half precision) …")
    t0 = time.perf_counter()
    model_fp16 = model.half()
    elapsed = time.perf_counter() - t0
    print(f"  Conversion completed in {elapsed:.3f}s")
    print(f"  New dtype: {next(model_fp16.parameters()).dtype}")

    # ── Save FP16 model ─────────────────────────────
    print(f"\n▸ Saving FP16 model to {output_dir} …")
    model_fp16.save_pretrained(str(output_dir))

    # Save tokenizer
    print("  Saving tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    tokenizer.save_pretrained(str(output_dir))

    # Save label list
    label_list = _load_label_list(model_dir)
    label_list_path = output_dir / "label_list.json"
    with open(label_list_path, "w", encoding="utf-8") as fh:
        json.dump(label_list, fh, ensure_ascii=False, indent=2)

    # Compute sizes and save metadata
    fp16_size = _dir_size_mb(output_dir)
    meta = {
        "method": "fp16_half_precision",
        "source_model_dir": str(model_dir),
        "dtype": "float16",
        "total_params": total_params,
        "original_size_mb": round(original_size, 2),
        "fp16_size_mb": round(fp16_size, 2),
        "compression_ratio": (
            round(original_size / fp16_size, 2) if fp16_size > 0 else 0
        ),
    }
    meta_path = output_dir / "quantization_meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print(f"\n  FP16 model directory size: {fp16_size:.1f} MB")
    print(f"  Compression ratio: {meta['compression_ratio']:.2f}×")
    print(f"  Size reduction: {original_size - fp16_size:.1f} MB saved")

    print(f"\n▸ Artefacts saved:")
    print(f"    model weights  : {output_dir / 'model.safetensors'}")
    print(f"    model config   : {output_dir / 'config.json'}")
    print(f"    tokenizer      : {output_dir / 'tokenizer_config.json'}")
    print(f"    label list     : {label_list_path}")
    print(f"    metadata       : {meta_path}")

    # ── Optional verification ───────────────────────
    if verify:
        _verify_model(model_fp16, tokenizer, label_list, tag="FP16")

    print("\n✓ FP16 conversion complete.")
    return output_dir


# ──────────────────────────────────────────────
# Load an FP16 model for inference
# ──────────────────────────────────────────────


def load_quantized_fp16(
    quantized_dir: Optional[Path] = None,
    device: Optional[str] = None,
) -> Tuple[Any, torch.nn.Module, List[str]]:
    """Load an FP16-compressed model for inference.

    Parameters
    ----------
    quantized_dir:
        Directory produced by :func:`quantize_fp16`.
        Defaults to :data:`QUANTIZED_MODEL_DIR`.
    device:
        Device to load onto (``"cpu"``, ``"cuda"``).  If ``None``,
        auto-detects CUDA availability.

    Returns
    -------
    tuple[tokenizer, model, label_list]
        Ready for inference. Model is in eval mode.
    """
    quantized_dir = quantized_dir or QUANTIZED_MODEL_DIR

    if not quantized_dir.exists():
        raise FileNotFoundError(
            f"FP16 model not found at {quantized_dir}.\n"
            "  Run:  uv run python -m src.quantize --method fp16"
        )

    print(f"▸ Loading FP16 model from {quantized_dir} …")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(str(quantized_dir), use_fast=True)

    # Load as fp16; if CPU-only, convert to fp32 for stable inference
    model = AutoModelForTokenClassification.from_pretrained(
        str(quantized_dir), torch_dtype=torch.float16,
    )
    if device == "cpu":
        # FP16 on CPU is slow and can have numerical issues — upcast
        model = model.float()
    else:
        model = model.to(device)

    model.eval()
    label_list = _load_label_list(quantized_dir)

    return tokenizer, model, label_list


# ──────────────────────────────────────────────
# ONNX Runtime quantization (via optimum)
# ──────────────────────────────────────────────


def quantize_onnx(
    model_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verify: bool = False,
) -> Path:
    """Export to ONNX and apply INT8 dynamic quantization via Optimum.

    Requires ``optimum[onnxruntime]`` and ``onnxruntime`` to be installed::

        pip install optimum[onnxruntime] onnxruntime

    Parameters
    ----------
    model_dir:
        Directory containing the trained model.  Defaults to
        :data:`FINAL_MODEL_DIR`.
    output_dir:
        Where to save the ONNX quantized model.  Defaults to
        :data:`ONNX_MODEL_DIR`.
    verify:
        If ``True``, run a quick inference check after quantization.

    Returns
    -------
    Path
        The directory containing the quantized ONNX model.
    """
    # Check dependencies early
    try:
        from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
    except ImportError as exc:
        print(
            "✗ ONNX quantization requires 'optimum' and 'onnxruntime'.\n"
            "  Install with:  pip install optimum[onnxruntime] onnxruntime\n"
            f"  ImportError: {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    model_dir = model_dir or FINAL_MODEL_DIR
    output_dir = output_dir or ONNX_MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  ONNX Runtime INT8 Quantization")
    print("=" * 60)

    original_size = _dir_size_mb(model_dir)
    print(f"\n▸ Source model: {model_dir}")
    print(f"  Original size: {original_size:.1f} MB")

    # ── Step 1: Export to ONNX ──────────────────────
    onnx_export_dir = output_dir / "onnx_export"
    onnx_export_dir.mkdir(parents=True, exist_ok=True)

    print("\n▸ Step 1: Exporting model to ONNX format …")
    t0 = time.perf_counter()

    ort_model = ORTModelForTokenClassification.from_pretrained(
        str(model_dir),
        export=True,
    )
    ort_model.save_pretrained(str(onnx_export_dir))

    # Also save tokenizer alongside the ONNX export
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    tokenizer.save_pretrained(str(onnx_export_dir))

    export_time = time.perf_counter() - t0
    onnx_size = _dir_size_mb(onnx_export_dir)
    print(f"  ONNX export completed in {export_time:.2f}s")
    print(f"  ONNX model size: {onnx_size:.1f} MB")

    # ── Step 2: Quantize the ONNX model ─────────────
    print("\n▸ Step 2: Applying dynamic INT8 quantization …")
    t0 = time.perf_counter()

    quantizer = ORTQuantizer.from_pretrained(str(onnx_export_dir))

    qconfig = AutoQuantizationConfig.avx512_vnni(
        is_static=False,
        per_channel=False,
    )

    quantizer.quantize(
        save_dir=str(output_dir),
        quantization_config=qconfig,
    )

    quant_time = time.perf_counter() - t0
    print(f"  Quantization completed in {quant_time:.2f}s")

    # Copy tokenizer to final output dir
    tokenizer.save_pretrained(str(output_dir))

    # Copy label list
    label_list = _load_label_list(model_dir)
    label_list_path = output_dir / "label_list.json"
    with open(label_list_path, "w", encoding="utf-8") as fh:
        json.dump(label_list, fh, ensure_ascii=False, indent=2)

    quantized_size = _dir_size_mb(output_dir)

    # Save metadata
    meta = {
        "method": "onnx_dynamic_int8",
        "source_model_dir": str(model_dir),
        "onnx_export_dir": str(onnx_export_dir),
        "original_size_mb": round(original_size, 2),
        "onnx_fp32_size_mb": round(onnx_size, 2),
        "quantized_size_mb": round(quantized_size, 2),
        "compression_ratio": (
            round(original_size / quantized_size, 2) if quantized_size > 0 else 0
        ),
    }
    meta_path = output_dir / "quantization_meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print(f"\n  Quantized ONNX model size: {quantized_size:.1f} MB")
    print(f"  Compression ratio: {meta['compression_ratio']:.2f}×")

    print(f"\n▸ Artefacts saved to: {output_dir}")

    # ── Optional verification ───────────────────────
    if verify:
        _verify_onnx(output_dir, label_list)

    print("\n✓ ONNX quantization complete.")
    return output_dir


def _verify_onnx(
    onnx_dir: Path,
    label_list: List[str],
) -> None:
    """Run a quick sanity-check inference on the quantized ONNX model."""
    print("\n▸ Verification: running sample ONNX inference …")

    try:
        from optimum.onnxruntime import ORTModelForTokenClassification
    except ImportError:
        print("  ⚠ Could not import optimum; skipping ONNX verification.")
        return

    from src.utils import normalise_text, tokenise_sentence

    tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir), use_fast=True)
    model = ORTModelForTokenClassification.from_pretrained(str(onnx_dir))

    for text in _sample_texts():
        text = normalise_text(text)
        tokens = tokenise_sentence(text)
        if not tokens:
            continue

        encoded = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        outputs = model(**encoded)
        logits = outputs.logits
        pred_ids = torch.argmax(logits, dim=2)[0].tolist()

        word_ids = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).word_ids(batch_index=0)

        aligned = ["O"] * len(tokens)
        seen: set = set()
        for sw_idx, w_idx in enumerate(word_ids):
            if w_idx is not None and w_idx not in seen:
                pid = pred_ids[sw_idx]
                if 0 <= pid < len(label_list):
                    aligned[w_idx] = label_list[pid]
                seen.add(w_idx)

        print(f"\n  Input: {text}")
        entities = [(t, l) for t, l in zip(tokens, aligned) if l != "O"]
        if entities:
            for tok, lbl in entities:
                print(f"    {tok:20s} → {lbl}")
        else:
            print("    (no entities detected)")


# ──────────────────────────────────────────────
# Load an ONNX-quantized model for inference
# ──────────────────────────────────────────────


def load_quantized_onnx(
    onnx_dir: Optional[Path] = None,
) -> tuple:
    """Load an ONNX-quantized model for inference.

    Parameters
    ----------
    onnx_dir:
        Directory produced by :func:`quantize_onnx`.
        Defaults to :data:`ONNX_MODEL_DIR`.

    Returns
    -------
    tuple[tokenizer, model, label_list]
        The model is an ``ORTModelForTokenClassification`` instance.
    """
    try:
        from optimum.onnxruntime import ORTModelForTokenClassification
    except ImportError as exc:
        raise ImportError(
            "Loading ONNX models requires 'optimum[onnxruntime]'.\n"
            "  Install with:  pip install optimum[onnxruntime] onnxruntime"
        ) from exc

    onnx_dir = onnx_dir or ONNX_MODEL_DIR

    if not onnx_dir.exists():
        raise FileNotFoundError(
            f"ONNX model directory not found: {onnx_dir}.\n"
            "  Run:  uv run python -m src.quantize --method onnx"
        )

    print(f"▸ Loading ONNX quantized model from {onnx_dir} …")

    tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir), use_fast=True)
    model = ORTModelForTokenClassification.from_pretrained(str(onnx_dir))
    label_list = _load_label_list(onnx_dir)

    return tokenizer, model, label_list


# ──────────────────────────────────────────────
# Verification helper (PyTorch models)
# ──────────────────────────────────────────────


def _verify_model(
    model: torch.nn.Module,
    tokenizer: Any,
    label_list: List[str],
    tag: str = "Model",
) -> None:
    """Run a quick sanity-check inference on a PyTorch model."""
    print(f"\n▸ Verification ({tag}): running sample inference …")

    from src.utils import normalise_text, tokenise_sentence

    # Determine device from model parameters
    device = next(model.parameters()).device

    for text in _sample_texts():
        text = normalise_text(text)
        tokens = tokenise_sentence(text)
        if not tokens:
            continue

        toks, aligned = _run_inference_on_tokens(
            model, tokenizer, tokens, label_list, device,
        )

        print(f"\n  Input: {text}")
        entities = [(t, l) for t, l in zip(toks, aligned) if l != "O"]
        if entities:
            for tok, lbl in entities:
                print(f"    {tok:20s} → {lbl}")
        else:
            print("    (no entities detected)")


# ──────────────────────────────────────────────
# Evaluate compressed model on the test set
# ──────────────────────────────────────────────


def evaluate_quantized(
    model_dir: Optional[Path] = None,
    method: str = "fp16",
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate a compressed model on the test set using seqeval.

    Loads the compressed model, runs inference on the tokenised test set,
    and computes the same entity-level metrics used during training.

    Parameters
    ----------
    model_dir:
        Path to the compressed model directory.  If ``None``, uses the
        default for the given *method*.
    method:
        Which compression method was used: ``"fp16"`` or ``"onnx"``.
    batch_size:
        Inference batch size.

    Returns
    -------
    dict
        Full evaluation results including overall and per-entity metrics.
    """
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForTokenClassification

    from src.config import DATA_PROCESSED_DIR
    from src.eval import compute_detailed_metrics, format_report
    from src.tokenize_align import get_tokenizer, tokenize_dataset

    print("=" * 60)
    print(f"  Evaluating {method.upper()} Compressed Model on Test Set")
    print("=" * 60)

    # ── Load compressed model ───────────────────────
    if method == "fp16":
        tokenizer, model, label_list = load_quantized_fp16(model_dir)
        device = next(model.parameters()).device
    elif method == "onnx":
        tokenizer, model, label_list = load_quantized_onnx(model_dir)
        device = torch.device("cpu")  # ONNX runs on CPU by default
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'fp16' or 'onnx'.")

    print(f"  Labels ({len(label_list)}): {label_list}")

    # ── Load test dataset ───────────────────────────
    # Always re-tokenize from raw data with the CURRENT model's tokenizer.
    # A pre-saved tokenized cache (mm_en_ner_tokenized) may have been built
    # by a different model (e.g. DistilBERT) and would produce garbage
    # input_ids for the current model (e.g. mDeBERTa).
    raw_path = DATA_PROCESSED_DIR / "mm_en_ner"

    if raw_path.exists():
        print(f"\n▸ Re-tokenising dataset from {raw_path} with current tokenizer …")
        dd = load_from_disk(str(raw_path))
        tok_tokenizer = get_tokenizer()
        tok_dd = tokenize_dataset(dd, tok_tokenizer)
    else:
        print(f"\n✗ No raw dataset found at {raw_path}.")
        print("  Run  uv run python -m src.data_prep  first.")
        return {}

    if "test" not in tok_dd:
        print(f"\n✗ 'test' split not found. Available: {list(tok_dd.keys())}")
        return {}

    eval_dataset = tok_dd["test"]
    print(f"  Test set: {len(eval_dataset)} samples")

    # ── Run inference ───────────────────────────────
    # For FP16 / PyTorch models, use standard DataLoader approach
    if method == "fp16":
        eval_tokenizer = get_tokenizer()
        data_collator = DataCollatorForTokenClassification(
            tokenizer=eval_tokenizer, return_tensors="pt",
        )

        eval_dataset.set_format("torch")
        dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            collate_fn=data_collator,
            shuffle=False,
        )

        all_predictions: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []

        print(f"\n▸ Running inference ({len(dataloader)} batches, "
              f"batch_size={batch_size}) …")

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                labels_batch = batch.pop("labels").numpy()
                batch = {k: v.to(device) for k, v in batch.items()}

                outputs = model(**batch)
                logits = outputs.logits.cpu().float().numpy()

                all_predictions.append(logits)
                all_labels.append(labels_batch)

                if (batch_idx + 1) % 10 == 0 or batch_idx == len(dataloader) - 1:
                    print(f"  Batch {batch_idx + 1}/{len(dataloader)}")

    elif method == "onnx":
        eval_tokenizer = get_tokenizer()
        data_collator = DataCollatorForTokenClassification(
            tokenizer=eval_tokenizer, return_tensors="pt",
        )

        eval_dataset.set_format("torch")
        dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            collate_fn=data_collator,
            shuffle=False,
        )

        all_predictions = []
        all_labels = []

        print(f"\n▸ Running ONNX inference ({len(dataloader)} batches, "
              f"batch_size={batch_size}) …")

        for batch_idx, batch in enumerate(dataloader):
            labels_batch = batch.pop("labels").numpy()
            # ONNX model handles tensors directly
            outputs = model(**{k: v for k, v in batch.items()})
            logits = outputs.logits.cpu().numpy() if hasattr(outputs.logits, 'cpu') else outputs.logits

            all_predictions.append(logits)
            all_labels.append(labels_batch)

            if (batch_idx + 1) % 10 == 0 or batch_idx == len(dataloader) - 1:
                print(f"  Batch {batch_idx + 1}/{len(dataloader)}")

    # ── Pad and stack arrays ────────────────────────
    max_seq_len = max(p.shape[1] for p in all_predictions)
    num_labels_dim = all_predictions[0].shape[2]

    padded_preds: List[np.ndarray] = []
    padded_labels: List[np.ndarray] = []

    for pred_batch, label_batch in zip(all_predictions, all_labels):
        batch_sz, seq_len, _ = pred_batch.shape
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

    # ── Compute metrics ─────────────────────────────
    print("\n▸ Computing seqeval metrics …")
    detailed = compute_detailed_metrics(
        predictions_all, labels_all, label_list=label_list,
    )

    print()
    print(format_report(detailed))

    # ── Save results ────────────────────────────────
    if method == "fp16":
        out_dir = model_dir or QUANTIZED_MODEL_DIR
    else:
        out_dir = model_dir or ONNX_MODEL_DIR

    output_path = out_dir / f"eval_test_metrics_{method}.json"

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "method": method,
                "split": "test",
                "num_samples": len(eval_dataset),
                "overall": detailed["overall"],
                "per_type": detailed["per_type"],
            },
            fh,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )
    print(f"▸ Metrics saved → {output_path}")

    return detailed


# ──────────────────────────────────────────────
# Benchmark: compare FP32 vs FP16 latency
# ──────────────────────────────────────────────


def benchmark_latency(
    model_dir: Optional[Path] = None,
    quantized_dir: Optional[Path] = None,
    n_runs: int = 20,
    warmup: int = 5,
) -> Dict[str, Any]:
    """Compare inference latency between the original FP32 and FP16 models.

    Parameters
    ----------
    model_dir:
        Original (FP32) model directory.
    quantized_dir:
        FP16 model directory.
    n_runs:
        Number of timed inference runs (after warmup).
    warmup:
        Number of warmup runs before timing.

    Returns
    -------
    dict
        Latency statistics for both models.
    """
    from src.utils import normalise_text, tokenise_sentence

    model_dir = model_dir or FINAL_MODEL_DIR
    quantized_dir = quantized_dir or QUANTIZED_MODEL_DIR

    test_text = (
        "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည် ။ "
        "Aung San Suu Kyi visited Mandalay yesterday ။"
    )
    text = normalise_text(test_text)
    tokens = tokenise_sentence(text)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    results: Dict[str, Any] = {}

    def _bench(model: torch.nn.Module, label: str) -> Dict[str, float]:
        device = next(model.parameters()).device
        enc = {k: v.to(device) for k, v in encoded.items()}

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                model(**enc)

        # Timed runs
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                model(**enc)
            times.append(time.perf_counter() - t0)

        avg = sum(times) / len(times)
        stats = {
            "avg_ms": round(avg * 1000, 2),
            "min_ms": round(min(times) * 1000, 2),
            "max_ms": round(max(times) * 1000, 2),
        }
        print(f"  {label}: avg={stats['avg_ms']:.2f}ms  "
              f"min={stats['min_ms']:.2f}ms  max={stats['max_ms']:.2f}ms")
        return stats

    # ── Original FP32 model ──
    if model_dir.exists():
        print("\n▸ Benchmarking original FP32 model on CPU …")
        fp32_model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
        fp32_model.eval().cpu()
        results["fp32_cpu"] = _bench(fp32_model, "FP32 CPU")
        del fp32_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        print(f"\n  ⚠ FP32 model not found at {model_dir}, skipping.")

    # ── FP16 model on CPU (upcast to fp32 for CPU) ──
    if quantized_dir.exists():
        print("\n▸ Benchmarking FP16→FP32 model on CPU …")
        fp16_model = AutoModelForTokenClassification.from_pretrained(
            str(quantized_dir), torch_dtype=torch.float16,
        )
        fp16_model = fp16_model.float()  # upcast for CPU
        fp16_model.eval().cpu()
        results["fp16_cpu"] = _bench(fp16_model, "FP16→FP32 CPU")
        del fp16_model

        # ── FP16 on GPU (native fp16) ──
        if torch.cuda.is_available():
            print("\n▸ Benchmarking FP16 model on CUDA …")
            fp16_gpu = AutoModelForTokenClassification.from_pretrained(
                str(quantized_dir), torch_dtype=torch.float16,
            ).to("cuda")
            fp16_gpu.eval()
            results["fp16_cuda"] = _bench(fp16_gpu, "FP16 CUDA")
            del fp16_gpu
            torch.cuda.empty_cache()
    else:
        print(f"\n  ⚠ FP16 model not found at {quantized_dir}, skipping.")

    # ── Speedup summary ──
    if "fp32_cpu" in results and "fp16_cpu" in results:
        speedup = results["fp32_cpu"]["avg_ms"] / results["fp16_cpu"]["avg_ms"]
        results["cpu_speedup"] = round(speedup, 2)
        print(f"\n  CPU speedup (FP16→FP32 vs FP32): {speedup:.2f}×")

    return results


# ──────────────────────────────────────────────
# PyTorch dynamic INT8 (NOT recommended for DeBERTa)
# ──────────────────────────────────────────────


def quantize_torch_int8(
    model_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verify: bool = False,
) -> Path:
    """Apply PyTorch dynamic INT8 quantization.

    ⚠ **WARNING**: This method does NOT work well with DeBERTa-family
    models. The disentangled attention mechanism is extremely sensitive
    to INT8 quantization of Linear layers, causing all predictions to
    collapse to "O" (outside).  Use ``--method fp16`` instead.

    This method is included for compatibility with architectures where
    dynamic INT8 quantization works well (DistilBERT, BERT, RoBERTa).

    Parameters
    ----------
    model_dir:
        Directory containing the trained model.
    output_dir:
        Where to save.  Defaults to a ``-int8`` suffixed directory.
    verify:
        If ``True``, run sanity-check inference.

    Returns
    -------
    Path
        The directory containing the quantized model.
    """
    model_dir = model_dir or FINAL_MODEL_DIR
    output_dir = output_dir or (QUANTIZED_MODEL_DIR.parent / "mdeberta-v3-mm-en-ner-int8")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  PyTorch Dynamic INT8 Quantization")
    print("  ⚠  WARNING: Not recommended for DeBERTa models!")
    print("=" * 60)

    print(f"\n▸ Loading model from {model_dir} …")
    model = AutoModelForTokenClassification.from_pretrained(
        str(model_dir), use_safetensors=True,
    )
    model.eval().cpu()

    original_size = _dir_size_mb(model_dir)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Original size: {original_size:.1f} MB")
    print(f"  Parameters: {total_params:,}")

    print("\n▸ Applying dynamic INT8 quantization to nn.Linear layers …")
    t0 = time.perf_counter()
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8,
    )
    elapsed = time.perf_counter() - t0
    print(f"  Quantization completed in {elapsed:.2f}s")

    # Save full pickled model (only way for dynamic quantized models)
    quantized_path = output_dir / "quantized_model_full.pt"
    torch.save(quantized_model, str(quantized_path))

    # Save config, tokenizer, label list
    model.config.save_pretrained(str(output_dir))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    tokenizer.save_pretrained(str(output_dir))

    label_list = _load_label_list(model_dir)
    with open(output_dir / "label_list.json", "w", encoding="utf-8") as fh:
        json.dump(label_list, fh, ensure_ascii=False, indent=2)

    int8_size = _dir_size_mb(output_dir)
    meta = {
        "method": "torch_dynamic_int8",
        "warning": "Not recommended for DeBERTa — predictions may be degraded",
        "source_model_dir": str(model_dir),
        "dtype": "qint8",
        "total_params": total_params,
        "original_size_mb": round(original_size, 2),
        "int8_size_mb": round(int8_size, 2),
    }
    with open(output_dir / "quantization_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print(f"\n  INT8 model size: {int8_size:.1f} MB")
    print(f"\n▸ Saved to: {output_dir}")

    if verify:
        _verify_model(quantized_model, tokenizer, label_list, tag="INT8")

    print("\n✓ INT8 quantization complete.")
    return output_dir


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────


def main() -> None:
    """CLI entry point for post-training compression / quantization."""
    parser = argparse.ArgumentParser(
        description="Post-training model compression for the NER model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python -m src.quantize --method fp16 --verify\n"
            "  uv run python -m src.quantize --method fp16 --eval\n"
            "  uv run python -m src.quantize --method onnx --verify\n"
            "  uv run python -m src.quantize --benchmark\n"
            "\n"
            "Methods:\n"
            "  fp16       FP16 half-precision (recommended, ~2× compression)\n"
            "  onnx       ONNX Runtime INT8 (production, needs optimum)\n"
            "  torch-int8 PyTorch dynamic INT8 (NOT recommended for DeBERTa)\n"
        ),
    )
    parser.add_argument(
        "--method",
        choices=["fp16", "onnx", "torch-int8"],
        default="fp16",
        help="Compression method (default: fp16)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help=f"Path to trained model directory (default: {FINAL_MODEL_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to save compressed model (default: method-specific)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run sample inference after compression to verify correctness",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        dest="run_eval",
        help="Evaluate the compressed model on the test set (seqeval metrics)",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=32,
        help="Batch size for test-set evaluation (default: 32)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run latency benchmark comparing FP32 vs FP16",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else None
    output_dir = Path(args.output_dir) if args.output_dir else None

    # ── Benchmark mode ──
    if args.benchmark:
        print("=" * 60)
        print("  Latency Benchmark: FP32 vs FP16")
        print("=" * 60)
        results = benchmark_latency(model_dir=model_dir)
        print("\n▸ Summary:")
        print(json.dumps(results, indent=2))
        return

    # ── Compression ──
    if args.method == "fp16":
        result_dir = quantize_fp16(
            model_dir=model_dir,
            output_dir=output_dir,
            verify=args.verify,
        )
    elif args.method == "onnx":
        result_dir = quantize_onnx(
            model_dir=model_dir,
            output_dir=output_dir,
            verify=args.verify,
        )
    elif args.method == "torch-int8":
        result_dir = quantize_torch_int8(
            model_dir=model_dir,
            output_dir=output_dir,
            verify=args.verify,
        )
    else:
        parser.error(f"Unknown method: {args.method}")
        return

    # ── Evaluation on test set ──
    if args.run_eval:
        print("\n")
        evaluate_quantized(
            model_dir=Path(result_dir) if result_dir else None,
            method=args.method if args.method != "torch-int8" else "fp16",
            batch_size=args.eval_batch_size,
        )


if __name__ == "__main__":
    main()
