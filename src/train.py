"""
train.py – End-to-end training script for Myanmar+English NER.

Orchestrates the full pipeline:
  1. Load (or generate) the pre-tokenised dataset
  2. Subword-tokenise + align labels via word_ids()
  3. Build model, data collator, training arguments
  4. Train with HF Trainer
  5. Evaluate on test set
  6. Save final model + tokenizer + label_list.json + metrics

Usage
-----
    uv run python -m src.train              # uses existing data in data/processed/
    uv run python -m src.train --demo       # generate demo data first, then train
    uv run python -m src.train --demo --demo-size 500 --epochs 3

All tuneable hyperparameters live in :mod:`src.config` (``TrainConfig``).
CLI flags here override a handful of the most common knobs; for deeper
customisation, edit ``config.py`` directly.

Reference
---------
https://huggingface.co/docs/transformers/en/tasks/token_classification
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from datasets import DatasetDict, load_from_disk
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.config import (
    CFG,
    DATA_PROCESSED_DIR,
    FINAL_MODEL_DIR,
    ID2LABEL,
    LABEL2ID,
    LABEL_LIST,
    LABEL_LIST_PATH,
    MAX_LENGTH,
    MODEL_CHECKPOINT,
    NUM_LABELS,
)
from src.data_prep import build_dataset, generate_demo_data, save_dataset
from src.eval import compute_metrics
from src.tokenize_align import get_tokenizer, tokenize_dataset


# ──────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────


def load_or_create_dataset(
    demo: bool = False,
    demo_size: int = 200,
) -> DatasetDict:
    """Load an existing processed dataset from disk, or create one.

    Parameters
    ----------
    demo:
        If ``True``, generate synthetic demo data regardless of whether a
        saved dataset already exists on disk.
    demo_size:
        Number of synthetic sentences when *demo* is ``True``.

    Returns
    -------
    DatasetDict
        With ``train``, ``validation``, and ``test`` splits, each
        containing ``tokens`` (list[str]) and ``ner_tags`` (list[int]).

    Raises
    ------
    FileNotFoundError
        If *demo* is ``False`` and no saved dataset is found.
    """
    processed_path = DATA_PROCESSED_DIR / "mm_en_ner"

    if demo:
        print(f"\n▸ Generating {demo_size} synthetic demo sentences …")
        samples = generate_demo_data(n=demo_size)
        dd = build_dataset(samples)
        save_dataset(dd)
        return dd

    if processed_path.exists():
        print(f"\n▸ Loading existing dataset from {processed_path} …")
        return load_from_disk(str(processed_path))

    raise FileNotFoundError(
        f"No dataset found at {processed_path}.\n"
        "  Options:\n"
        "    • Run  uv run python -m src.data_prep  first, or\n"
        "    • Use  --demo  to generate synthetic samples."
    )


# ──────────────────────────────────────────────
# Build TrainingArguments from config + CLI
# ──────────────────────────────────────────────


def build_training_args(
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    fp16: Optional[bool] = None,
    gradient_accumulation_steps: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> TrainingArguments:
    """Create a :class:`TrainingArguments` from :data:`CFG`, with optional CLI overrides.

    Any parameter that is ``None`` falls back to the value in
    :data:`src.config.CFG`.
    """
    return TrainingArguments(
        output_dir=output_dir or CFG.output_dir,
        learning_rate=lr if lr is not None else CFG.learning_rate,
        per_device_train_batch_size=batch_size if batch_size is not None else CFG.per_device_train_batch_size,
        per_device_eval_batch_size=batch_size if batch_size is not None else CFG.per_device_eval_batch_size,
        num_train_epochs=epochs if epochs is not None else CFG.num_train_epochs,
        weight_decay=CFG.weight_decay,
        warmup_ratio=CFG.warmup_ratio,
        eval_strategy=CFG.eval_strategy,
        save_strategy=CFG.save_strategy,
        logging_steps=CFG.logging_steps,
        load_best_model_at_end=CFG.load_best_model_at_end,
        metric_for_best_model=CFG.metric_for_best_model,
        greater_is_better=CFG.greater_is_better,
        fp16=fp16 if fp16 is not None else CFG.fp16,
        gradient_accumulation_steps=(
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else CFG.gradient_accumulation_steps
        ),
        save_total_limit=CFG.save_total_limit,
        seed=CFG.seed,
        push_to_hub=CFG.push_to_hub,
        report_to=CFG.report_to,
    )


# ──────────────────────────────────────────────
# Model factory
# ──────────────────────────────────────────────


def build_model(
    checkpoint: Optional[str] = None,
) -> AutoModelForTokenClassification:
    """Load a pre-trained model and attach a token-classification head.

    Parameters
    ----------
    checkpoint:
        HuggingFace model identifier or local path.  Defaults to
        :data:`src.config.MODEL_CHECKPOINT`.

    Returns
    -------
    AutoModelForTokenClassification
        With ``num_labels``, ``id2label``, and ``label2id`` set from the
        project label schema.
    """
    checkpoint = checkpoint or MODEL_CHECKPOINT
    print(f"\n▸ Loading model: {checkpoint}")
    print(f"  num_labels = {NUM_LABELS}")
    print(f"  labels     = {LABEL_LIST}")

    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        use_safetensors=True,
    )
    return model


# ──────────────────────────────────────────────
# Save final artefacts
# ──────────────────────────────────────────────


def save_final_artefacts(
    trainer: Trainer,
    tokenizer,
    test_metrics: dict,
    model_dir: Optional[Path] = None,
) -> Path:
    """Persist the trained model, tokenizer, label list, and test metrics.

    Parameters
    ----------
    trainer:
        The ``Trainer`` after ``.train()`` has completed (and optionally
        after ``load_best_model_at_end`` has kicked in).
    tokenizer:
        The subword tokenizer used during training.
    test_metrics:
        Dictionary of evaluation metrics on the test set.
    model_dir:
        Where to save.  Defaults to :data:`src.config.FINAL_MODEL_DIR`.

    Returns
    -------
    Path
        The directory where artefacts were saved.
    """
    model_dir = model_dir or FINAL_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    # Model weights + config
    trainer.save_model(str(model_dir))

    # Tokenizer files (vocab, special_tokens_map, tokenizer_config, …)
    tokenizer.save_pretrained(str(model_dir))

    # Label list  (useful at inference time without importing src.config)
    label_list_path = model_dir / "label_list.json"
    with open(label_list_path, "w", encoding="utf-8") as fh:
        json.dump(LABEL_LIST, fh, ensure_ascii=False, indent=2)

    # Also write to the shared location in artifacts/models/
    LABEL_LIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LABEL_LIST_PATH, "w", encoding="utf-8") as fh:
        json.dump(LABEL_LIST, fh, ensure_ascii=False, indent=2)

    # Test metrics
    metrics_path = model_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(test_metrics, fh, indent=2, ensure_ascii=False)

    # Training arguments (for reproducibility)
    args_path = model_dir / "training_args.json"
    with open(args_path, "w", encoding="utf-8") as fh:
        json.dump(trainer.args.to_dict(), fh, indent=2, ensure_ascii=False, default=str)

    print(f"\n▸ Final artefacts saved → {model_dir}")
    print(f"    model weights   : {model_dir / 'model.safetensors'}")
    print(f"    tokenizer       : {model_dir / 'tokenizer_config.json'}")
    print(f"    label list      : {label_list_path}")
    print(f"    test metrics    : {metrics_path}")
    print(f"    training args   : {args_path}")

    return model_dir


# ──────────────────────────────────────────────
# Main training pipeline
# ──────────────────────────────────────────────


def train(
    demo: bool = False,
    demo_size: int = 200,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    fp16: Optional[bool] = None,
    gradient_accumulation_steps: Optional[int] = None,
    output_dir: Optional[str] = None,
    model_checkpoint: Optional[str] = None,
    resume_from_checkpoint: Optional[str] = None,
) -> Trainer:
    """Run the full training pipeline and return the ``Trainer``.

    This function is the programmatic API — the CLI in :func:`main` is a
    thin wrapper around it.

    Parameters
    ----------
    demo:
        Generate synthetic data instead of loading from disk.
    demo_size:
        Number of demo sentences (only if *demo* is ``True``).
    epochs / batch_size / lr / fp16 / gradient_accumulation_steps / output_dir:
        CLI overrides for the corresponding ``TrainingArguments`` fields.
        ``None`` means "use the default from ``config.CFG``".
    model_checkpoint:
        Override for the base model to fine-tune.
    resume_from_checkpoint:
        Path to a checkpoint directory to resume training from (e.g.
        ``artifacts/runs/distilbert-mm-en-ner/checkpoint-7760``).
        If the string ``"latest"`` is passed, the most recent checkpoint
        in the output directory is automatically detected.

    Returns
    -------
    Trainer
        The trainer after training + test evaluation.  Useful for
        programmatic access to metrics, model, etc.
    """
    print("=" * 60)
    print("  NEA Training Pipeline")
    print("  Fine-tune mDeBERTa-v3 for Myanmar+English NER")
    print("=" * 60)

    # ── 1. Dataset ──────────────────────────────────
    dd = load_or_create_dataset(demo=demo, demo_size=demo_size)
    for split_name, ds in dd.items():
        print(f"  {split_name:12s}: {len(ds):5d} sentences")

    # ── 2. Tokenise + align labels ──────────────────
    tokenizer = get_tokenizer()
    print(f"\n▸ Tokenizer: {MODEL_CHECKPOINT}")
    if model_checkpoint:
        print(f"  (model weights from: {model_checkpoint})")
    print(f"  vocab_size = {tokenizer.vocab_size:,}")
    print(f"  max_length = {MAX_LENGTH}")

    print("\n▸ Tokenizing + aligning labels …")
    tok_dd = tokenize_dataset(dd, tokenizer)

    for split_name in tok_dd:
        split = tok_dd[split_name]
        print(f"  {split_name:12s}: {len(split):5d} samples, "
              f"columns = {split.column_names}")

    # ── 3. Data collator (dynamic padding) ──────────
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    # ── 4. Model ────────────────────────────────────
    model = build_model(checkpoint=model_checkpoint)

    # ── 5. Training arguments ───────────────────────
    training_args = build_training_args(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        fp16=fp16,
        gradient_accumulation_steps=gradient_accumulation_steps,
        output_dir=output_dir,
    )

    print(f"\n▸ Training configuration:")
    print(f"    epochs                  : {training_args.num_train_epochs}")
    print(f"    batch_size (per device) : {training_args.per_device_train_batch_size}")
    print(f"    learning_rate           : {training_args.learning_rate}")
    print(f"    warmup_ratio            : {training_args.warmup_ratio}")
    print(f"    fp16                    : {training_args.fp16}")
    print(f"    gradient_accumulation   : {training_args.gradient_accumulation_steps}")
    print(f"    eval_strategy           : {training_args.eval_strategy}")
    print(f"    save_strategy           : {training_args.save_strategy}")
    print(f"    early_stopping_patience : {CFG.early_stopping_patience}")
    print(f"    output_dir              : {training_args.output_dir}")

    # ── 6. Trainer + EarlyStoppingCallback ──────────
    early_stopping_cb = EarlyStoppingCallback(
        early_stopping_patience=CFG.early_stopping_patience,
        early_stopping_threshold=CFG.early_stopping_threshold,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_dd["train"],
        eval_dataset=tok_dd["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[early_stopping_cb],
    )

    # ── 7. Train ────────────────────────────────────
    # ── Resolve resume checkpoint ───────────────────
    ckpt_path = None
    if resume_from_checkpoint:
        if resume_from_checkpoint == "latest":
            # Auto-detect the latest checkpoint in output_dir
            run_dir = Path(training_args.output_dir)
            ckpt_dirs = sorted(run_dir.glob("checkpoint-*"),
                               key=lambda p: int(p.name.split("-")[-1]))
            if ckpt_dirs:
                ckpt_path = str(ckpt_dirs[-1])
                print(f"\n▸ Resuming from latest checkpoint: {ckpt_path}")
            else:
                print(f"\n⚠ No checkpoints found in {run_dir}, training from scratch.")
        else:
            ckpt_path = resume_from_checkpoint
            print(f"\n▸ Resuming from checkpoint: {ckpt_path}")

    print("\n" + "─" * 60)
    print("  Starting training …")
    print("─" * 60 + "\n")

    train_result = trainer.train(resume_from_checkpoint=ckpt_path)

    # Log training metrics
    train_metrics = train_result.metrics
    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()

    print(f"\n▸ Training complete.")
    print(f"  Total steps     : {train_metrics.get('train_steps', 'N/A')}")
    print(f"  Training loss   : {train_metrics.get('train_loss', 'N/A'):.4f}"
          if isinstance(train_metrics.get('train_loss'), (int, float))
          else f"  Training loss   : {train_metrics.get('train_loss', 'N/A')}")
    print(f"  Training runtime: {train_metrics.get('train_runtime', 0):.1f}s")

    # ── 8. Evaluate on validation set ───────────────
    print("\n▸ Evaluating on validation set …")
    val_metrics = trainer.evaluate(tok_dd["validation"], metric_key_prefix="val")
    trainer.log_metrics("val", val_metrics)
    trainer.save_metrics("val", val_metrics)
    print(f"  Val F1       : {val_metrics.get('val_f1', 'N/A')}")
    print(f"  Val Precision: {val_metrics.get('val_precision', 'N/A')}")
    print(f"  Val Recall   : {val_metrics.get('val_recall', 'N/A')}")

    # ── 9. Evaluate on test set ─────────────────────
    print("\n▸ Evaluating on test set …")
    test_metrics = trainer.evaluate(tok_dd["test"], metric_key_prefix="test")
    trainer.log_metrics("test", test_metrics)
    trainer.save_metrics("test", test_metrics)

    print(f"  Test F1       : {test_metrics.get('test_f1', 'N/A')}")
    print(f"  Test Precision: {test_metrics.get('test_precision', 'N/A')}")
    print(f"  Test Recall   : {test_metrics.get('test_recall', 'N/A')}")
    print(f"  Test Accuracy : {test_metrics.get('test_accuracy', 'N/A')}")

    # Per-entity-type metrics
    per_type_keys = [k for k in test_metrics if k.startswith("test_f1_")]
    if per_type_keys:
        print("\n  Per-entity-type F1:")
        for k in sorted(per_type_keys):
            entity_type = k.replace("test_f1_", "")
            print(f"    {entity_type:12s}: {test_metrics[k]:.4f}")

    # ── 10. Save final artefacts ────────────────────
    save_final_artefacts(
        trainer=trainer,
        tokenizer=tokenizer,
        test_metrics=test_metrics,
    )

    print("\n" + "=" * 60)
    print("  ✓ Training pipeline complete!")
    print("=" * 60)

    return trainer


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────


def main() -> None:
    """CLI entry point for the training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train mDeBERTa-v3 for Myanmar+English NER",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data source
    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demo data and train on it",
    )
    data_group.add_argument(
        "--demo-size",
        type=int,
        default=200,
        help="Number of synthetic sentences (only with --demo)",
    )

    # Hyperparameters (override config.CFG)
    hp_group = parser.add_argument_group("hyperparameters")
    hp_group.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Number of training epochs (config default: {CFG.num_train_epochs})",
    )
    hp_group.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Per-device batch size (config default: {CFG.per_device_train_batch_size})",
    )
    hp_group.add_argument(
        "--lr",
        type=float,
        default=None,
        help=f"Learning rate (config default: {CFG.learning_rate})",
    )
    hp_group.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable fp16 mixed precision (useful on CPU or MPS)",
    )
    hp_group.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help=f"Gradient accumulation steps (config default: {CFG.gradient_accumulation_steps})",
    )

    # Paths
    path_group = parser.add_argument_group("paths")
    path_group.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=f"Training output directory (config default: {CFG.output_dir})",
    )
    path_group.add_argument(
        "--model-checkpoint",
        type=str,
        default=None,
        help=f"Base model to fine-tune (config default: {MODEL_CHECKPOINT})",
    )
    path_group.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help='Path to checkpoint dir to resume from, or "latest" to auto-detect',
    )

    args = parser.parse_args()

    # Determine fp16 setting
    fp16: Optional[bool] = None
    if args.no_fp16:
        fp16 = False

    try:
        train(
            demo=args.demo,
            demo_size=args.demo_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fp16=fp16,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            output_dir=args.output_dir,
            model_checkpoint=args.model_checkpoint,
            resume_from_checkpoint=args.resume_from_checkpoint,
        )
    except FileNotFoundError as exc:
        print(f"\n✗ {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
