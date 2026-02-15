"""
tokenize_align.py – Tokenise pre-tokenised sentences and align NER labels
to subword tokens using word_ids().

This is the **critical** step that bridges your annotation tokens ↔ model
subword tokens.  It follows the Hugging Face recipe exactly:

  • ``is_split_into_words=True``   — tells the tokenizer each element is
    already a "word" and it should only apply subword splitting.
  • First subword of each word     → gets the original label.
  • Subsequent subwords            → get ``-100``  (ignored by CrossEntropyLoss).
  • Special tokens ([CLS], [SEP])  → get ``-100``.

Reference
---------
https://huggingface.co/docs/transformers/en/tasks/token_classification

Usage
-----
As a library (called by train.py)::

    from src.tokenize_align import get_tokenizer, tokenize_dataset

    tokenizer = get_tokenizer()
    tok_dd = tokenize_dataset(dd, tokenizer)

As a standalone script (tokenize a saved DatasetDict on disk)::

    uv run python -m src.tokenize_align
"""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import (
    DATA_PROCESSED_DIR,
    IGNORE_INDEX,
    MAX_LENGTH,
    MODEL_CHECKPOINT,
)


# ──────────────────────────────────────────────
# Tokenizer loader
# ──────────────────────────────────────────────


def get_tokenizer() -> PreTrainedTokenizerBase:
    """Load the subword tokenizer from the base model checkpoint.

    Always loads from the canonical HF model name
    (:data:`src.config.MODEL_CHECKPOINT`) rather than a locally-saved
    directory.  The tokenizer vocabulary does not change during
    fine-tuning — only the model weights do — so the base checkpoint is
    always the correct source.

    This also avoids a spurious "incorrect regex pattern" warning that
    ``transformers ≥ 4.57`` emits when reading a locally-saved
    ``tokenizer.json`` file (false-positive Mistral regex check).

    Returns
    -------
    PreTrainedTokenizerBase
        The loaded tokenizer, ready for use with ``is_split_into_words=True``.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    assert tokenizer.is_fast, (
        f"A fast tokenizer is required for word_ids() label alignment, "
        f"but {MODEL_CHECKPOINT!r} loaded a slow tokenizer. "
        f"Install 'sentencepiece' and 'protobuf' and retry."
    )
    return tokenizer


# ──────────────────────────────────────────────
# Core alignment function
# ──────────────────────────────────────────────


def tokenize_and_align_labels(
    examples: Dict[str, List[Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
    label_all_tokens: bool = False,
) -> Dict[str, List[Any]]:
    """Tokenise a **batch** of pre-tokenised sentences and align NER labels.

    This is the heart of the HF token-classification recipe.  For each
    original "word" that the subword tokenizer splits into *k* pieces:

    * The **first** subword receives the original NER label.
    * Subwords 2 … *k* receive ``IGNORE_INDEX`` (``-100``) so the loss
      function ignores them — unless *label_all_tokens* is ``True``, in
      which case every subword gets the original label (useful for some
      CRF setups).
    * Special tokens (``[CLS]``, ``[SEP]``, padding) always get ``-100``.

    Parameters
    ----------
    examples:
        A batch from a HuggingFace Dataset.  Must contain:

        - ``"tokens"``   — ``list[list[str]]``  (pre-tokenised sentences)
        - ``"ner_tags"`` — ``list[list[int]]``   (integer label IDs, same
          length as the corresponding token list)

    tokenizer:
        The subword tokenizer (e.g. ``distilbert-base-multilingual-cased``).

    max_length:
        Maximum number of subword tokens per sentence.  Sentences longer
        than this are truncated (labels beyond the cutoff are silently
        dropped, which is fine because ``word_ids()`` will not include
        them).

    label_all_tokens:
        If ``True``, **every** subword of a word gets the word's label
        instead of only the first.  Default ``False`` (recommended by HF).

    Returns
    -------
    dict
        The ``tokenized_inputs`` dict produced by the tokenizer, with an
        additional ``"labels"`` key containing aligned label ID sequences.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=max_length,
        is_split_into_words=True,
        # NOTE: we do NOT pad here — DataCollatorForTokenClassification
        # handles dynamic padding per batch, which is more efficient.
    )

    all_labels: List[List[int]] = []

    for batch_idx, label_seq in enumerate(examples["ner_tags"]):
        word_ids: List[int | None] = tokenized_inputs.word_ids(
            batch_index=batch_idx
        )

        previous_word_idx: int | None = None
        label_ids: List[int] = []

        for word_idx in word_ids:
            if word_idx is None:
                # Special token ([CLS], [SEP], or padding) → ignore
                label_ids.append(IGNORE_INDEX)

            elif word_idx != previous_word_idx:
                # ── First subword of a new original word ──
                # Use the real label for this word.
                label_ids.append(label_seq[word_idx])

            else:
                # ── Continuation subword of the same word ──
                if label_all_tokens:
                    # Propagate the same label to every subword piece
                    label_ids.append(label_seq[word_idx])
                else:
                    # Mask so that loss ignores this position (HF default)
                    label_ids.append(IGNORE_INDEX)

            previous_word_idx = word_idx

        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


# ──────────────────────────────────────────────
# Convenience: tokenize a full DatasetDict
# ──────────────────────────────────────────────


def tokenize_dataset(
    dd: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
    label_all_tokens: bool = False,
    num_proc: int | None = None,
) -> DatasetDict:
    """Apply :func:`tokenize_and_align_labels` to every split in a DatasetDict.

    The original columns (``tokens``, ``ner_tags``) are removed after
    mapping because the Trainer only needs the tokenizer outputs
    (``input_ids``, ``attention_mask``, ``labels``).

    Parameters
    ----------
    dd:
        A :class:`DatasetDict` with splits like ``train``, ``validation``,
        ``test``.  Each split must have ``tokens`` and ``ner_tags`` columns.

    tokenizer:
        The subword tokenizer.

    max_length:
        Passed through to :func:`tokenize_and_align_labels`.

    label_all_tokens:
        Passed through to :func:`tokenize_and_align_labels`.

    num_proc:
        Number of processes for parallel mapping.  ``None`` = single process
        (safest default on Windows).

    Returns
    -------
    DatasetDict
        Tokenised dataset with columns ``input_ids``, ``attention_mask``,
        and ``labels``.
    """
    # We need to capture tokenizer / max_length / label_all_tokens in the
    # closure because Dataset.map passes only `examples` to the function.
    def _align_fn(examples: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        return tokenize_and_align_labels(
            examples,
            tokenizer=tokenizer,
            max_length=max_length,
            label_all_tokens=label_all_tokens,
        )

    # Determine columns to remove (the original pre-tokenised columns)
    columns_to_remove = dd[next(iter(dd))].column_names

    tokenized_dd = dd.map(
        _align_fn,
        batched=True,
        remove_columns=columns_to_remove,
        desc="Tokenizing + aligning labels",
        num_proc=num_proc,
    )

    return tokenized_dd


# ──────────────────────────────────────────────
# Debug / inspection helper
# ──────────────────────────────────────────────


def inspect_alignment(
    tokens: List[str],
    ner_tags: List[int],
    tokenizer: PreTrainedTokenizerBase,
    label_list: List[str] | None = None,
) -> None:
    """Print a detailed view of how one sentence is aligned.

    Useful for debugging label alignment issues.  Shows each subword,
    its ``word_id``, and the assigned label.

    Parameters
    ----------
    tokens:
        The original pre-tokens for a single sentence.
    ner_tags:
        Integer label IDs for each token.
    tokenizer:
        The subword tokenizer.
    label_list:
        Optional list of label names.  Defaults to
        :data:`src.config.LABEL_LIST`.
    """
    if label_list is None:
        from src.config import LABEL_LIST
        label_list = LABEL_LIST

    # Tokenize this single example (wrap in lists for batch format)
    result = tokenize_and_align_labels(
        {"tokens": [tokens], "ner_tags": [ner_tags]},
        tokenizer=tokenizer,
    )

    input_ids = result["input_ids"][0]
    labels = result["labels"][0]
    word_ids = tokenizer(
        tokens, truncation=True, max_length=MAX_LENGTH, is_split_into_words=True
    ).word_ids(batch_index=0)

    subwords = tokenizer.convert_ids_to_tokens(input_ids)

    print(f"Original tokens ({len(tokens)}):")
    for i, (tok, tag) in enumerate(zip(tokens, ner_tags)):
        print(f"  [{i:3d}] {tok:20s}  {label_list[tag]}")

    print(f"\nSubword alignment ({len(subwords)} subwords):")
    print(f"  {'idx':>4s}  {'subword':20s}  {'word_id':>8s}  {'label':>6s}  {'label_name'}")
    print("  " + "-" * 70)

    for idx, (sw, wid, lbl) in enumerate(zip(subwords, word_ids, labels)):
        lbl_name = "IGNORE" if lbl == IGNORE_INDEX else label_list[lbl]
        wid_str = str(wid) if wid is not None else "None"
        print(f"  {idx:4d}  {sw:20s}  {wid_str:>8s}  {lbl:6d}  {lbl_name}")


# ──────────────────────────────────────────────
# CLI: standalone tokenization of a saved dataset
# ──────────────────────────────────────────────


def main() -> None:
    """Tokenize a previously saved DatasetDict and write the result to disk."""
    dataset_path = DATA_PROCESSED_DIR / "mm_en_ner"

    print("=" * 60)
    print("  NEA Tokenize + Align Labels")
    print("=" * 60)

    print(f"\nLoading dataset from {dataset_path} …")
    dd = load_from_disk(str(dataset_path))

    tokenizer = get_tokenizer()
    print(f"Tokenizer : {MODEL_CHECKPOINT}")
    print(f"Vocab size: {tokenizer.vocab_size:,}")
    print(f"Max length: {MAX_LENGTH}")

    tok_dd = tokenize_dataset(dd, tokenizer)

    out_path = DATA_PROCESSED_DIR / "mm_en_ner_tokenized"
    tok_dd.save_to_disk(str(out_path))
    print(f"\nTokenised dataset saved → {out_path}")

    for split_name in tok_dd:
        split = tok_dd[split_name]
        print(f"  {split_name:12s}: {len(split):5d} samples, "
              f"columns = {split.column_names}")

    # Show alignment for the first training example as a sanity check
    print("\n── Alignment inspection (train[0]) ──")
    raw_dd = load_from_disk(str(dataset_path))
    sample = raw_dd["train"][0]
    inspect_alignment(
        tokens=sample["tokens"],
        ner_tags=sample["ner_tags"],
        tokenizer=tokenizer,
    )

    print("\n✓ Tokenization complete.")


if __name__ == "__main__":
    main()
