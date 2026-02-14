# Myanmar + English Named Entity Recognition (NER)

Fine-tuned **DistilBERT** (`distilbert-base-multilingual-cased`) for token
classification / NER on mixed Myanmar + English text.

Built with [Hugging Face Transformers](https://huggingface.co/docs/transformers/en/tasks/token_classification)
and managed with [uv](https://docs.astral.sh/uv/).

---

## Label Schema (BIO2)

| Tag    | Meaning                    |
|--------|----------------------------|
| O      | Outside any entity         |
| B-PER  | Beginning of Person name   |
| I-PER  | Inside Person name         |
| B-ORG  | Beginning of Organisation  |
| I-ORG  | Inside Organisation        |
| B-LOC  | Beginning of Location      |
| I-LOC  | Inside Location            |
| B-MISC | Beginning of Miscellaneous |
| I-MISC | Inside Miscellaneous       |

---

## Quick Start

### 1. Install dependencies

```sh
uv sync
```

This creates a `.venv` and installs everything declared in `pyproject.toml`
(transformers, datasets, evaluate, seqeval, accelerate, torch, etc.).

### 2. Prepare data

**Option A — Synthetic demo data (smoke test the full pipeline):**

```sh
uv run python -m src.data_prep --demo
```

**Option B — Your own annotated data:**

Place JSONL or CoNLL files in `data/raw/`, then:

```sh
uv run python -m src.data_prep --format jsonl   # or --format conll
```

#### JSONL format

One sentence per line.  `ner_tags` can be integer IDs or string labels:

```json
{"tokens": ["ရန်ကုန်", "ကို", "Google", "က", "ရွေးချယ်", "ခဲ့", "သည်"], "ner_tags": ["B-LOC", "O", "B-ORG", "O", "O", "O", "O"]}
{"tokens": ["John", "visited", "Mandalay"], "ner_tags": [1, 0, 5]}
```

#### CoNLL format

Tab or space separated, blank line = sentence boundary:

```
ရန်ကုန်  B-LOC
ကို      O
Google   B-ORG
က        O

John     B-PER
visited  O
```

### 3. Train

```sh
# With existing data in data/processed/
uv run python -m src.train

# Generate demo data and train in one step
uv run python -m src.train --demo

# Override hyperparameters via CLI
uv run python -m src.train --demo --epochs 3 --batch-size 4 --no-fp16

# Larger demo
uv run python -m src.train --demo --demo-size 500 --lr 3e-5
```

### 4. Evaluate

```sh
# Evaluate the final model on the test split
uv run python -m src.eval

# Evaluate a specific checkpoint on validation
uv run python -m src.eval --model-dir artifacts/runs/distilbert-mm-en-ner/checkpoint-100 --split validation
```

### 5. Predict

```sh
# Single sentence (manual mode — recommended for Myanmar)
uv run python -m src.predict --text "ရန်ကုန်မှာ Google ရုံးခန်း ဖွင့်မည်"

# Interactive REPL
uv run python -m src.predict --interactive

# JSON output
uv run python -m src.predict --text "KBZ ဘဏ် မန္တလေး တွင်" --json

# HF pipeline mode (simpler, less Myanmar-aware)
uv run python -m src.predict --text "Aung San visited Bagan" --mode pipeline

# Run built-in demo texts
uv run python -m src.predict
```

### 6. Tokenize only (optional, standalone)

```sh
uv run python -m src.tokenize_align
```

This tokenizes + aligns labels for an already-saved dataset and writes
the result to `data/processed/mm_en_ner_tokenized/`. Also prints a
detailed alignment inspection for the first training sample.

---

## Project Structure

```
mynea/
├── data/
│   ├── raw/                  ← Your annotated files (JSONL or CoNLL)
│   └── processed/            ← HF Dataset saved by data_prep.py
│       ├── mm_en_ner/        ← Pre-tokenised dataset (tokens + ner_tags)
│       └── mm_en_ner_tokenized/  ← Subword-tokenised (input_ids + labels)
├── src/
│   ├── __init__.py
│   ├── config.py             ← All configuration: model, labels, paths, hyperparams
│   ├── utils.py              ← Myanmar syllable tokenizer, Unicode NFC, BIO decoder
│   ├── data_prep.py          ← Raw annotation files → HF DatasetDict
│   ├── tokenize_align.py     ← Subword tokenization + label alignment via word_ids()
│   ├── train.py              ← Full training pipeline with HF Trainer
│   ├── eval.py               ← seqeval metrics + standalone evaluation CLI
│   └── predict.py            ← Inference + BIO span reconstruction
├── artifacts/
│   ├── runs/                 ← Training checkpoints + TensorBoard logs
│   └── models/               ← Final exported model + tokenizer + label_list.json
├── pyproject.toml            ← uv project config, dependencies, entry points
├── uv.lock                   ← Locked dependency versions
├── .python-version
├── .gitignore
└── README.md
```

---

## Architecture & Design Decisions

### Model choice

**`distilbert-base-multilingual-cased`** — the multilingual DistilBERT
checkpoint with 104 languages including Myanmar and English.  It handles
mixed-script text without any tokenizer retraining.  If you need stronger
multilingual performance later, swap to `xlm-roberta-base` by changing
`MODEL_CHECKPOINT` in `src/config.py`.

### Pre-tokenisation strategy (Myanmar + English)

Raw text goes through a **two-stage tokenisation**:

1. **Script-aware chunking** — the input is split into contiguous runs of
   Myanmar script vs Latin script (whitespace is absorbed into the
   surrounding chunk to avoid fragmenting multi-word names).

2. **Per-script tokenisation**:
   - **Myanmar** → deterministic syllable segmentation via regex covering
     consonants, stacked consonants (virama), medials, vowels, and tone marks.
   - **English / Latin** → whitespace + punctuation split.

The result is a list of "pre-tokens" that becomes the input to the HF
tokenizer with `is_split_into_words=True`.

### Subword tokenization + label alignment

This is the critical bridge between your annotation tokens and the model's
subword tokens.  Following the
[HF recipe](https://huggingface.co/docs/transformers/en/tasks/token_classification):

- `is_split_into_words=True` tells the tokenizer each element is already a
  word and it should only apply subword splitting.
- `word_ids()` maps each subword back to its original word index.
- **First subword** of each word → gets the real NER label.
- **Subsequent subwords** → get `-100` (ignored by `CrossEntropyLoss`).
- **Special tokens** (`[CLS]`, `[SEP]`) → get `-100`.

### Dynamic padding

`DataCollatorForTokenClassification` pads each batch to the longest
sequence **in that batch**, rather than padding everything to `MAX_LENGTH`.
This is significantly more efficient for variable-length NER data.

### Evaluation

Entity-level **precision, recall, F1** via [seqeval](https://github.com/chakki-works/seqeval),
with per-entity-type breakdown (LOC, ORG, PER, MISC).  Positions with
label `-100` are filtered out before metric computation.

### Inference alignment

During inference, the same pre-tokenisation is applied, then subword
predictions are mapped back to original tokens via `word_ids()` — only
the **first** subword's prediction is kept per original token.  Finally,
a BIO decoder reconstructs entity spans with type, surface text, token
offsets, and confidence scores.

---

## Myanmar-Specific Notes

### Unicode normalisation

All text is **NFC-normalised** at every entry point (data prep, tokenise,
predict).  Myanmar Unicode has multiple ways to encode the same visual
glyph (composed vs decomposed), and NFC ensures a single canonical form.

### Syllable segmentation

The Myanmar syllable regex covers:

| Component | Unicode range | Description |
|-----------|---------------|-------------|
| Consonant | U+1000–U+1021 | Base consonant |
| Stacked consonant | U+1039 + consonant | Virama-joined consonant |
| Medials / vowels / tones | U+102B–U+103E | Combining marks |
| Optional digit | U+1040–U+1049 | Attached digit |

### Annotation guidelines (recommendations)

- **Postpositions / particles** (`ကို`, `မှာ`, `က`, `၏`, `တွင်`, `နှင့်`)
  should be tagged **O** (not part of the entity) unless your use-case
  requires including them.  Be consistent.

- **Mixed-script entities** (e.g. `ABC ကုမ္ပဏီ`): decide whether this is
  one ORG span or two separate tokens.  Document your decision and stick
  to it across annotators.

- **Entity + particle boundaries**: `ရန်ကုန်မှာ` — the entity is `ရန်ကုန်`
  (LOC) and `မှာ` is a separate O token.  If your pre-tokeniser correctly
  syllable-segments this, the boundary will be clean.

---

## GPU / Performance Guidance

DistilBERT token classification is relatively lightweight:

| VRAM   | Recommended settings |
|--------|---------------------|
| 4 GB   | `MAX_LENGTH=128`, `batch_size=4`, `fp16=True`, `gradient_accumulation_steps=2` |
| 8 GB   | `MAX_LENGTH=256`, `batch_size=8`, `fp16=True` |
| 16 GB  | `MAX_LENGTH=256`, `batch_size=16`, `fp16=True` |
| CPU    | `MAX_LENGTH=128`, `batch_size=4`, `--no-fp16`, expect ~10× slower |

Key knobs to adjust (all in `src/config.py`):

- **`MAX_LENGTH`** — reduce to 128 if running out of memory
- **`per_device_train_batch_size`** — halve it and double `gradient_accumulation_steps`
  for equivalent effective batch size with less VRAM
- **`fp16`** — set `False` on CPU or Apple MPS; use `--no-fp16` CLI flag

### Training time estimates (demo data, 200 samples)

| Hardware | ~Time per epoch |
|----------|----------------|
| RTX 3060 (12GB) | ~5 seconds |
| RTX 4090 (24GB) | ~2 seconds |
| CPU (i7) | ~30 seconds |

---

## Script Entry Points

The project registers CLI entry points in `pyproject.toml`:

| Command | Module | Description |
|---------|--------|-------------|
| `uv run python -m src.data_prep` | `src.data_prep` | Prepare dataset |
| `uv run python -m src.train` | `src.train` | Train model |
| `uv run python -m src.eval` | `src.eval` | Evaluate model |
| `uv run python -m src.predict` | `src.predict` | Run inference |
| `uv run python -m src.tokenize_align` | `src.tokenize_align` | Tokenize + inspect alignment |

Or after `uv sync`, use the registered scripts:

```sh
uv run nea-prep --demo
uv run nea-train --demo
uv run nea-eval
uv run nea-predict --interactive
```

---

## Configuration Reference

All tuneable settings live in `src/config.py`:

### Paths

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_RAW_DIR` | `data/raw/` | Where to place annotation files |
| `DATA_PROCESSED_DIR` | `data/processed/` | HF Dataset output |
| `RUNS_DIR` | `artifacts/runs/` | Training checkpoints + logs |
| `MODELS_DIR` | `artifacts/models/` | Final exported models |

### Model

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_CHECKPOINT` | `distilbert-base-multilingual-cased` | Base model to fine-tune |
| `MAX_LENGTH` | `256` | Max subword tokens per sentence |

### Training (TrainConfig dataclass)

| Field | Default | Description |
|-------|---------|-------------|
| `learning_rate` | `2e-5` | AdamW learning rate |
| `per_device_train_batch_size` | `8` | Batch size per GPU |
| `num_train_epochs` | `5` | Number of epochs |
| `weight_decay` | `0.01` | L2 regularisation |
| `fp16` | `True` | Mixed precision training |
| `gradient_accumulation_steps` | `1` | Accumulate before optimizer step |
| `eval_strategy` | `"epoch"` | Evaluate every epoch |
| `save_strategy` | `"epoch"` | Checkpoint every epoch |
| `metric_for_best_model` | `"f1"` | Select best checkpoint by F1 |
| `save_total_limit` | `3` | Keep only N most recent checkpoints |

### Dataset splits

| Variable | Default | Description |
|----------|---------|-------------|
| `TRAIN_RATIO` | `0.8` | Training set fraction |
| `VAL_RATIO` | `0.1` | Validation set fraction |
| `TEST_RATIO` | `0.1` | Test set fraction |

---

## Common Issues & Troubleshooting

### Bad F1 but predictions "look fine"

Usually a **label alignment bug**.  Run the alignment inspector:

```sh
uv run python -m src.tokenize_align
```

Check that `word_ids()` mapping and `-100` masking look correct.

### Model predicts entity labels on particles (ကို, မှာ, …)

Your annotation guideline is **inconsistent** — some annotators included
particles in entity spans, others didn't.  Fix the labels and retrain.

### Entity spans broken in Myanmar text

The pre-tokenisation unit is too coarse or too fine.  Check that
`tokenise_sentence()` in `src/utils.py` produces reasonable syllable
boundaries for your text.

### Out-of-memory (OOM)

1. Lower `MAX_LENGTH` to 128 in `src/config.py`
2. Lower batch size: `--batch-size 4`
3. Increase gradient accumulation: `--gradient-accumulation-steps 4`
4. Ensure `fp16=True` (or use `--no-fp16` only on CPU)

### `FileNotFoundError: No dataset found`

You need to prepare data first:

```sh
uv run python -m src.data_prep --demo    # synthetic data
uv run python -m src.data_prep           # from files in data/raw/
```

### Windows-specific: hardlink warnings from uv

If you see "Failed to hardlink files; falling back to full copy", set:

```sh
set UV_LINK_MODE=copy
```

This is cosmetic and does not affect functionality.

---

## Next Steps (beyond MVP)

- [ ] **Real annotated data** — replace demo data with human-annotated
      Myanmar+English NER corpus
- [ ] **Active learning** — use model uncertainty to prioritise annotation
- [ ] **CRF head** — add a Conditional Random Field layer for cleaner BIO
      transitions
- [ ] **Error analysis** — confusion matrix by entity type, span boundary
      error report
- [ ] **XLM-R upgrade** — swap to `xlm-roberta-base` for stronger
      multilingual representations
- [ ] **Model export** — ONNX or TorchScript for production deployment
- [ ] **Push to Hub** — set `push_to_hub=True` in config and
      `huggingface-cli login`

---

## License

MIT