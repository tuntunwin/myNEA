"""
config.py – Central configuration for the Myanmar+English NER project.

All tuneable knobs live here so every other module can
    from src.config import CFG, LABEL_LIST, ...
and get a single source of truth.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # mynea/
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# myNER 7-tags corpus directory (pre-split CoNLL files)
MYNER_CORPUS_DIR = Path(__file__).resolve().parent.parent.parent / "myNER" / "7-tags" / "corpus_ver.1.0"

# Expected myNER split filenames
MYNER_SPLIT_FILES: Dict[str, str] = {
    "train": "train_v5.conll",
    "validation": "val_v5.conll",
    "test": "test_v5.conll",
}
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RUNS_DIR = ARTIFACTS_DIR / "runs"
MODELS_DIR = ARTIFACTS_DIR / "models"

# Create directories if they don't exist
for _d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, RUNS_DIR, MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Label schema  (BIO2)
# ──────────────────────────────────────────────
LABEL_LIST: List[str] = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-DATE",
    "I-DATE",
    "B-TIME",
    "I-TIME",
    "B-NUM",
    "I-NUM",
]

# Mapping from CSV column names to BIO entity-type prefixes
CSV_COLUMN_TO_ENTITY: Dict[str, str] = {
    "LOCATION": "LOC",
    "ORGANIZATION": "ORG",
    "PERSON": "PER",
    "DATE": "DATE",
    "TIME": "TIME",
    "NUMBER": "NUM",
}

# ──────────────────────────────────────────────
# BIOES → BIO conversion (for myNER 7-tags corpus)
# ──────────────────────────────────────────────
# myNER uses BIOES tagging:  B-begin, I-inside, E-end, S-single, O-outside
# We convert to BIO2:  S-XXX → B-XXX,  E-XXX → I-XXX,  B/I/O unchanged
BIOES_TO_BIO: Dict[str, str] = {
    "O": "O",
}
for _etype in ["PER", "ORG", "LOC", "DATE", "TIME", "NUM"]:
    BIOES_TO_BIO[f"B-{_etype}"] = f"B-{_etype}"   # B → B
    BIOES_TO_BIO[f"I-{_etype}"] = f"I-{_etype}"   # I → I
    BIOES_TO_BIO[f"E-{_etype}"] = f"I-{_etype}"   # E → I  (end → inside)
    BIOES_TO_BIO[f"S-{_etype}"] = f"B-{_etype}"   # S → B  (single → begin)

LABEL2ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABEL_LIST)}
ID2LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(LABEL_LIST)}
NUM_LABELS: int = len(LABEL_LIST)

# Special label id used by PyTorch CrossEntropyLoss to ignore positions
IGNORE_INDEX: int = -100


# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
MODEL_CHECKPOINT: str = "microsoft/mdeberta-v3-base"
# Previous:    "distilbert-base-multilingual-cased"
# Alternative: "xlm-roberta-base"  (proven multilingual workhorse)
# Alternative: "nreimers/mMiniLMv2-L6-H384-distilled-from-XLMR-Large"  (smallest)


# ──────────────────────────────────────────────
# Tokenisation
# ──────────────────────────────────────────────
MAX_LENGTH: int = 256  # subword token limit per sample
# Set to 128 if GPU VRAM < 6 GB


# ──────────────────────────────────────────────
# Training hyper-parameters
# ──────────────────────────────────────────────
@dataclass
class TrainConfig:
    """All training arguments in one place — maps 1-to-1 onto TrainingArguments."""

    output_dir: str = str(RUNS_DIR / "mdeberta-v3-mm-en-ner")
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 16       # mDeBERTa is larger; 16 is safer on consumer GPU
    per_device_eval_batch_size: int = 32
    num_train_epochs: int = 15                  # reduced; early stopping handles the rest
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1                   # 10% warmup — helps DeBERTa convergence
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    logging_steps: int = 50
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1"
    greater_is_better: bool = True
    fp16: bool = True  # set False if no CUDA / Apple MPS
    gradient_accumulation_steps: int = 2        # effective batch = 16 * 2 = 32
    save_total_limit: int = 3  # keep only last 3 checkpoints
    seed: int = 42
    push_to_hub: bool = False
    report_to: str = "tensorboard"

    # Early stopping (used by EarlyStoppingCallback in train.py)
    early_stopping_patience: int = 5            # stop after 5 epochs with no F1 improvement
    early_stopping_threshold: float = 0.001     # minimum F1 improvement to count


# Singleton for convenient import
CFG = TrainConfig()


# ──────────────────────────────────────────────
# Export paths
# ──────────────────────────────────────────────
FINAL_MODEL_DIR: Path = MODELS_DIR / "mdeberta-v3-mm-en-ner-final"
LABEL_LIST_PATH: Path = MODELS_DIR / "label_list.json"

# Quantized model export directories
QUANTIZED_MODEL_DIR: Path = MODELS_DIR / "mdeberta-v3-mm-en-ner-quantized"
ONNX_MODEL_DIR: Path = MODELS_DIR / "mdeberta-v3-mm-en-ner-onnx"


# ──────────────────────────────────────────────
# Dataset splits  (used by data_prep.py)
# ──────────────────────────────────────────────
TRAIN_RATIO: float = 0.8
VAL_RATIO: float = 0.1
TEST_RATIO: float = 0.1

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, (
    "Split ratios must sum to 1.0"
)


# ──────────────────────────────────────────────
# Myanmar-specific
# ──────────────────────────────────────────────
# Regex for Myanmar syllable segmentation (used in utils.py).
# Covers the majority of Myanmar orthographic syllables:
#   consonant  (+ optional stacked consonants via virama)
#   + medials / vowels / tone marks
#   + optional trailing digit
MYANMAR_SYLLABLE_PATTERN: str = (
    r"[\u1000-\u1021]"                    # consonant
    r"(?:[\u1039][\u1000-\u1021])*"       # stacked consonants (virama + consonant)
    r"[\u102B-\u103E]*"                   # medials + vowels + tone marks
    r"[\u1040-\u1049]?"                   # optional digit attached
)
