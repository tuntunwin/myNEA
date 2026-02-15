"""
data_prep.py – Build an HF Dataset from raw annotation files.

Supported input formats
-----------------------
A) CSV – stand-off entity annotations (the primary format for this project):
     Columns: File, Sentence ID, Sentence, LOCATION, ORGANIZATION, PERSON, DATE, TIME, NUMBER
     - Sentence text is space-separated (syllable-segmented Myanmar or word-segmented)
     - Entity columns contain surface forms, multiple entities separated by ", "
     - First two columns (File, Sentence ID) are metadata and ignored

B) JSONL – one JSON object per line:
     {"tokens": ["ရန်ကုန်", "ကို", "သွား", "ပါ"], "ner_tags": [0, 0, 0, 0]}
   where ner_tags are **integer** label IDs matching config.LABEL_LIST,
   or string labels like "B-LOC" that will be auto-converted.

C) CoNLL column format – blank-line-separated sentences:
     ရန်ကုန် B-LOC
     ကို      O
     သွား     O
     ပါ       O

     Google   B-ORG
     ကုမ္ပဏီ  I-ORG

D) myNER 7-tags CoNLL – tab-separated 3-column BIOES format from the myNER corpus:
     token<TAB>POS<TAB>NER_tag
   where NER_tag uses BIOES scheme (B-begin, I-inside, E-end, S-single, O-outside).
   The corpus ships pre-split as train_v5.conll / val_v5.conll / test_v5.conll.
   BIOES tags are automatically converted to BIO2 during loading.

   Ref: https://github.com/ye-kyaw-thu/myNER (7-tags/corpus_ver.1.0)

E) Merge – combine multiple sources into a single unified dataset:
     Loads data from two or more formats, concatenates them split-by-split
     (train+train, validation+validation, test+test), and saves a single
     merged DatasetDict.

     Sources that ship with pre-defined splits (``myner``) keep their
     original split boundaries.  Sources without pre-splits (``csv``,
     ``jsonl``, ``conll``) are split using the configured ratios first,
     then merged.

     Default sources when none specified: ``csv`` + ``myner`` (the two
     corpora known to this project).

Usage:
    uv run python -m src.data_prep --format csv          # primary: batch NER CSV
    uv run python -m src.data_prep --format jsonl
    uv run python -m src.data_prep --format conll
    uv run python -m src.data_prep --format myner        # myNER 7-tags pre-split corpus
    uv run python -m src.data_prep --format myner --data-dir /path/to/corpus_ver.1.0
    uv run python -m src.data_prep --format merge         # merge csv + myner (default)
    uv run python -m src.data_prep --format merge --sources csv myner
    uv run python -m src.data_prep --format merge --sources csv myner jsonl conll
    uv run python -m src.data_prep --demo                # generate synthetic demo data
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from collections import Counter

from datasets import Dataset, DatasetDict, concatenate_datasets

from src.config import (
    BIOES_TO_BIO,
    CSV_COLUMN_TO_ENTITY,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    LABEL2ID,
    LABEL_LIST,
    LABEL_LIST_PATH,
    MYNER_CORPUS_DIR,
    MYNER_SPLIT_FILES,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.utils import (
    expand_entity_to_syllables,
    expand_fillers_to_syllables,
    normalise_text,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Readers
# ──────────────────────────────────────────────


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file.  Each line: ``{"tokens": [...], "ner_tags": [...]}``.

    ``ner_tags`` may be integer IDs **or** string labels (e.g. ``"B-LOC"``).
    String labels are converted to IDs using :data:`src.config.LABEL2ID`.
    """
    samples: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_no} – invalid JSON: {exc}"
                ) from exc

            tokens = [normalise_text(t) for t in obj["tokens"]]
            tags = obj["ner_tags"]

            if len(tokens) != len(tags):
                raise ValueError(
                    f"{path}:{line_no} – token/tag length mismatch "
                    f"({len(tokens)} tokens vs {len(tags)} tags)"
                )

            # Accept either int IDs or string labels
            if tags and isinstance(tags[0], str):
                converted: List[int] = []
                for i, t in enumerate(tags):
                    if t not in LABEL2ID:
                        raise ValueError(
                            f"{path}:{line_no} – unknown label '{t}' at position {i}. "
                            f"Valid labels: {LABEL_LIST}"
                        )
                    converted.append(LABEL2ID[t])
                tags = converted

            samples.append({"tokens": tokens, "ner_tags": tags})

    return samples


def read_conll(path: Path) -> List[Dict[str, Any]]:
    """Read CoNLL-style column file (``token<whitespace>label``, blank = sentence break).

    Lines starting with ``-DOCSTART-`` or ``#`` are skipped.
    The **last** whitespace-delimited column is treated as the NER tag.
    """
    samples: List[Dict[str, Any]] = []
    tokens: List[str] = []
    tags: List[int] = []

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")

            # Skip document boundaries and comments
            if line.startswith("-DOCSTART-") or line.startswith("#"):
                continue

            # Blank line → sentence boundary
            if not line.strip():
                if tokens:
                    samples.append({"tokens": list(tokens), "ner_tags": list(tags)})
                    tokens.clear()
                    tags.clear()
                continue

            parts = line.split()
            if len(parts) < 2:
                # Malformed line — skip silently
                continue

            tok = normalise_text(parts[0])
            lbl = parts[-1]  # last column = NER tag

            tag_id = LABEL2ID.get(lbl, LABEL2ID["O"])
            tokens.append(tok)
            tags.append(tag_id)

    # Don't lose the last sentence if file doesn't end with a blank line
    if tokens:
        samples.append({"tokens": list(tokens), "ner_tags": list(tags)})

    return samples


# ──────────────────────────────────────────────
# myNER 7-tags CoNLL reader  (BIOES → BIO)
# ──────────────────────────────────────────────


def read_myner_conll(path: Path) -> List[Dict[str, Any]]:
    """Read a myNER 7-tags CoNLL file (3-column, tab-separated, BIOES scheme).

    Expected format (one token per line, blank lines = sentence boundaries)::

        ပက္ကော်	n	B-LOC
        ရွာမ	n	I-LOC
        ရွာ	n	E-LOC
        သည်	ppm	O

    Columns: ``token <TAB> POS_tag <TAB> NER_tag``

    BIOES tags are converted to BIO2 on the fly:

    - ``S-XXX`` → ``B-XXX``  (single-token entity → begin)
    - ``E-XXX`` → ``I-XXX``  (end of entity → inside, for BIO2)
    - ``B-XXX`` → ``B-XXX``  (unchanged)
    - ``I-XXX`` → ``I-XXX``  (unchanged)
    - ``O``     → ``O``      (unchanged)

    Parameters
    ----------
    path:
        Path to the ``.conll`` file.

    Returns
    -------
    list[dict]
        Each dict has ``"tokens"`` (list[str]) and ``"ner_tags"``
        (list[int]) with BIO2 integer label IDs.
    """
    samples: List[Dict[str, Any]] = []
    tokens: List[str] = []
    tags: List[int] = []
    unknown_tags: Dict[str, int] = {}

    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.rstrip("\n")

            # Skip document boundaries and comments
            if line.startswith("-DOCSTART-") or line.startswith("#"):
                continue

            # Blank line → sentence boundary
            if not line.strip():
                if tokens:
                    samples.append({"tokens": list(tokens), "ner_tags": list(tags)})
                    tokens.clear()
                    tags.clear()
                continue

            # Tab-separated: token \t POS \t NER
            parts = line.split("\t")
            if len(parts) < 3:
                # Fallback: try whitespace split (at least 3 columns)
                parts = line.split()
                if len(parts) < 3:
                    logger.debug("Line %d: skipping malformed line: %s", line_no, line[:60])
                    continue

            tok = normalise_text(parts[0])
            # POS tag is parts[1] — we discard it (not needed for NER)
            bioes_tag = parts[2].strip()

            # Convert BIOES → BIO2
            bio_tag = BIOES_TO_BIO.get(bioes_tag)
            if bio_tag is None:
                # Unknown tag — count it and default to "O"
                unknown_tags[bioes_tag] = unknown_tags.get(bioes_tag, 0) + 1
                bio_tag = "O"

            tag_id = LABEL2ID.get(bio_tag, LABEL2ID["O"])
            tokens.append(tok)
            tags.append(tag_id)

    # Don't lose the last sentence if file doesn't end with a blank line
    if tokens:
        samples.append({"tokens": list(tokens), "ner_tags": list(tags)})

    # Report unknown tags
    if unknown_tags:
        logger.warning(
            "Unknown BIOES tags in %s (mapped to O): %s",
            path.name,
            unknown_tags,
        )

    return samples


def load_myner_splits(data_dir: Optional[Path] = None) -> DatasetDict:
    """Load the pre-split myNER 7-tags corpus as a :class:`DatasetDict`.

    The myNER corpus ships with pre-defined train/val/test splits::

        corpus_ver.1.0/
            train_v5.conll
            val_v5.conll
            test_v5.conll

    Each file is read with :func:`read_myner_conll` (BIOES → BIO conversion).

    Parameters
    ----------
    data_dir:
        Path to the corpus directory.  Defaults to
        :data:`src.config.MYNER_CORPUS_DIR`.

    Returns
    -------
    DatasetDict
        With ``train``, ``validation``, and ``test`` splits.

    Raises
    ------
    FileNotFoundError
        If the corpus directory or expected split files don't exist.
    """
    corpus_dir = data_dir or MYNER_CORPUS_DIR

    if not corpus_dir.exists():
        raise FileNotFoundError(
            f"myNER corpus directory not found: {corpus_dir}\n"
            "  Use --data-dir to specify the path to corpus_ver.1.0/"
        )

    splits: Dict[str, Dataset] = {}
    total_entities: Dict[str, int] = {}

    for split_name, filename in MYNER_SPLIT_FILES.items():
        filepath = corpus_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(
                f"Expected myNER split file not found: {filepath}\n"
                f"  The corpus directory should contain: "
                f"{', '.join(MYNER_SPLIT_FILES.values())}"
            )

        print(f"  Reading {filename} …")
        samples = read_myner_conll(filepath)

        # Count entities for reporting
        entity_count = 0
        for s in samples:
            for tag_id in s["ner_tags"]:
                if LABEL_LIST[tag_id].startswith("B-"):
                    entity_count += 1
        total_entities[split_name] = entity_count

        splits[split_name] = Dataset.from_list(samples)
        print(f"    {split_name:12s}: {len(samples):6d} sentences, "
              f"{entity_count:6d} entities")

    dd = DatasetDict(splits)

    # Summary
    print()
    entity_distribution_report(dd, source_label="myNER 7-tags")

    return dd


# ──────────────────────────────────────────────
# CSV reader  (stand-off entity annotations)
# ──────────────────────────────────────────────

# Characters to strip from token boundaries when matching entities against
# the sentence.  Covers ASCII/Unicode quotes, parentheses, brackets, and
# Myanmar/English punctuation.
_STRIP_CHARS = '"""\'\u2018\u2019\u201C\u201D()[]{}၊။!?.,;:/-'


def _clean_token(tok: str) -> str:
    """Strip leading/trailing punctuation from a token for fuzzy matching."""
    return tok.strip(_STRIP_CHARS)


def _find_span(
    sentence_tokens: List[str],
    entity_tokens: List[str],
    tags: List[str],
    start_from: int = 0,
    require_untagged: bool = True,
) -> Optional[Tuple[int, int]]:
    """Find the first occurrence of *entity_tokens* in *sentence_tokens*.

    Matching is attempted in three tiers:

    1. **Exact span match** (punctuation-stripped): the entity token
       sequence matches a contiguous slice of sentence tokens 1-to-1.
       e.g. entity ``['မြန်', 'မာ']`` matches sentence tokens
       ``[..., 'မြန်', 'မာ', ...]``.

    2. **Substring-in-token match**: the entire entity surface form
       (spaces removed) is found as a *prefix* of a single sentence
       token.  This handles word-segmented rows where the entity
       ``မြန်မာ`` is embedded inside a compound token like
       ``မြန်မာ့ပြည်တွင်းစစ်တွင်``.  Only single-token spans (length 1)
       are produced in this tier.

    3. **Substring-in-token match (anywhere)**: like tier 2 but the
       entity can appear anywhere inside the token, not just as a prefix.

    Parameters
    ----------
    sentence_tokens:
        The full sentence split by whitespace.
    entity_tokens:
        The entity surface form split by whitespace.
    tags:
        Current BIO tag list (same length as *sentence_tokens*).  Used to
        check whether positions are already tagged.
    start_from:
        Index to start searching from (for finding successive occurrences).
    require_untagged:
        If ``True`` (default), only match positions where **all** tokens in
        the span are still tagged ``"O"``.  This prevents the same tokens
        from being claimed by multiple entity annotations.

    Returns
    -------
    tuple[int, int] or None
        ``(start_index, span_length)`` of the match, or ``None`` if not
        found.  For tier-1 matches *span_length* equals
        ``len(entity_tokens)``; for tier-2/3 substring matches it is
        always ``1`` (the single compound token that contains the entity).
    """
    ent_len = len(entity_tokens)
    if ent_len == 0:
        return None

    clean_ent = [_clean_token(t) for t in entity_tokens]

    # ── Tier 1: exact span match (punctuation-stripped) ──
    for i in range(start_from, len(sentence_tokens) - ent_len + 1):
        # Quick first-token check
        if _clean_token(sentence_tokens[i]) != clean_ent[0]:
            continue
        # Full span check
        match = True
        for j in range(1, ent_len):
            if _clean_token(sentence_tokens[i + j]) != clean_ent[j]:
                match = False
                break
        if not match:
            continue
        # Optionally check that the span is not already tagged
        if require_untagged:
            if any(tags[i + k] != "O" for k in range(ent_len)):
                continue
        return (i, ent_len)

    # ── Tier 2: entity surface form is a prefix of a single token ──
    # This handles word-segmented rows where e.g. entity "မြန်မာ" is part
    # of compound token "မြန်မာ့ပြည်တွင်းစစ်တွင်".
    entity_joined = "".join(clean_ent)  # join without spaces
    if entity_joined:
        for i in range(start_from, len(sentence_tokens)):
            clean_tok = _clean_token(sentence_tokens[i])
            if not clean_tok or len(clean_tok) <= len(entity_joined):
                # Only match when entity is a proper substring (shorter)
                # or exact match (already handled above, but re-check for
                # cases where punctuation caused tier-1 to miss it)
                if clean_tok == entity_joined:
                    if require_untagged and tags[i] != "O":
                        continue
                    return (i, 1)
                continue
            if clean_tok.startswith(entity_joined):
                if require_untagged and tags[i] != "O":
                    continue
                return (i, 1)

    # ── Tier 3: entity surface form appears anywhere in a single token ──
    if entity_joined:
        for i in range(start_from, len(sentence_tokens)):
            clean_tok = _clean_token(sentence_tokens[i])
            if entity_joined in clean_tok and len(entity_joined) < len(clean_tok):
                if require_untagged and tags[i] != "O":
                    continue
                return (i, 1)

    return None


def _split_entity_cell(cell: str) -> List[str]:
    """Split a CSV entity cell into individual entity mention strings.

    Entity mentions are separated by ``", "`` (comma + space).  Leading
    and trailing whitespace is stripped from each mention.  Empty strings
    are discarded.

    Examples
    --------
    >>> _split_entity_cell("ရ ခိုင် ပြည် နယ်, က ယား ပြည် နယ်")
    ['ရ ခိုင် ပြည် နယ်', 'က ယား ပြည် နယ်']

    >>> _split_entity_cell("Google")
    ['Google']

    >>> _split_entity_cell("")
    []
    """
    if not cell or not cell.strip():
        return []
    # Split on ", " first (most common), fall back to "," for edge cases
    mentions = [m.strip() for m in cell.split(", ")]
    # Re-split any remaining bare commas that weren't caught
    expanded: List[str] = []
    for m in mentions:
        if not m:
            continue
        expanded.append(m)
    return expanded


def read_csv(path: Path) -> List[Dict[str, Any]]:
    """Read a CSV file with stand-off NER entity annotations.

    Expected columns::

        File, Sentence ID, Sentence, LOCATION, ORGANIZATION, PERSON, DATE, TIME, NUMBER

    The first two columns (``File``, ``Sentence ID``) are metadata and
    ignored.  ``Sentence`` is space-separated text (syllable-segmented
    Myanmar or word-segmented text).  Entity columns contain surface forms
    of entity mentions, with multiple mentions separated by ``", "``.

    The reader:

    1. Splits the sentence by whitespace to obtain tokens.
    2. For each entity column, extracts mention surface forms.
    3. Matches each mention against the token sequence (with fuzzy
       punctuation stripping).
    4. Assigns BIO tags (``B-LOC``, ``I-LOC``, etc.) to matched spans.
    5. Logs warnings for mentions that cannot be matched.

    Parameters
    ----------
    path:
        Path to the CSV file.

    Returns
    -------
    list[dict]
        Each dict has ``"tokens"`` (list[str]) and ``"ner_tags"``
        (list[int]).
    """
    samples: List[Dict[str, Any]] = []
    unmatched_total = 0
    matched_total = 0

    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)

        # Determine column indices for entity types
        # Map: column_index → BIO entity prefix (e.g. "LOC", "ORG", ...)
        entity_col_map: Dict[int, str] = {}
        for col_idx, col_name in enumerate(header):
            col_name_upper = col_name.strip().upper()
            if col_name_upper in CSV_COLUMN_TO_ENTITY:
                entity_col_map[col_idx] = CSV_COLUMN_TO_ENTITY[col_name_upper]

        if not entity_col_map:
            raise ValueError(
                f"No entity columns found in {path}. "
                f"Expected columns from: {list(CSV_COLUMN_TO_ENTITY.keys())}. "
                f"Got: {header}"
            )

        logger.info(
            "CSV columns mapped: %s",
            {header[idx]: etype for idx, etype in entity_col_map.items()},
        )

        for row_num, row in enumerate(reader, 2):  # row 2 = first data row
            if len(row) < 3:
                continue  # skip malformed rows

            sentence = row[2].strip()
            if not sentence:
                continue

            # 1. Tokenise by splitting on whitespace
            #    (the data is already syllable/word segmented)
            tokens = normalise_text(sentence).split()
            if not tokens:
                continue

            # 2. Initialise all tags as "O"
            tags: List[str] = ["O"] * len(tokens)

            # 3. Process each entity column
            #    We process LONGER entity mentions first within each column
            #    so that e.g. "ကု လ သ မဂ္ဂ လူ သား ..." is matched before
            #    the shorter "ကု လ သ မဂ္ဂ" can claim those tokens.
            all_mentions: List[Tuple[str, str]] = []  # (surface, entity_type)

            for col_idx, entity_type in entity_col_map.items():
                cell = row[col_idx].strip() if col_idx < len(row) else ""
                if not cell:
                    continue
                mentions = _split_entity_cell(cell)
                for mention in mentions:
                    mention = normalise_text(mention).strip()
                    if mention:
                        all_mentions.append((mention, entity_type))

            # Sort by length descending so longer entities are matched first
            # (prevents shorter substrings from claiming tokens prematurely)
            all_mentions.sort(key=lambda x: len(x[0].split()), reverse=True)

            for mention_surface, entity_type in all_mentions:
                ent_tokens = mention_surface.split()
                if not ent_tokens:
                    continue

                result = _find_span(tokens, ent_tokens, tags, start_from=0)

                if result is not None:
                    pos, span_len = result
                    # Assign BIO tags
                    tags[pos] = f"B-{entity_type}"
                    for k in range(1, span_len):
                        tags[pos + k] = f"I-{entity_type}"
                    matched_total += 1
                else:
                    unmatched_total += 1
                    logger.debug(
                        "Row %d: could not match %s entity '%s' in sentence",
                        row_num,
                        entity_type,
                        mention_surface[:60],
                    )

            # 4. Convert string labels → integer IDs
            tag_ids: List[int] = []
            valid = True
            for t in tags:
                if t not in LABEL2ID:
                    logger.warning(
                        "Row %d: unknown label '%s' — skipping sentence", row_num, t
                    )
                    valid = False
                    break
                tag_ids.append(LABEL2ID[t])

            if valid:
                samples.append({"tokens": tokens, "ner_tags": tag_ids})

    # Summary
    total_mentions = matched_total + unmatched_total
    if total_mentions > 0:
        match_rate = matched_total / total_mentions * 100
        print(f"  Entity matching: {matched_total}/{total_mentions} "
              f"mentions matched ({match_rate:.1f}%)")
        if unmatched_total > 0:
            print(f"  WARNING: {unmatched_total} mentions could not be matched "
                  f"(run with --verbose to see details)")

    return samples


READERS = {
    "csv": read_csv,
    "jsonl": read_jsonl,
    "conll": read_conll,
    "myner": read_myner_conll,
}

# Formats that ship with their own pre-defined train/val/test splits.
# These are loaded via dedicated loaders that return a DatasetDict directly.
_PRESPLIT_FORMATS = {"myner"}

# Default sources for merge mode — the two corpora known to this project.
DEFAULT_MERGE_SOURCES: List[str] = ["csv", "myner"]


# ──────────────────────────────────────────────
# Collect raw data from disk
# ──────────────────────────────────────────────

# Map format name → file extensions to look for
_EXT_MAP = {
    "csv": {".csv"},
    "jsonl": {".jsonl", ".json", ".ndjson"},
    "conll": {".conll", ".txt", ".tsv", ".bio"},
    "myner": {".conll", ".txt", ".tsv"},
}


def load_raw_data(fmt: str = "jsonl") -> List[Dict[str, Any]]:
    """Load **all** matching files from :data:`DATA_RAW_DIR` in the given format.

    Parameters
    ----------
    fmt:
        ``"jsonl"`` or ``"conll"`` — determines which reader and which file
        extensions to scan for.

    Returns
    -------
    list[dict]
        Combined list of ``{"tokens": [...], "ner_tags": [...]}`` dicts
        from every matching file, in alphabetical file-name order.
    """
    reader = READERS[fmt]
    extensions = _EXT_MAP.get(fmt, {".jsonl"})

    all_samples: List[Dict[str, Any]] = []
    files = sorted(DATA_RAW_DIR.iterdir())

    for fp in files:
        if fp.is_file() and fp.suffix.lower() in extensions:
            print(f"  Reading {fp.name} …")
            all_samples.extend(reader(fp))

    print(f"  Loaded {len(all_samples)} sentences total from {DATA_RAW_DIR}")
    return all_samples


# ──────────────────────────────────────────────
# Build HF DatasetDict and save to disk
# ──────────────────────────────────────────────


def build_dataset(samples: List[Dict[str, Any]]) -> DatasetDict:
    """Create a ``train / validation / test`` :class:`DatasetDict` from samples.

    Uses the split ratios defined in :mod:`src.config`
    (default 80 / 10 / 10).
    """
    if len(samples) < 3:
        raise ValueError(
            f"Need at least 3 samples to split into train/val/test, got {len(samples)}"
        )

    ds = Dataset.from_list(samples)

    # Step 1: split off the test+val portion
    remaining_ratio = 1.0 - TRAIN_RATIO  # e.g. 0.2
    split1 = ds.train_test_split(test_size=remaining_ratio, seed=42)

    # Step 2: split the remainder into val and test
    # val_of_remaining = VAL_RATIO / remaining_ratio  →  0.1 / 0.2 = 0.5
    val_of_remaining = VAL_RATIO / remaining_ratio
    split2 = split1["test"].train_test_split(
        test_size=1.0 - val_of_remaining,
        seed=42,
    )

    dd = DatasetDict(
        {
            "train": split1["train"],
            "validation": split2["train"],
            "test": split2["test"],
        }
    )
    return dd


def save_dataset(dd: DatasetDict) -> Path:
    """Save the :class:`DatasetDict` to disk and write ``label_list.json``.

    Returns the path where the dataset was saved.
    """
    out_dir = DATA_PROCESSED_DIR / "mm_en_ner"
    dd.save_to_disk(str(out_dir))
    print(f"  Dataset saved → {out_dir}")

    # Persist the label list so inference / export code can load it
    # without importing config
    with open(LABEL_LIST_PATH, "w", encoding="utf-8") as fh:
        json.dump(LABEL_LIST, fh, ensure_ascii=False, indent=2)
    print(f"  Label list saved → {LABEL_LIST_PATH}")

    return out_dir


# ──────────────────────────────────────────────
# Entity distribution reporting
# ──────────────────────────────────────────────


def entity_distribution_report(
    dd: DatasetDict,
    source_label: str = "",
) -> Dict[str, Counter]:
    """Print and return per-split entity-type counts for a DatasetDict.

    Parameters
    ----------
    dd:
        A DatasetDict with ``tokens`` and ``ner_tags`` columns.
    source_label:
        Optional label printed in the header (e.g. ``"csv"`` or ``"merged"``).

    Returns
    -------
    dict[str, Counter]
        Mapping from split name to a Counter of entity-type → count.
    """
    header = f"  Entity distribution"
    if source_label:
        header += f" [{source_label}]"
    print(header)

    all_types = ["LOC", "ORG", "PER", "DATE", "TIME", "NUM"]
    split_counts: Dict[str, Counter] = {}

    for split_name in ["train", "validation", "test"]:
        if split_name not in dd:
            continue
        ds = dd[split_name]
        type_counts: Counter = Counter()
        for sample in ds:
            for tag_id in sample["ner_tags"]:
                lbl = LABEL_LIST[tag_id]
                if lbl.startswith("B-"):
                    type_counts[lbl[2:]] += 1
        split_counts[split_name] = type_counts

        total = sum(type_counts.values())
        parts = []
        for etype in all_types:
            cnt = type_counts.get(etype, 0)
            if cnt > 0:
                parts.append(f"{etype}={cnt}")
        print(f"    {split_name:12s}: {len(ds):6d} sents, "
              f"{total:5d} entities  ({', '.join(parts)})")

    return split_counts


# ──────────────────────────────────────────────
# Merge multiple data sources
# ──────────────────────────────────────────────


def _load_source_as_dd(
    fmt: str,
    myner_data_dir: Optional[Path] = None,
) -> DatasetDict:
    """Load a single data source and return it as a split DatasetDict.

    Pre-split formats (``myner``) are loaded directly via their dedicated
    loader.  All other formats load raw samples from :data:`DATA_RAW_DIR`
    and split them using the configured ratios.

    Parameters
    ----------
    fmt:
        One of ``"csv"``, ``"jsonl"``, ``"conll"``, ``"myner"``.
    myner_data_dir:
        Optional override for the myNER corpus directory.

    Returns
    -------
    DatasetDict
        With ``train``, ``validation``, ``test`` splits.

    Raises
    ------
    ValueError
        If the format produces no data.
    """
    if fmt == "myner":
        return load_myner_splits(data_dir=myner_data_dir)

    # Non-pre-split format: load flat samples, then split
    samples = load_raw_data(fmt)
    if not samples:
        raise ValueError(
            f"No {fmt} data found in {DATA_RAW_DIR}. "
            f"Place annotated {fmt} files there first."
        )
    return build_dataset(samples)


def merge_datasets(
    sources: Optional[List[str]] = None,
    myner_data_dir: Optional[Path] = None,
) -> DatasetDict:
    """Load and merge multiple NER data sources into one DatasetDict.

    Each source is loaded independently (with its own splits), then
    matching splits are concatenated:
    ``merged_train = concat(src1_train, src2_train, ...)``, etc.

    Parameters
    ----------
    sources:
        List of format names to merge, e.g. ``["csv", "myner"]``.
        Defaults to :data:`DEFAULT_MERGE_SOURCES`.
    myner_data_dir:
        Optional override for the myNER corpus directory.

    Returns
    -------
    DatasetDict
        Unified dataset with ``train``, ``validation``, ``test`` splits.
    """
    sources = sources or list(DEFAULT_MERGE_SOURCES)

    valid_formats = set(READERS.keys())
    for src in sources:
        if src not in valid_formats:
            raise ValueError(
                f"Unknown source format '{src}'. "
                f"Valid formats: {sorted(valid_formats)}"
            )

    print(f"\n▸ Merge mode: combining {len(sources)} source(s): {sources}")

    # ── Load each source as a DatasetDict ──
    source_dds: List[tuple[str, DatasetDict]] = []
    for fmt in sources:
        print(f"\n── Loading source: {fmt} ──")
        try:
            dd = _load_source_as_dd(fmt, myner_data_dir=myner_data_dir)
            source_dds.append((fmt, dd))
            entity_distribution_report(dd, source_label=fmt)
        except (ValueError, FileNotFoundError) as exc:
            print(f"  ⚠ Skipping {fmt}: {exc}")
            continue

    if not source_dds:
        raise ValueError(
            "No data sources produced any data. "
            "Check that files exist in the expected locations."
        )

    # If only one source loaded successfully, just return it
    if len(source_dds) == 1:
        name, dd = source_dds[0]
        print(f"\n  Only one source ({name}) loaded — no merging needed.")
        return dd

    # ── Concatenate matching splits ──
    print(f"\n── Merging splits ──")
    split_names = ["train", "validation", "test"]
    merged_splits: Dict[str, Dataset] = {}

    for split_name in split_names:
        # Collect (source_name, dataset) pairs for this split
        contributions: List[tuple[str, Dataset]] = []
        for fmt, dd in source_dds:
            if split_name in dd:
                contributions.append((fmt, dd[split_name]))

        if not contributions:
            print(f"  ⚠ No data for split '{split_name}' — skipping")
            continue

        merged = concatenate_datasets([ds for _, ds in contributions])
        # Shuffle to interleave sources (prevents all of one source
        # appearing contiguously, which could bias early/late training)
        merged = merged.shuffle(seed=42)
        merged_splits[split_name] = merged

        # Report per-source contribution
        parts = [f"{fmt}={len(ds)}" for fmt, ds in contributions]
        print(f"  {split_name:12s}: {len(merged):6d} sentences  ({' + '.join(parts)})")

    merged_dd = DatasetDict(merged_splits)

    # ── Final distribution report ──
    print()
    entity_distribution_report(merged_dd, source_label="MERGED")

    return merged_dd


# ──────────────────────────────────────────────
# Synthetic / demo data generator
# ──────────────────────────────────────────────
#
# IMPORTANT: All entity and filler strings are syllable-segmented via
# expand_entity_to_syllables() / expand_fillers_to_syllables() from
# src.utils so that the token units in the training data are **identical**
# to those produced by tokenise_sentence() at inference time.
#
# Without this, a Myanmar entity like "ရန်ကုန်" would be a single token
# during training but 4 syllable tokens ['ရ','န်','ကု','န်'] at inference,
# causing a train/inference mismatch.

# ── Raw entity surface forms (before syllable expansion) ──

# Myanmar locations
_MM_LOC_SURFACES = [
    "ရန်ကုန်", "မန္တလေး", "နေပြည်တော်", "ပုဂံ",
    "မော်လမြိုင်", "စစ်တွေ", "မြစ်ကြီးနား",
]
# Myanmar organisations (Latin-script abbreviations stay as single tokens)
_MM_ORG_SURFACES = ["KBZ", "MPT", "Mytel", "CB", "AYA"]
# Myanmar person names
_MM_PER_SURFACES = ["အောင်ဆန်းစုကြည်", "မင်းအောင်လှိုင်", "သိန်းစိန်"]
# Myanmar dates
_MM_DATE_SURFACES = [
    "ဇန်နဝါရီ ၁ ရက်", "ဖေဖော်ဝါရီလ", "မတ်လ ၅ ရက်နေ့",
    "ဧပြီ ၁၀ ရက်", "မေလ",
]
# Myanmar times
_MM_TIME_SURFACES = ["နံနက် ၁၀ နာရီ", "ည ၈ နာရီ", "မွန်းလွဲ ၂ နာရီ"]
# Myanmar numbers
_MM_NUM_SURFACES = ["၃", "၁ ၅", "၂ ၀ ၀", "၅ ၀ ၀ ၀"]

# English locations
_EN_LOC_SURFACES = [
    "Yangon", "Mandalay", "Bagan", "Naypyidaw",
    "Singapore", "Bangkok", "San Francisco", "New York", "Inle Lake",
]
# English organisations
_EN_ORG_SURFACES = [
    "Google", "Microsoft", "UNDP", "UNESCO", "Facebook", "UNICEF",
    "World Bank", "Red Cross", "United Nations",
]
# English person names
_EN_PER_SURFACES = [
    "John", "Alice", "Aung", "Min", "Thiri", "David", "Sarah",
    "Aung San", "John Smith", "Daw Khin Myo",
]
# English dates / times / numbers
_EN_DATE_SURFACES = ["January 1", "March 5", "2024", "October 27"]
_EN_TIME_SURFACES = ["5 PM", "10 AM", "3 hours"]
_EN_NUM_SURFACES = ["100", "3", "50"]

# Filler / O-tagged surface forms
_FILLER_SURFACES_MM = [
    "သည်", "၌", "က", "ကို", "တွင်", "နှင့်", "မှ",
    "ဖြစ်", "သွား", "လာ", "ခဲ့",
]
_FILLER_SURFACES_EN = [
    "is", "in", "at", "the", "and", "from", "works", "lives",
    "visited", "opened", "announced", "said", "reported", "today",
]


def _build_entity_pool() -> List[tuple[list[str], list[str]]]:
    """Pre-expand all entity surfaces into syllable-level (tokens, bio_labels) pairs.

    This is called once at generation time.  Each entry is a
    ``(tokens_list, labels_list)`` tuple where Myanmar entities are
    syllable-segmented with proper B-/I- tags, and English multi-word
    entities are word-split with B-/I- tags.

    Example::

        "ရန်ကုန်"  (LOC)
        → (['ရ', 'န်', 'ကု', 'န်'], ['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC'])

        "San Francisco"  (LOC)
        → (['San', 'Francisco'], ['B-LOC', 'I-LOC'])

        "Google"  (ORG)
        → (['Google'], ['B-ORG'])
    """
    pool: List[tuple[list[str], list[str]]] = []

    entity_map: List[tuple[list[str], str]] = [
        (_MM_LOC_SURFACES + _EN_LOC_SURFACES, "LOC"),
        (_MM_ORG_SURFACES + _EN_ORG_SURFACES, "ORG"),
        (_MM_PER_SURFACES + _EN_PER_SURFACES, "PER"),
        (_MM_DATE_SURFACES + _EN_DATE_SURFACES, "DATE"),
        (_MM_TIME_SURFACES + _EN_TIME_SURFACES, "TIME"),
        (_MM_NUM_SURFACES + _EN_NUM_SURFACES, "NUM"),
    ]

    for surfaces, etype in entity_map:
        for surface in surfaces:
            toks, lbls = expand_entity_to_syllables(surface, etype)
            if toks:
                pool.append((toks, lbls))

    return pool


def _build_filler_pool() -> List[tuple[list[str], list[str]]]:
    """Pre-expand all filler surfaces into syllable-level (tokens, O-labels) pairs."""
    pool: List[tuple[list[str], list[str]]] = []
    for surface in _FILLER_SURFACES_MM + _FILLER_SURFACES_EN:
        toks, lbls = expand_fillers_to_syllables(surface)
        if toks:
            pool.append((toks, lbls))
    return pool


def _random_filler(
    rng: random.Random,
    filler_pool: List[tuple[list[str], list[str]]],
) -> tuple[list[str], list[str]]:
    """Return 1–3 O-tagged filler token groups (already syllable-segmented)."""
    n = rng.randint(1, 3)
    toks: List[str] = []
    lbls: List[str] = []
    for _ in range(n):
        f_toks, f_lbls = rng.choice(filler_pool)
        toks.extend(f_toks)
        lbls.extend(f_lbls)
    return toks, lbls


def generate_demo_data(n: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    """Create small synthetic Myanmar+English NER samples for smoke-testing.

    All Myanmar entity and filler strings are **syllable-segmented** using
    the same :func:`~src.utils.tokenise_sentence` logic used at inference
    time.  This guarantees that the model sees identical token units during
    training and prediction.

    Multi-syllable Myanmar entities receive proper ``B-`` / ``I-`` tag
    sequences (e.g. ``ရန်ကုန်`` → ``['ရ','န်','ကု','န်']`` tagged
    ``[B-LOC, I-LOC, I-LOC, I-LOC]``).

    Parameters
    ----------
    n:
        Number of sentences to generate.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    list[dict]
        Each dict has ``"tokens"`` (list[str]) and ``"ner_tags"``
        (list[int]).  Token units are at the syllable level for Myanmar
        and the word level for English.
    """
    rng = random.Random(seed)

    # Pre-expand all surfaces into syllable-level tokens + BIO labels
    entity_pool = _build_entity_pool()
    filler_pool = _build_filler_pool()

    if not entity_pool:
        raise RuntimeError("Entity pool is empty — check syllable segmentation in src.utils")
    if not filler_pool:
        raise RuntimeError("Filler pool is empty — check syllable segmentation in src.utils")

    samples: List[Dict[str, Any]] = []

    for _ in range(n):
        tokens: List[str] = []
        labels: List[str] = []

        # Each sentence has 2–5 entity+filler segments
        n_segments = rng.randint(2, 5)

        for seg_idx in range(n_segments):
            # Sometimes start with a filler
            if seg_idx == 0 or rng.random() < 0.5:
                f_toks, f_lbls = _random_filler(rng, filler_pool)
                tokens.extend(f_toks)
                labels.extend(f_lbls)

            # Add an entity (already syllable-segmented with B-/I- tags)
            ent_toks, ent_lbls = rng.choice(entity_pool)
            tokens.extend(ent_toks)
            labels.extend(ent_lbls)

            # Filler after entity
            if rng.random() < 0.6:
                f_toks, f_lbls = _random_filler(rng, filler_pool)
                tokens.extend(f_toks)
                labels.extend(f_lbls)

        # Optionally end with a punctuation token
        if rng.random() < 0.4:
            tokens.append(rng.choice([".", "။", "!", "?"]))
            labels.append("O")

        # Convert string labels → integer IDs
        tag_ids = [LABEL2ID[lbl] for lbl in labels]
        samples.append({"tokens": tokens, "ner_tags": tag_ids})

    return samples


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────


def main() -> None:
    """CLI entry point for data preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare NER dataset from raw annotation files"
    )
    parser.add_argument(
        "--format",
        choices=["csv", "jsonl", "conll", "myner", "merge"],
        default="csv",
        help="Format of annotation files (default: csv). "
             "'myner' reads the myNER 7-tags pre-split BIOES CoNLL corpus. "
             "'merge' combines multiple sources (see --sources).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["csv", "jsonl", "conll", "myner"],
        default=None,
        help="Source formats to merge (only with --format merge). "
             f"Default: {DEFAULT_MERGE_SOURCES}",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to corpus directory (used with --format myner or merge). "
             f"Default: {MYNER_CORPUS_DIR}",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed warnings for unmatched entity mentions",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demo data instead of reading from files",
    )
    parser.add_argument(
        "--demo-size",
        type=int,
        default=200,
        help="Number of synthetic sentences to generate (default: 200)",
    )
    args = parser.parse_args()

    # Configure logging based on verbosity
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("  NEA Data Preparation")
    print("=" * 60)

    if args.demo:
        print(f"\nGenerating {args.demo_size} demo sentences …")
        samples = generate_demo_data(n=args.demo_size)
        dd = None  # will be built below
    elif args.format == "merge":
        # ── Merge mode: combine multiple sources ──
        data_dir = Path(args.data_dir) if args.data_dir else None
        sources = args.sources or list(DEFAULT_MERGE_SOURCES)
        dd = merge_datasets(sources=sources, myner_data_dir=data_dir)
        samples = None  # already split into dd
    elif args.format == "myner":
        # ── myNER 7-tags: load pre-split corpus directly ──
        data_dir = Path(args.data_dir) if args.data_dir else None
        corpus_dir = data_dir or MYNER_CORPUS_DIR
        print(f"\nLoading myNER 7-tags corpus from {corpus_dir} …")
        print(f"  (BIOES → BIO2 conversion enabled)")
        dd = load_myner_splits(data_dir=data_dir)
        samples = None  # already split into dd
    else:
        print(f"\nLoading raw data ({args.format}) from {DATA_RAW_DIR} …")
        samples = load_raw_data(args.format)
        if not samples:
            print(
                "\nWARNING: No data found! Options:\n"
                f"   - Place annotated files in {DATA_RAW_DIR}\n"
                "   - Use --demo to generate synthetic samples\n"
                "   - Use --format myner to load the myNER 7-tags corpus\n"
                "   - Use --format merge to combine csv + myner\n"
            )
            return
        dd = None  # will be built below

    # If we have raw samples (not pre-split), validate and build splits
    if samples is not None:
        # Validate: quick sanity check on a few samples
        for i, s in enumerate(samples[:3]):
            assert len(s["tokens"]) == len(s["ner_tags"]), (
                f"Sample {i}: token/tag length mismatch"
            )
            assert all(0 <= t < len(LABEL_LIST) for t in s["ner_tags"]), (
                f"Sample {i}: tag ID out of range"
            )

        # Build splits
        print(f"\nBuilding dataset splits (train={TRAIN_RATIO} / "
              f"val={VAL_RATIO} / test={TEST_RATIO}) …")
        dd = build_dataset(samples)

    for split_name, ds in dd.items():
        print(f"  {split_name:12s}: {len(ds):5d} sentences")

    # Save
    print()
    save_dataset(dd)

    # Print a sample for visual verification
    print("\n-- Sample (train[0]) --")
    sample = dd["train"][0]
    for tok, tag_id in zip(sample["tokens"], sample["ner_tags"]):
        tag_str = LABEL_LIST[tag_id]
        marker = "  " if tag_str == "O" else "→ "
        print(f"  {marker}{tok:20s}  {tag_str}")

    print("\nDone. Data preparation complete.")


if __name__ == "__main__":
    main()
