"""
utils.py – Utility functions for Myanmar+English NER.

Key capabilities
  • Unicode NFC normalisation (must-do for Myanmar)
  • Myanmar syllable segmenter (deterministic, regex-based)
  • Mixed-script sentence tokeniser: Myanmar → syllables, English → words
  • BIO span decoder
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from src.config import ID2LABEL, LABEL_LIST, MYANMAR_SYLLABLE_PATTERN


# ──────────────────────────────────────────────
# Unicode normalisation
# ──────────────────────────────────────────────


def normalise_text(text: str) -> str:
    """Apply NFC normalisation — critical for Myanmar text.

    Myanmar Unicode has multiple ways to represent the same visual glyph
    (e.g. composed vs decomposed forms).  NFC ensures a single canonical
    representation so tokenisation and model input are consistent.
    """
    return unicodedata.normalize("NFC", text)


# ──────────────────────────────────────────────
# Script detection helpers
# ──────────────────────────────────────────────

# Main Myanmar block U+1000–U+109F  +  Myanmar Extended-A U+AA60–U+AA7F
_MYANMAR_RANGE = re.compile(r"[\u1000-\u109F\uAA60-\uAA7F]")


def is_myanmar(char: str) -> bool:
    """Return True if the character is in a Myanmar Unicode block."""
    return bool(_MYANMAR_RANGE.match(char))


def _char_script(ch: str) -> str:
    """Classify a single character into a script family."""
    if ch.isspace():
        return "ws"
    if is_myanmar(ch):
        return "mm"
    if ch.isascii():
        return "lat"
    return "other"


def chunk_by_script(text: str) -> List[Tuple[str, str]]:
    """Split *text* into contiguous runs of the same script family.

    Returns a list of ``(script, substring)`` tuples where *script* is
    ``'mm'`` for Myanmar, ``'lat'`` for Latin/digit, or ``'other'``.

    Whitespace is absorbed into the surrounding script run rather than
    producing its own chunk, which avoids fragmenting spans like
    ``"San Francisco"`` or ``"အောင် ဆန်း စုကြည်"`` into many pieces.
    """
    if not text:
        return []

    chunks: List[Tuple[str, str]] = []
    buf: str = text[0]
    prev: str = _char_script(text[0])

    for ch in text[1:]:
        cur = _char_script(ch)
        if cur == prev or cur == "ws" or prev == "ws":
            # Keep whitespace with the surrounding script
            buf += ch
            if cur != "ws":
                prev = cur
        else:
            chunks.append((prev, buf))
            buf = ch
            prev = cur

    chunks.append((prev, buf))
    return chunks


# ──────────────────────────────────────────────
# Myanmar syllable segmenter
# ──────────────────────────────────────────────

_SYLLABLE_RE = re.compile(MYANMAR_SYLLABLE_PATTERN)


def segment_myanmar(text: str) -> List[str]:
    """Segment a Myanmar-script string into syllable tokens.

    Uses a greedy regex that covers:
      • consonant (U+1000–U+1021)
      • optional stacked consonants (virama U+1039 + consonant)
      • medials / vowels / tone marks (U+102B–U+103E)
      • optional trailing digit (U+1040–U+1049)

    Any characters not captured by the regex (punctuation, standalone
    digits, spaces) are emitted as individual tokens.  Whitespace is
    silently dropped.
    """
    tokens: List[str] = []
    pos = 0

    for m in _SYLLABLE_RE.finditer(text):
        start, end = m.span()
        # Emit any non-syllable characters that sit before this match
        if pos < start:
            for ch in text[pos:start]:
                if not ch.isspace():
                    tokens.append(ch)
        tokens.append(m.group())
        pos = end

    # Trailing characters after the last match
    if pos < len(text):
        for ch in text[pos:]:
            if not ch.isspace():
                tokens.append(ch)

    return tokens


# ──────────────────────────────────────────────
# Latin / English tokeniser helper
# ──────────────────────────────────────────────

_LATIN_TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _split_latin(text: str) -> List[str]:
    """Split Latin/digit text into word and punctuation tokens."""
    return _LATIN_TOK_RE.findall(text)


# ──────────────────────────────────────────────
# Mixed-script sentence tokeniser
# ──────────────────────────────────────────────


def tokenise_sentence(text: str) -> List[str]:
    """Tokenise a mixed Myanmar+English sentence into pre-tokens.

    Processing strategy per script chunk:
      • Myanmar spans  → syllable tokens via :func:`segment_myanmar`
      • Latin spans    → whitespace-split words with punctuation separated
      • Other spans    → character-level fallback

    The output is a flat list of string tokens suitable for passing to
    ``tokenizer(tokens, is_split_into_words=True)``.
    """
    text = normalise_text(text)
    chunks = chunk_by_script(text)
    tokens: List[str] = []

    for script, span in chunks:
        span = span.strip()
        if not span:
            continue
        if script == "mm":
            tokens.extend(segment_myanmar(span))
        elif script == "lat":
            tokens.extend(_split_latin(span))
        else:
            # Fallback: character-level for unknown scripts
            for ch in span:
                if not ch.isspace():
                    tokens.append(ch)

    return tokens


# ──────────────────────────────────────────────
# BIO span decoder
# ──────────────────────────────────────────────


def bio_decode(
    tokens: List[str],
    labels: List[str],
) -> List[dict]:
    """Convert parallel token + BIO label lists into entity spans.

    Implements standard BIO2 decoding:
      • ``B-X`` opens a new span of type *X* (closing any previous span).
      • ``I-X`` continues the current span **only** if *X* matches.
      • ``O`` (or mismatched ``I-``) closes the current span.

    Parameters
    ----------
    tokens:
        The original pre-tokens (same list used during annotation).
    labels:
        BIO label strings, one per token (same length as *tokens*).

    Returns
    -------
    list[dict]
        Each dict has keys:

        - ``entity``  – entity type string (e.g. ``"LOC"``)
        - ``start``   – start token index (inclusive)
        - ``end``     – end token index (exclusive)
        - ``text``    – surface text (space-joined tokens in the span)
    """
    if len(tokens) != len(labels):
        raise ValueError(
            f"Length mismatch: {len(tokens)} tokens vs {len(labels)} labels"
        )

    spans: List[dict] = []
    current: Optional[dict] = None

    for i, (tok, lbl) in enumerate(zip(tokens, labels)):
        if lbl.startswith("B-"):
            # Close any open span
            if current is not None:
                current["end"] = i
                current["text"] = " ".join(tokens[current["start"] : current["end"]])
                spans.append(current)
            # Open new span
            current = {"entity": lbl[2:], "start": i, "end": -1, "text": ""}

        elif (
            lbl.startswith("I-")
            and current is not None
            and lbl[2:] == current["entity"]
        ):
            # Valid continuation — nothing to do, span stays open
            pass

        else:
            # O  or  I- with no matching B-  → close current span
            if current is not None:
                current["end"] = i
                current["text"] = " ".join(tokens[current["start"] : current["end"]])
                spans.append(current)
                current = None

    # Close trailing span at end of sequence
    if current is not None:
        current["end"] = len(tokens)
        current["text"] = " ".join(tokens[current["start"] : current["end"]])
        spans.append(current)

    return spans


# ──────────────────────────────────────────────
# Entity → syllable expansion  (training ↔ inference alignment)
# ──────────────────────────────────────────────


def expand_entity_to_syllables(
    surface: str,
    entity_type: str,
) -> Tuple[List[str], List[str]]:
    """Syllable-segment an entity string and generate matching BIO tags.

    This ensures that the token units used during **training** are identical
    to those produced by :func:`tokenise_sentence` at **inference** time.

    A Myanmar entity like ``"ရန်ကုန်"`` is split into its syllable tokens
    ``['ရ', 'န်', 'ကု', 'န်']`` and receives the BIO tag sequence
    ``['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC']`` (assuming *entity_type* is
    ``"LOC"``).

    An English / Latin entity like ``"Google"`` stays as a single token
    ``['Google']`` → ``['B-ORG']``.

    A multi-word English entity like ``"San Francisco"`` becomes
    ``['San', 'Francisco']`` → ``['B-LOC', 'I-LOC']``.

    Parameters
    ----------
    surface:
        The raw entity surface form (may contain Myanmar, English, or both).
    entity_type:
        The entity type **without** a ``B-`` / ``I-`` prefix, e.g. ``"LOC"``,
        ``"PER"``, ``"ORG"``, ``"MISC"``.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(tokens, bio_labels)`` where both lists have the same length.
        The first token gets ``B-{entity_type}`` and all subsequent tokens
        get ``I-{entity_type}``.
    """
    tokens = tokenise_sentence(surface)
    if not tokens:
        return [], []

    bio_labels: List[str] = [f"I-{entity_type}"] * len(tokens)
    bio_labels[0] = f"B-{entity_type}"
    return tokens, bio_labels


def expand_fillers_to_syllables(surface: str) -> Tuple[List[str], List[str]]:
    """Syllable-segment a filler / non-entity string, all tagged ``O``.

    Works exactly like :func:`expand_entity_to_syllables` but every token
    receives the ``"O"`` label.

    Parameters
    ----------
    surface:
        A raw text fragment that is **not** an entity (e.g. a Myanmar
        postposition like ``"ကို"`` or an English word like ``"visited"``).

    Returns
    -------
    tuple[list[str], list[str]]
        ``(tokens, labels)`` — all labels are ``"O"``.
    """
    tokens = tokenise_sentence(surface)
    return tokens, ["O"] * len(tokens)


# ──────────────────────────────────────────────
# Label conversion helpers  (used by predict.py)
# ──────────────────────────────────────────────


def ids_to_labels(ids: List[int], label_list: Optional[List[str]] = None) -> List[str]:
    """Convert a list of integer label IDs to their string representations."""
    ll = label_list or LABEL_LIST
    return [ll[i] for i in ids]


def labels_to_ids(labels: List[str]) -> List[int]:
    """Convert a list of string labels to integer IDs using the project label schema."""
    from src.config import LABEL2ID

    return [LABEL2ID[lbl] for lbl in labels]
