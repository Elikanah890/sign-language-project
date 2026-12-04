"""Filename-to-label engineering for the TSL dictionary corpus.

Rules (documented, deterministic, no guessing):
- A filename is  ``<Swahili headword> - <English gloss>.mp4``. The first `` - `` is the
  separator. If it is missing, the whole stem is the headword and the gloss is empty.
- A trailing sense marker ``(1)``, ``(2)``, ``(a)``, ``(b)``, ``(1a)`` ... is parsed.
  Numeric markers denote *distinct senses* and stay separate classes.
  Letter markers denote *re-takes* of the same sign and are grouped as takes.
- Alphabet clips are single-letter headwords (``A a``, ``K k - K k``). They are tagged
  ``alphabet`` and are never used to train the dictionary classifier.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

_SENSE_RE = re.compile(r"\(([0-9A-Za-z]+)\)\s*$")
_ALPHABET_RE = re.compile(r"^([A-Za-z])\s+([A-Za-z])\s*(?:-\s*.*)?$")
_SEP_RE = re.compile(r"\s+-\s+")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedLabel:
    filename: str
    headword: str
    gloss: str
    sense_marker: str
    numeric_sense: str
    take_marker: str
    class_key: str
    label_id: str
    sign_key: str
    sign_id: str
    display_sw: str
    display_en: str
    group: str
    take_index: int


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    text = _WS_RE.sub(" ", text).strip()
    return text


def _slug(text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    safe = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]
    return f"{safe}-{digest}" if safe else digest


def parse_filename(filename: str | Path) -> ParsedLabel:
    """Parse a single dictionary filename. Pure function, fully unit tested."""
    name = Path(str(filename)).name
    stem = _normalize(Path(name).stem)

    alphabet = _ALPHABET_RE.match(stem)
    if alphabet:
        letter = alphabet.group(1).upper()
        return ParsedLabel(
            filename=name,
            headword=letter,
            gloss="alphabet letter",
            sense_marker="",
            numeric_sense="",
            take_marker="",
            class_key=f"alphabet|{letter}",
            label_id=_slug(f"alphabet|{letter}"),
            sign_key=f"alphabet|{letter}",
            sign_id=_slug(f"alphabet|{letter}"),
            display_sw=letter,
            display_en=f"Letter {letter}",
            group="alphabet",
            take_index=0,
        )

    head, gloss = stem, ""
    sep = _SEP_RE.search(stem)
    if sep:
        head = stem[: sep.start()]
        gloss = stem[sep.end():]

    head = _normalize(head)
    gloss = _normalize(gloss)

    marker = ""
    match = _SENSE_RE.search(head)
    if match:
        marker = match.group(1)
        head = _normalize(head[: match.start()])

    numeric = ""
    take = ""
    if marker.isdigit():
        numeric = marker
    elif re.fullmatch(r"\d+[A-Za-z]", marker):
        numeric = re.match(r"\d+", marker).group(0)  # type: ignore[union-attr]
        take = marker[len(numeric):].lower()
    elif re.fullmatch(r"[A-Za-z]+", marker):
        take = marker.lower()

    head = head or stem
    class_key = f"{head}|{numeric}"
    label_id = _slug(class_key)
    sign_key = f"{head}|{marker}" if marker else class_key
    sign_id = _slug(sign_key)

    take_index = 0
    if take:
        base = ord(take[0]) - ord("a")
        take_index = base if base >= 0 else 0
    elif numeric:
        take_index = max(int(numeric) - 1, 0)

    return ParsedLabel(
        filename=name,
        headword=head,
        gloss=gloss,
        sense_marker=marker,
        numeric_sense=numeric,
        take_marker=take,
        class_key=class_key,
        label_id=label_id,
        sign_key=sign_key,
        sign_id=sign_id,
        display_sw=head,
        display_en=gloss,
        group="dictionary",
        take_index=take_index,
    )


def to_record(parsed: ParsedLabel, video_path: str) -> dict:
    rec = asdict(parsed)
    rec["video_path"] = video_path
    return rec
