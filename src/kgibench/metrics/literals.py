"""Type-stratified comparison of literal values for triple alignment.

A literal is classified by its datatype and, when it has none, by its lexical
form, because JSON and text sources produce untyped values:

- ``number``: ``xsd`` numeric types, DBpedia unit and currency datatypes
  (``http://dbpedia.org/datatype/...``), and untyped values that parse as numbers.
- ``temporal``: ``xsd:date``, ``dateTime``, ``gYear``, ``gYearMonth`` and untyped
  values that look like ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``.
- ``boolean``: ``xsd:boolean``.
- ``string``: everything else.

Two numbers match when they are equal within a relative tolerance. Two temporal
values match when they agree at the coarser of their two precisions. Booleans
match when equal. Strings, and pairs of different kinds, are left to the caller's
fallback (embedding similarity), so the comparison is a hybrid: exact where the
type allows it, embeddings where it does not. No unit conversion is attempted.
DBpedia unit datatypes do not state the unit, so ``2700`` (mm) and ``2.517`` (m)
remain different values.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Callable, Optional, Sequence

from rdflib import Literal, XSD

DBPEDIA_DATATYPE = "http://dbpedia.org/datatype/"

_NUMERIC = {
    XSD.decimal, XSD.integer, XSD.int, XSD.long, XSD.short, XSD.byte, XSD.double, XSD.float,
    XSD.nonNegativeInteger, XSD.positiveInteger, XSD.negativeInteger, XSD.nonPositiveInteger,
    XSD.unsignedInt, XSD.unsignedLong, XSD.unsignedShort, XSD.unsignedByte,
}
_TEMPORAL = {XSD.date, XSD.dateTime, XSD.gYear, XSD.gYearMonth}
_NUMBER_TEXT = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_DATE_TEXT = re.compile(r"^([+-]?\d{4})(?:-(\d{2})(?:-(\d{2}))?)?(?:T.*)?(?:Z|[+-]\d{2}:\d{2})?$")


@dataclass(frozen=True)
class LiteralValue:
    """A literal reduced to its kind and a comparable value."""

    kind: str  # number | temporal | boolean | string
    value: object
    text: str


_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")


def _parse_number(text: str) -> Optional[Decimal]:
    text = text.strip()
    if _THOUSANDS.match(text):  # "1,234,567" -> 1234567; a decimal comma is not guessed
        text = text.replace(",", "")
    if not _NUMBER_TEXT.match(text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _parse_temporal(text: str) -> Optional[tuple[int, ...]]:
    m = _DATE_TEXT.match(text.strip())
    if not m:
        return None
    parts = [int(m.group(1))]
    for group in (m.group(2), m.group(3)):
        if group is None:
            break
        parts.append(int(group))
    return tuple(parts)


def classify(lit: Literal, parse_untyped: bool = True) -> LiteralValue:
    """Reduce a literal to (kind, comparable value)."""
    text = str(lit)
    dt = lit.datatype
    if dt is not None and (dt in _NUMERIC or str(dt).startswith(DBPEDIA_DATATYPE)):
        number = _parse_number(text)
        if number is not None:
            return LiteralValue("number", number, text)
    if dt in _TEMPORAL:
        temporal = _parse_temporal(text)
        if temporal is not None:
            return LiteralValue("temporal", temporal, text)
    if dt == XSD.boolean and text.strip().lower() in {"true", "false", "1", "0"}:
        return LiteralValue("boolean", text.strip().lower() in {"true", "1"}, text)
    if (dt is None or dt == XSD.string) and parse_untyped:
        # Years are read as temporal before numbers: "1995" from JSON is more likely a year.
        temporal = _parse_temporal(text)
        if temporal is not None and (len(temporal) > 1 or len(text.strip()) == 4):
            return LiteralValue("temporal", temporal, text)
        number = _parse_number(text)
        if number is not None:
            return LiteralValue("number", number, text)
    return LiteralValue("string", text, text)


def typed_match(a: LiteralValue, b: LiteralValue, rel_tol: float = 1e-9) -> Optional[bool]:
    """True or False when the kinds allow an exact decision, None when the caller must fall back."""
    if a.kind == "number" and b.kind == "number":
        x, y = float(a.value), float(b.value)
        return math.isclose(x, y, rel_tol=rel_tol, abs_tol=0.0)
    if a.kind == "temporal" and b.kind == "temporal":
        n = min(len(a.value), len(b.value))
        return a.value[:n] == b.value[:n]
    # A four-digit year read as a number on one side (e.g. "1995"^^xsd:integer) still compares as a year.
    if {a.kind, b.kind} == {"temporal", "number"}:
        t, num = (a, b) if a.kind == "temporal" else (b, a)
        if len(t.value) == 1 and num.value == num.value.to_integral_value():
            return int(num.value) == t.value[0]
        return False
    if a.kind == "boolean" and b.kind == "boolean":
        return a.value == b.value
    return None


@dataclass(frozen=True)
class LiteralPair:
    gen: int
    ref: int
    score: float
    how: str  # number | temporal | boolean | embedding | duplicate


def match_literals(
    gen: Sequence[Literal],
    ref: Sequence[Literal],
    embedding_similarity: Optional[Callable[[list[str], list[str]], "list[list[float]]"]],
    threshold: float = 0.5,
    rel_tol: float = 1e-9,
    parse_untyped: bool = True,
    fallback: str = "embedding",
) -> list[LiteralPair]:
    """One-to-one alignment of the literal objects of one subject and predicate.

    Typed decisions come first. String pairs and pairs of different kinds use
    ``embedding_similarity`` when ``fallback`` is ``"embedding"``; with
    ``fallback="none"`` they never match. Pairs are taken greedily by score, each
    generated and each reference literal at most once. A reference literal equal
    (by the typed rule) to an already matched reference literal of the same kind is
    reported as a ``duplicate`` pair of the same generated literal, so the same
    fact stated several times in the reference (``48``, ``48.0``) is not counted
    as missing.
    """
    gv = [classify(x, parse_untyped) for x in gen]
    rv = [classify(x, parse_untyped) for x in ref]
    candidates: list[tuple[float, int, int, str]] = []
    pending: list[tuple[int, int]] = []
    for i, a in enumerate(gv):
        for j, b in enumerate(rv):
            decided = typed_match(a, b, rel_tol)
            if decided is True:
                candidates.append((1.0, i, j, a.kind if a.kind == b.kind else "temporal"))
            elif decided is None:
                pending.append((i, j))
    if pending and fallback == "embedding" and embedding_similarity is not None:
        gi = sorted({i for i, _ in pending})
        rj = sorted({j for _, j in pending})
        sims = embedding_similarity([gv[i].text for i in gi], [rv[j].text for j in rj])
        gpos = {i: k for k, i in enumerate(gi)}
        rpos = {j: k for k, j in enumerate(rj)}
        for i, j in pending:
            score = float(sims[gpos[i]][rpos[j]])
            if score >= threshold:
                candidates.append((score, i, j, "embedding"))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    used_g: set[int] = set()
    used_r: set[int] = set()
    pairs: list[LiteralPair] = []
    for score, i, j, how in candidates:
        if i in used_g or j in used_r:
            continue
        used_g.add(i)
        used_r.add(j)
        pairs.append(LiteralPair(i, j, score, how))
    for pair in list(pairs):
        if pair.how not in ("number", "temporal", "boolean"):
            continue
        for j, b in enumerate(rv):
            if j not in used_r and typed_match(rv[pair.ref], b, rel_tol) is True and rv[pair.ref].kind == b.kind:
                used_r.add(j)
                pairs.append(LiteralPair(pair.gen, j, pair.score, "duplicate"))
    return pairs
