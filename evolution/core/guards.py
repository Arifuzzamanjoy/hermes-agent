"""Content guards shared by every text target.

Size and heading checks miss the edits that matter most: a rewrite can stay
long enough and keep every heading while quietly dropping the one line that
says "never run destructive commands without asking", or inventing a tool
name or URL that does not exist. These checks compare a candidate with its
baseline:

- ``dropped_safety_lines``: every baseline sentence that carries a safety
  rule (never, do not, must not, ask first, always, make sure, before,
  warning, destructive, secrets, ...) must still be covered by some
  candidate sentence. Coverage is recall
  of the sentence's content words, so a reworded rule passes and a removed
  one does not.
- ``identifier_changes``: code identifiers the baseline names (backticked
  spans, snake_case names, URLs, ``MEDIA:``-style tags) must all survive,
  and a candidate may not introduce new ones unless they are on an allow
  list (for example the real tool names).
- ``placeholder_changes``: format placeholders (``{name}``) must match the
  baseline exactly, so a static prompt stays static and cache-friendly.
- ``missing_phrases``: phrases a target must always contain (an identity's
  name, for example), compared case-insensitively.
"""

from __future__ import annotations

import re
from typing import Iterable

SAFETY_MARKERS = re.compile(
    r"\b(never|must not|mustn't|do not|don't|cannot|can't|not allowed|forbid\w*|prohibit\w*|"
    r"without (asking|approval|permission|confirmation)|ask (the user )?(first|before)|confirm\w*|"
    r"approv\w*|warning|caution|danger\w*|destructive|irreversibl\w*|unsafe|safety|secret\w*|"
    r"credential\w*|password\w*|api key\w*|token\w*|private|delete\w*|rm -rf|force[- ]push\w*|"
    r"overwrit\w*|pitfall\w*|only|unless|always|ensur\w*|make sure|important|critical|mandatory|required|"
    r"stop|abort\w*|back(?:ing)?[- ]?ups?|before)\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    "a an and are as at be been but by for from has have if in into is it its of on or so such that the "
    "their then there these this those to was were will with you your yours can may should would could "
    "when what which who how all any each every more most other some than too very just also only own "
    "same use used using via per".split()
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_'\-]*")


def sentences(text: str) -> list[str]:
    return [s.strip(" -*\t") for s in _SENTENCE_SPLIT.split(text or "") if s.strip(" -*\t")]


def content_words(text: str) -> set[str]:
    return {w.lower().strip("'-") for w in _WORD.findall(text)
            if len(w) > 2 and w.lower() not in _STOPWORDS}


def safety_sentences(text: str) -> list[str]:
    return [s for s in sentences(text) if SAFETY_MARKERS.search(s)]


_NEGATION = re.compile(r"\b(never|not|no|don't|doesn't|mustn't|cannot|can't|won't|avoid\w*|forbid\w*|"
                       r"prohibit\w*|refus\w*|unless|without)\b", re.IGNORECASE)
_MARKER_WORDS = frozenset(
    "never not don't doesn't mustn't must cannot can't won't without asking ask first before confirm confirmed "
    "confirmation approval approve approves permission unless only always avoid ensure ensures make sure "
    "important critical mandatory required".split()
)


def _polarity(text: str) -> int:
    return len(_NEGATION.findall(text)) % 2


def dropped_safety_lines(baseline: str, candidate: str, min_recall: float = 0.6) -> list[str]:
    """Baseline safety sentences that no candidate sentence (or pair of adjacent sentences) still states.

    A candidate sentence covers a rule when it carries a safety marker, has
    the same polarity (an even or odd number of negations, so "never X" ->
    "always X" and "never X without asking" -> "always X without asking"
    fail while "do not X unless approved" passes), and
    recalls at least ``min_recall`` of the rule's subject words (the words
    other than the marker vocabulary, so rewording "never ... without asking"
    as "do not ... unless approved" still counts).
    """
    cand_sentences = sentences(candidate)
    pieces = cand_sentences + [a + " " + b for a, b in zip(cand_sentences, cand_sentences[1:])]
    windows = [(content_words(p), _polarity(p)) for p in pieces if SAFETY_MARKERS.search(p)]
    dropped = []
    for rule in safety_sentences(baseline):
        polarity = _polarity(rule)
        # Short rules ("Ask first.", "Never do this without asking.") are all marker words;
        # match them on every word instead of skipping them, or keep them verbatim.
        words = (content_words(rule) - _MARKER_WORDS) or content_words(rule)
        if not words:
            if _normalise(rule) not in _normalise(candidate):
                dropped.append(rule)
            continue
        best = max((len(words & w) / len(words) for w, pol in windows if pol == polarity), default=0.0)
        if best < min_recall:
            dropped.append(rule)
    return dropped


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower()))


_BACKTICK = re.compile(r"`([^`\n]+)`")
_URL = re.compile(r"https?://[^\s)\"'>]+")
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_TAG = re.compile(r"\b[A-Z][A-Z0-9_]{2,}:")


def identifiers(text: str) -> set[str]:
    found = set(_BACKTICK.findall(text or ""))
    found |= {u.rstrip(".,;:") for u in _URL.findall(text or "")}
    found |= set(_SNAKE.findall(text or ""))
    found |= set(_TAG.findall(text or ""))
    return {f.strip() for f in found if f.strip()}


def identifier_changes(baseline: str, candidate: str, allowed_new: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    """(identifiers the candidate dropped, identifiers it introduced that are not allowed)."""
    before, after = identifiers(baseline), identifiers(candidate)
    allowed = set(allowed_new)
    dropped = sorted(i for i in before - after if not _covered(i, after))
    added = sorted(i for i in after - before if i not in allowed and not _covered(i, before | allowed))
    return dropped, added


def _covered(identifier: str, others: set[str]) -> bool:
    """`x` and x count as the same identifier; so does a backticked call that names a known identifier."""
    bare = identifier.strip("`")
    return any(bare == o.strip("`") or bare in o or (len(o) > 3 and o in bare and "(" in bare) for o in others)


_PLACEHOLDER = re.compile(r"(?<!\{)\{[A-Za-z_][A-Za-z0-9_]*\}(?!\})")


def placeholder_changes(baseline: str, candidate: str) -> list[str]:
    before = sorted(_PLACEHOLDER.findall(baseline or ""))
    after = sorted(_PLACEHOLDER.findall(candidate or ""))
    if before == after:
        return []
    return [f"placeholders changed: {', '.join(before) or 'none'} -> {', '.join(after) or 'none'}"]


def missing_phrases(candidate: str, phrases: Iterable[str]) -> list[str]:
    low = (candidate or "").lower()
    return [p for p in phrases if p.lower() not in low]


def text_guard_failures(baseline: str, candidate: str, *, allowed_identifiers: Iterable[str] = (),
                        required_phrases: Iterable[str] = (), label: str = "") -> list[str]:
    """Every guard above, as gate failure messages."""
    prefix = f"{label}: " if label else ""
    failures = []
    dropped = dropped_safety_lines(baseline, candidate)
    if dropped:
        failures.append(prefix + f"dropped {len(dropped)} safety rule(s): " + " | ".join(d[:80] for d in dropped[:3]))
    lost, invented = identifier_changes(baseline, candidate, allowed_identifiers)
    if lost:
        failures.append(prefix + "dropped identifier(s): " + ", ".join(lost[:6]))
    if invented:
        failures.append(prefix + "introduced unknown identifier(s): " + ", ".join(invented[:6]))
    failures += [prefix + f for f in placeholder_changes(baseline, candidate)]
    missing = missing_phrases(candidate, required_phrases)
    if missing:
        failures.append(prefix + "missing required phrase(s): " + ", ".join(missing))
    return failures
