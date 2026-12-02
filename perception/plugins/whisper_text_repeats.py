"""Collapse one repeated Thai or kana span in a Whisper packet transcript."""

import re


_THAI = re.compile(r"[\u0e00-\u0e7f]")
_KANA = re.compile(r"[\u3040-\u30ff]")


def collapse_script_repeat(text: str) -> str:
    """Apply the frozen V4 rule to a single rendered transcript."""
    if len(text) < 6 or not (_THAI.search(text) or _KANA.search(text)):
        return text

    positions = [index for index, char in enumerate(text) if not char.isspace()]
    compact = "".join(text[index] for index in positions)
    seen_spans = set()
    best = None
    best_rank = (0, 0, 0, 0)

    for period in range(2, min(24, len(compact) // 3) + 1):
        offset = 0
        limit = len(compact) - period
        while offset < limit:
            if compact[offset] != compact[offset + period]:
                offset += 1
                continue
            run_start = offset
            while offset < limit and compact[offset] == compact[offset + period]:
                offset += 1

            end = offset + period
            repeats = (end - run_start) // period
            if repeats < 3:
                continue
            coverage = repeats * period
            start = end - coverage
            span = (start, end)
            # Periods are scanned in ascending order. Canonicalize the span
            # before the script gate so an ineligible short period stays out.
            if span in seen_spans:
                continue
            seen_spans.add(span)
            unit = compact[start:start + period]
            if not (_THAI.search(unit) or (period >= 4 and _KANA.search(unit))):
                continue
            rank = (coverage, repeats, -period, -start)
            if rank > best_rank:
                best = (start, end, unit)
                best_rank = rank

    if best is None:
        return text
    start, end, unit = best
    left, right = positions[start], positions[end - 1] + 1
    if positions[start + len(unit) - 1] - left + 1 != len(unit):
        return text
    rewritten = text[:left] + unit + text[right:]
    return rewritten if rewritten.strip() and "\ufffd" not in rewritten else text
