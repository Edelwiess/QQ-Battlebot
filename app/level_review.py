"""Shared level consensus; callers own geometry, templates and calibration."""
from collections import Counter


def top(ranked):
    (value, score), (_, runner) = ranked[:2]
    return value, score, score-runner


def consensus(trials, *, minimum, margin, votes, peak=None, require_xy=False,
              veto=None, wanted=None):
    """Return (candidate, score, votes); one shifted high peak is insufficient."""
    usable = [row for row in trials if row[3] >= minimum and row[4] >= margin]
    counts = Counter(row[2] for row in usable)
    if not counts:
        return None
    value, n = counts.most_common(1)[0]
    if n < votes or wanted is not None and value != wanted:
        return None
    winners = [row for row in usable if row[2] == value]
    if require_xy and not (any(row[0] for row in winners) and any(row[1] for row in winners)):
        return None
    if veto and any(row[2] != value and row[3] >= veto[0] and row[4] >= veto[1] for row in trials):
        return None
    best = max(row[3] for row in winners)
    if peak is not None and best < peak:
        return None
    return value, best, n


def review(read_patch, center, previous, strength, *, offsets=((0,0),(-2,0),(2,0),(0,-2),(0,2)),
           high=.83, trigger=.76, trigger_gap=.10,
           minimum=.80, margin=.11, peak=.85, votes=3,
           text_candidate=None):
    """Review if first pass is missing or strongly contradicted, not on strong agreement.

    read_patch returns ranked numeric candidates for a shifted crop. A conflict
    must beat both a vote gate and a per-crop lead gate. Text (e.g. Max Level)
    remains a separate format decision.
    """
    value, score, gap = top(center)
    if text_candidate is not None and previous == text_candidate:
        return previous, strength, None
    if previous is not None and (value == previous or score < trigger or gap < trigger_gap):
        return previous, strength, None
    rows = []
    for dx,dy in offsets:
        ranked = center if (dx,dy)==(0,0) else read_patch(dx,dy)
        rows.append((dx,dy,*top(ranked)))
    agreed = consensus(rows, minimum=minimum, margin=margin, votes=votes, peak=peak,
                       require_xy=True, veto=(.85,.12))
    if not agreed:
        return previous, strength, None
    label, best, n = agreed
    if label==previous:
        return previous, strength, None
    ruling = "corrected" if previous is None or strength<high else "unresolved"
    return (int(label) if ruling=="corrected" else None), best, {
        "previous":previous, "digit":int(label), "votes":n, "score":round(best,3), "ruling":ruling}
