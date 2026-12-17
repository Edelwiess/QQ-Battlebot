"""Bounded, multi-crop confirmation for otherwise uncertain game card art."""

REVIEW_OFFSETS = ((0, 0),(-1, 0),(1, 0),(0, -1),(0, 1),
                  (-1, -1),(1, -1),(-1, 1),(1, 1),
                  (-2, 0),(2, 0),(0, -2),(0, 2))


def confirm_art(trials, *, peak, margin, votes=3, support=None, support_margin=None):
    """Return the center candidate only after independent crops confirm it.

    With a known center, unstable or one-off alternatives never replace it.
    Offsets can be layout-specific, but duplicates do not count as votes.
    """
    trials = list(trials)
    if not trials:
        return None
    center = next((item for item in trials if item[0] == (0, 0)), trials[0])
    candidate = center[1]
    if candidate is None:
        return None
    support = peak - .06 if support is None else support
    support_margin = margin if support_margin is None else support_margin
    credible = {}
    for offset, card, score, lead in trials:
        if card != candidate and score >= peak and lead >= margin:
            return None
        if card == candidate and score >= support and lead >= support_margin:
            if offset not in credible or (score, lead) > credible[offset]:
                credible[offset] = (score, lead)
    if len(credible) < votes:
        return None
    # Spatially separate crops must contribute evidence, not repeated identical boxes.
    strong = [(score, lead) for score, lead in credible.values()
              if score >= peak and lead >= margin]
    if not strong:
        return None
    score, lead = max(strong)
    return candidate, score, lead
