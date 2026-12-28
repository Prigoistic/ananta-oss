"""The registered validation set and the goals scored outside N, each found once for all the tests
here: together that takes about two minutes."""

from functools import cache

from ananta.sleb import scored

validation = cache(scored.validation_items)


@cache
def other_goals():
    return scored.other_goals(validation())
