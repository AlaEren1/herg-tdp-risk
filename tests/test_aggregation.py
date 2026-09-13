"""Tests for replicate aggregation, including a filter that was wrong the first time.

The robust-spread test exists because the original implementation used max minus min,
which grows with the number of measurements by construction. A compound measured in 20
papers was therefore *more* likely to be discarded as inconsistent than one measured
twice - purely for having been studied more. Dofetilide, one of the best characterised
hERG blockers in existence, was being thrown out that way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.curate import _robust_spread


def test_range_grows_with_n_but_robust_spread_does_not():
    """The bug, stated as a test.

    Two compounds with the same underlying distribution, one measured 3 times and one 30
    times. The range punishes the well-measured compound; the IQR does not.
    """
    rng = np.random.default_rng(0)
    few = pd.Series(rng.normal(6.0, 0.4, 3))
    many = pd.Series(rng.normal(6.0, 0.4, 30))

    assert (many.max() - many.min()) > (few.max() - few.min()), "premise: range grows with n"
    assert _robust_spread(many) < (many.max() - many.min())
    # The robust spread of the well-measured compound is comparable to the small sample's,
    # instead of several times larger.
    assert _robust_spread(many) < 2.0 * _robust_spread(few) + 0.3


def test_one_outlier_among_many_measurements_does_not_condemn_the_compound():
    """A dofetilide-shaped case: 19 consistent papers and one that is 4 logs off."""
    values = pd.Series([8.0] * 19 + [4.0])
    assert (values.max() - values.min()) == 4.0        # the old rule would drop it
    assert _robust_spread(values) == 0.0               # the IQR sees the consensus
    assert values.median() == 8.0                      # and the median is unmoved


def test_genuinely_inconsistent_pair_is_still_flagged():
    """The filter must still catch real disagreement, or it is doing nothing."""
    assert _robust_spread(pd.Series([9.0, 4.0])) == 5.0
    assert _robust_spread(pd.Series([9.0, 8.9, 4.1, 4.0])) > 2.0


def test_edge_cases():
    assert _robust_spread(pd.Series([6.0])) == 0.0
    assert _robust_spread(pd.Series([], dtype=float)) == 0.0
    assert _robust_spread(pd.Series([6.0, np.nan])) == 0.0
