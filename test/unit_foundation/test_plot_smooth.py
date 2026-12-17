"""`smooth` promises an array the same shape as its input, and the plot scripts lean on
that promise inside `groupby(...).transform`. numpy's `same`-mode convolution returns
`max(len(row), kernel)` elements, so a series shorter than the smoothing radius -- a run
with fewer checkpoints than radius+1, e.g. any smoke-scale run -- used to come back too
long and crash the eval-curves plot deep inside pandas.
"""

import numpy as np

from platoltl.utils.plot_utils import smooth


def test_smooth_preserves_length_when_row_is_shorter_than_radius():
    row = np.array([1.0, 2.0, 3.0, 4.0])
    assert smooth(row, radius=5).shape == row.shape


def test_smooth_preserves_length_and_mean_on_constant_data():
    row = np.full(20, 7.0)
    out = smooth(row, radius=5)
    assert out.shape == row.shape
    np.testing.assert_allclose(out, row)
