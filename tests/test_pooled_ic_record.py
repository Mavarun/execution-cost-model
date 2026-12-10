"""pooled_ic_record: the equal-weight mean of sleeve edges, and its alive Sharpe grows about sqrt(K)."""

from dataclasses import replace

import numpy as np
import pytest

from execution_cost.alpha import AlphaParams, simulate_alpha_path
from execution_cost.decay_gate import ic_record, pooled_ic_record


def test_mean_of_sleeve_records():
    paths = [simulate_alpha_path(AlphaParams(n=400), seed=s) for s in (1, 2, 3)]
    got = pooled_ic_record(paths)
    assert np.allclose(got, np.mean([ic_record(p) for p in paths], axis=0))
    assert np.array_equal(pooled_ic_record(paths[:1]), ic_record(paths[0]))


def test_alive_sharpe_grows_with_independent_sleeves():
    p = AlphaParams(n=20000)
    one = ic_record(simulate_alpha_path(p, seed=7))
    four = pooled_ic_record([simulate_alpha_path(p, seed=7 + k) for k in range(4)])
    sr1, sr4 = one.mean() / one.std(), four.mean() / four.std()
    assert 1.6 < sr4 / sr1 < 2.4  # about sqrt(4) = 2 with independent noise


def test_validation():
    with pytest.raises(ValueError):
        pooled_ic_record([])
    a = simulate_alpha_path(AlphaParams(n=100), seed=1)
    b = simulate_alpha_path(replace(AlphaParams(), n=120), seed=2)
    with pytest.raises(ValueError):
        pooled_ic_record([a, b])
