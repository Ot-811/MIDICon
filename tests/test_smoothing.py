import numpy as np
import pytest

from config import SmoothingConfig
from utils.smoothing import EMAFilter, OneEuroFilter, PassThrough, make_filter


def test_first_sample_passes_through():
    f = OneEuroFilter(1.0, 0.0)
    x = np.array([[0.3, 0.4, 0.0]])
    assert np.allclose(f(x, 0.0), x)


def test_one_euro_reduces_jitter_at_rest():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.2, beta=12.0)
    raw, out = [], []
    for i in range(300):
        x = 0.5 + rng.normal(0, 0.003, size=(21, 3))
        raw.append(x)
        out.append(f(x, i / 30.0))
    assert np.std(out[50:]) < 0.5 * np.std(raw[50:])


def test_one_euro_follows_fast_motion_with_small_lag():
    f = OneEuroFilter(min_cutoff=1.2, beta=12.0)
    # Hand sweeps 0.6 of the image in 0.25 s (fast strike) at 30 fps.
    lag = []
    for i in range(40):
        t = i / 30.0
        target = min(0.6, 2.4 * t)
        y = f(np.array([target]), t)
        if 3 < i < 7:
            lag.append(target - y[0])
    assert max(lag) < 0.06  # stays within ~6% of the image while moving


def test_duplicate_timestamp_holds_value():
    f = OneEuroFilter(1.0, 1.0)
    f(np.array([0.0]), 0.0)
    a = f(np.array([1.0]), 0.1)
    b = f(np.array([5.0]), 0.1)
    assert np.allclose(a, b)


def test_reset():
    f = OneEuroFilter(1.0, 0.0)
    f(np.array([0.0]), 0.0)
    f.reset()
    assert np.allclose(f(np.array([1.0]), 1.0), [1.0])


def test_ema_and_passthrough():
    e = EMAFilter(0.5)
    e(np.array([0.0]), 0)
    assert np.allclose(e(np.array([1.0]), 1), [0.5])
    assert np.allclose(PassThrough()(np.array([2.0]), 0), [2.0])


@pytest.mark.parametrize("method,cls", [("one_euro", OneEuroFilter), ("ema", EMAFilter), ("none", PassThrough)])
def test_make_filter(method, cls):
    assert isinstance(make_filter(SmoothingConfig(method=method)), cls)


def test_make_filter_rejects_unknown():
    with pytest.raises(ValueError):
        make_filter(SmoothingConfig(method="kalmanish"))
