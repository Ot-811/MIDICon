import numpy as np
import pytest

from utils.geometry import angle_from_up_deg, distance, fit_rect, normalize_in_region, to_isotropic, wrap_angle_deg


def test_distance():
    assert distance([0, 0], [3, 4]) == pytest.approx(5)


@pytest.mark.parametrize("tip,expected", [((0, -1), 0), ((1, 0), 90), ((-1, 0), -90), ((0, 1), 180)])
def test_angle_from_up(tip, expected):
    assert angle_from_up_deg(np.array([0, 0]), np.array(tip)) == pytest.approx(expected)


def test_wrap_angle():
    assert wrap_angle_deg(190) == pytest.approx(-170)
    assert wrap_angle_deg(-180) == pytest.approx(180)


def test_normalize_in_region_and_clip():
    r = (0.2, 0.2, 0.8, 0.8)
    assert np.allclose(normalize_in_region(np.array([0.5, 0.5]), r), [0.5, 0.5])
    assert np.allclose(normalize_in_region(np.array([0.0, 1.0]), r), [0.0, 1.0])
    with pytest.raises(ValueError):
        normalize_in_region(np.array([0.5, 0.5]), (0.5, 0, 0.5, 1))


def test_to_isotropic_does_not_modify_input():
    pts = np.array([[0.5, 0.5, 0.1]])
    iso = to_isotropic(pts, 2.0)
    assert np.allclose(iso, [[1.0, 0.5]]) and pts[0, 0] == 0.5


def test_fit_rect():
    assert fit_rect(1280, 720, 1000, 1000) == (0, 219, 1000, 562)
    assert fit_rect(0, 0, 10, 10) == (0, 0, 10, 10)
