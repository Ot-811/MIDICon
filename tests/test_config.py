import json

import pytest

from config import AppConfig, load_config, write_default_config


def test_defaults():
    cfg = AppConfig()
    assert cfg.tracking.num_hands == 2 and cfg.camera.mirror


def test_overrides_and_coercion(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"camera": {"index": "2", "mirror": 0}, "interaction": {"region": [0, 0, 1, 1]}, "bogus": 1}))
    cfg = load_config(p)
    assert cfg.camera.index == 2 and cfg.camera.mirror is False
    assert cfg.interaction.region == (0.0, 0.0, 1.0, 1.0)
    assert cfg.camera.width == AppConfig().camera.width  # untouched default


def test_bad_section_type(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"camera": 3}))
    with pytest.raises(ValueError):
        load_config(p)


def test_missing_explicit_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.json")


def test_round_trip(tmp_path):
    p = write_default_config(tmp_path / "c.json")
    assert load_config(p) == AppConfig()
