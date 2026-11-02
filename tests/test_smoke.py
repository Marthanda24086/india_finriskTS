"""Smoke test to verify that the core library package and configs load cleanly."""

from pathlib import Path

import indiafints
from indiafints.data.preprocessing import load_yaml_config


def test_package_import():
    assert indiafints.__version__ == "0.1.0"


def test_configs_loadable():
    config_dir = Path("configs")
    expected_configs = [
        "data.yaml",
        "features.yaml",
        "split.yaml",
        "models.yaml",
        "experiments.yaml",
    ]
    for cfg_name in expected_configs:
        cfg_path = config_dir / cfg_name
        assert cfg_path.exists(), f"Missing config file: {cfg_name}"
        data = load_yaml_config(cfg_path)
        assert isinstance(data, dict), f"Config {cfg_name} did not load as dict"
