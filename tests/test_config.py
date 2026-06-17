# tests/test_config.py
from turtle_ai import config


def test_thresholds_and_dims():
    assert config.MATCH_THRESHOLD == 0.80
    assert config.VEC_DIM == 512
    assert config.DETECT_CONF == 0.30
    assert config.MIN_CLUSTER_SIZE == 3


def test_detector_is_zero_shot_yoloworld():
    assert config.DETECTOR_CLASSES == ["turtle"]
    assert "world" in config.DETECTOR_MODEL
