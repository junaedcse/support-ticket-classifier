"""Tests for configuration."""
import pytest
from ticket_classifier.config import Config


def test_config_categories():
    """Test category configuration."""
    config = Config()
    assert len(config.CATEGORIES) == 5
    assert "Technical issue" in config.CATEGORIES


def test_config_split_ratios():
    """Test split ratios sum to 1."""
    config = Config()
    total = config.TRAIN_RATIO + config.VAL_RATIO + config.TEST_RATIO
    assert abs(total - 1.0) < 0.01


def test_config_to_dict():
    """Test config to dict conversion."""
    config = Config()
    config_dict = config.to_dict()
    assert 'model_name' in config_dict
    assert 'num_labels' in config_dict
    assert config_dict['num_labels'] == 5
