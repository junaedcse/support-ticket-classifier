"""Tests for data preprocessing."""
import pytest
import pandas as pd
from ticket_classifier.data.preprocessing import DataPreprocessor
from ticket_classifier.config import Config


def test_clean_text():
    """Test text cleaning."""
    config = Config()
    preprocessor = DataPreprocessor(config)
    
    # Create sample data
    df = pd.DataFrame({
        'Ticket Subject': ['Test Subject'],
        'Ticket Description': ['Test description with email@test.com'],
        'Ticket Type': ['Technical issue']
    })
    
    cleaned = preprocessor.clean_data(df)
    assert '[EMAIL]' in cleaned['text'].iloc[0]
    assert len(cleaned) == 1


def test_label_encoding():
    """Test label encoding."""
    config = Config()
    preprocessor = DataPreprocessor(config)
    
    df = pd.DataFrame({
        'text': ['test text'],
        'label': ['Technical issue']
    })
    
    encoded = preprocessor.encode_labels(df)
    assert encoded['label'].iloc[0] == preprocessor.label2id['Technical issue']


def test_split_ratios():
    """Test data split ratios."""
    config = Config()
    preprocessor = DataPreprocessor(config)
    
    # Create larger sample
    df = pd.DataFrame({
        'text': [f'test {i}' for i in range(100)],
        'label': ['Technical issue'] * 100
    })
    
    train, val, test = preprocessor.split_data(df)
    
    total = len(train) + len(val) + len(test)
    assert abs(len(train) / total - config.TRAIN_RATIO) < 0.05
    assert abs(len(val) / total - config.VAL_RATIO) < 0.05
    assert abs(len(test) / total - config.TEST_RATIO) < 0.05
