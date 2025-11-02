"""Configuration management for ticket classifier."""
import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Central configuration class."""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    MODELS_DIR = PROJECT_ROOT / "models"
    EVALUATION_DIR = PROJECT_ROOT / "evaluation"
    
    # Model configuration
    MODEL_NAME = "distilbert-base-uncased"
    NUM_LABELS = 5
    MAX_LENGTH = 256
    
    # Training hyperparameters
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 3
    WARMUP_STEPS = 500
    WEIGHT_DECAY = 0.01
    RANDOM_SEED = 42
    
    # Data split ratios
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Categories
    CATEGORIES = [
        "Billing inquiry",
        "Cancellation request",
        "Product inquiry",
        "Refund request",
        "Technical issue"
    ]
    
    # Preprocessing
    REMOVE_PII = True
    MIN_TEXT_LENGTH = 10
    
    @classmethod
    def get_device(cls) -> str:
        """Get compute device (MPS for Mac M1/M2, CPU otherwise)."""
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "model_name": cls.MODEL_NAME,
            "num_labels": cls.NUM_LABELS,
            "max_length": cls.MAX_LENGTH,
            "batch_size": cls.BATCH_SIZE,
            "learning_rate": cls.LEARNING_RATE,
            "num_epochs": cls.NUM_EPOCHS,
            "random_seed": cls.RANDOM_SEED,
            "device": cls.get_device(),
        }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories."""
        cls.DATA_DIR.mkdir(exist_ok=True, parents=True)
        cls.MODELS_DIR.mkdir(exist_ok=True, parents=True)
        cls.EVALUATION_DIR.mkdir(exist_ok=True, parents=True)
