"""Utility functions for ticket classifier."""
import re
import random
import logging
from typing import Optional
import numpy as np
import torch


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level
        
    Returns:
        Configured logger
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def clean_text(text: str, remove_pii: bool = True) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text
        remove_pii: Whether to remove PII patterns
        
    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    if remove_pii:
        # Remove emails
        text = re.sub(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            '[EMAIL]',
            text
        )
        # Remove phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        # Remove URLs
        text = re.sub(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|'
            r'(?:%[0-9a-fA-F][0-9a-fA-F]))+',
            '[URL]',
            text
        )
        # Remove IDs
        text = re.sub(r'\b(?:ID|id|#)\s*:?\s*\d+\b', '[ID]', text)
        # Remove zip codes
        text = re.sub(r'\b\d{5}(-\d{4})?\b', '[ZIP]', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def format_time(seconds: float) -> str:
    """
    Format time in seconds to readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds/60:.2f}m"
    return f"{seconds/3600:.2f}h"


logger = setup_logging()
