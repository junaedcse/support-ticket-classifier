"""Data preprocessing module for ticket classification."""
import logging
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from sklearn.model_selection import train_test_split
from ticket_classifier.config import Config
from ticket_classifier.utils import clean_text

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handle data loading, cleaning, and splitting."""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.label2id = {label: idx for idx, label in enumerate(self.config.CATEGORIES)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
    
    def load_raw_data(self, filepath: str) -> pd.DataFrame:
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} records")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data...")
        pii_cols = ['Customer Name', 'Customer Email', 'Customer ID', 'Ticket ID']
        df = df.drop(columns=[c for c in pii_cols if c in df.columns], errors='ignore')
        
        df['Ticket Subject'] = df['Ticket Subject'].fillna('')
        df['Ticket Description'] = df['Ticket Description'].fillna('')
        
        df['text'] = (df['Ticket Subject'].apply(lambda x: clean_text(x, self.config.REMOVE_PII)) + 
                     ' ' + df['Ticket Description'].apply(lambda x: clean_text(x, self.config.REMOVE_PII)))
        
        df = df[df['text'].str.len() >= self.config.MIN_TEXT_LENGTH].copy()
        df = df[['text', 'Ticket Type']].copy()
        df = df.rename(columns={'Ticket Type': 'label'})
        df = df.drop_duplicates(subset=['text']).dropna()
        
        logger.info(f"Cleaned: {len(df)} records")
        return df
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_val, test = train_test_split(df, test_size=self.config.TEST_RATIO, 
                                           random_state=self.config.RANDOM_SEED, stratify=df['label'])
        val_ratio = self.config.VAL_RATIO / (self.config.TRAIN_RATIO + self.config.VAL_RATIO)
        train, val = train_test_split(train_val, test_size=val_ratio, 
                                      random_state=self.config.RANDOM_SEED, stratify=train_val['label'])
        logger.info(f"Split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        return train, val, test
    
    def encode_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['label'] = df['label'].map(self.label2id)
        return df
    
    def process(self, input_file: str, save_splits: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        df = self.load_raw_data(input_file)
        df = self.clean_data(df)
        train, val, test = self.split_data(df)
        train, val, test = self.encode_labels(train), self.encode_labels(val), self.encode_labels(test)
        
        if save_splits:
            self.config.DATA_DIR.mkdir(exist_ok=True, parents=True)
            train.to_csv(self.config.DATA_DIR / 'train.csv', index=False)
            val.to_csv(self.config.DATA_DIR / 'val.csv', index=False)
            test.to_csv(self.config.DATA_DIR / 'test.csv', index=False)
            logger.info(f"Saved splits to {self.config.DATA_DIR}")
        
        return train, val, test
