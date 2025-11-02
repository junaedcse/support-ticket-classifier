"""Training script for ticket classifier."""
import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ticket_classifier.config import Config
from ticket_classifier.data.preprocessing import DataPreprocessor
from ticket_classifier.models.classifier import TicketClassifier
from ticket_classifier.utils import setup_logging, set_seed

logger = setup_logging()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train ticket classifier")
    parser.add_argument('--data_file', type=str, required=True,
                       help='Path to raw CSV data file')
    parser.add_argument('--model_dir', type=str, default='models/distilbert_classifier',
                       help='Directory to save trained model')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # Setup
    config = Config()
    config.NUM_EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.learning_rate
    config.create_directories()
    set_seed(config.RANDOM_SEED)
    
    logger.info("="*70)
    logger.info("TRAINING TICKET CLASSIFIER")
    logger.info("="*70)
    logger.info(f"Configuration: {config.to_dict()}")
    
    # Preprocess data
    logger.info("\n[1/3] Preprocessing data...")
    preprocessor = DataPreprocessor(config)
    train_df, val_df, test_df = preprocessor.process(args.data_file, save_splits=True)
    
    logger.info(f"Train size: {len(train_df)}")
    logger.info(f"Val size: {len(val_df)}")
    logger.info(f"Test size: {len(test_df)}")
    
    # Train model
    logger.info("\n[2/3] Training model...")
    classifier = TicketClassifier(config)
    classifier.train(train_df, val_df)
    
    # Save model
    logger.info("\n[3/3] Saving model...")
    classifier.save(args.model_dir)
    
    logger.info("\n" + "="*70)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*70)
    logger.info(f"Model saved to: {args.model_dir}")
    logger.info(f"Data splits saved to: {config.DATA_DIR}")


if __name__ == "__main__":
    main()
