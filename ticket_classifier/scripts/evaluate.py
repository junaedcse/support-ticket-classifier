"""Evaluation script for ticket classifier."""
import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ticket_classifier.config import Config
from ticket_classifier.models.classifier import TicketClassifier
from ticket_classifier.evaluation.evaluator import ModelEvaluator
from ticket_classifier.utils import setup_logging

logger = setup_logging()


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate ticket classifier")
    parser.add_argument('--model_dir', type=str, required=True,
                       help='Directory with trained model')
    parser.add_argument('--test_file', type=str, default='data/test.csv',
                       help='Path to test CSV file')
    parser.add_argument('--output_dir', type=str, default='evaluation',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Setup
    config = Config()
    config.create_directories()
    
    logger.info("="*70)
    logger.info("EVALUATING TICKET CLASSIFIER")
    logger.info("="*70)
    
    # Load model
    logger.info("\n[1/4] Loading model...")
    classifier = TicketClassifier(config)
    classifier.load(args.model_dir)
    
    # Load test data
    logger.info("\n[2/4] Loading test data...")
    test_df = pd.read_csv(args.test_file)
    logger.info(f"Test set size: {len(test_df)}")
    
    # Make predictions
    logger.info("\n[3/4] Making predictions...")
    results = classifier.predict(test_df['text'].tolist())
    
    # Map predictions back to IDs
    pred_labels = [classifier.label2id[p] for p in results['predictions']]
    
    # Evaluate
    logger.info("\n[4/4] Computing metrics...")
    evaluator = ModelEvaluator(config)
    metrics = evaluator.evaluate(test_df['label'].tolist(), pred_labels)
    
    # Generate report
    evaluator.generate_report(test_df['label'].tolist(), pred_labels)
    
    # Save results
    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    evaluator.save_results(str(output_path / 'metrics.json'))
    evaluator.plot_confusion_matrix(
        test_df['label'].tolist(), 
        pred_labels,
        str(output_path / 'confusion_matrix.png')
    )
    evaluator.plot_per_class_metrics(str(output_path / 'per_class_metrics.png'))
    
    # Save predictions
    test_df['predicted_label'] = pred_labels
    test_df['predicted_category'] = results['predictions']
    test_df['confidence'] = results['confidences']
    test_df.to_csv(output_path / 'predictions.csv', index=False)
    
    logger.info("\n" + "="*70)
    logger.info("EVALUATION COMPLETE!")
    logger.info("="*70)
    logger.info(f"Results saved to: {output_path}")
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
