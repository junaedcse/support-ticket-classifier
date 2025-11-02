"""Prediction script for ticket classifier."""
import argparse
import logging
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ticket_classifier.config import Config
from ticket_classifier.models.classifier import TicketClassifier
from ticket_classifier.utils import setup_logging

logger = setup_logging()


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description="Predict ticket category")
    parser.add_argument('--model_dir', type=str, required=True,
                       help='Directory with trained model')
    parser.add_argument('--title', type=str, required=True,
                       help='Ticket title')
    parser.add_argument('--description', type=str, required=True,
                       help='Ticket description')
    parser.add_argument('--output_format', type=str, default='json',
                       choices=['json', 'text'],
                       help='Output format')
    
    args = parser.parse_args()
    
    # Setup
    config = Config()
    
    # Load model
    classifier = TicketClassifier(config)
    classifier.load(args.model_dir)
    
    # Create input text
    text = f"{args.title} {args.description}"
    
    # Predict
    results = classifier.predict([text])
    
    # Format output
    prediction = {
        'predicted_category': results['predictions'][0],
        'confidence': float(results['confidences'][0]),
        'title': args.title,
        'description': args.description
    }
    
    if args.output_format == 'json':
        print(json.dumps(prediction, indent=2))
    else:
        print(f"Category: {prediction['predicted_category']}")
        print(f"Confidence: {prediction['confidence']:.4f}")


if __name__ == "__main__":
    main()
