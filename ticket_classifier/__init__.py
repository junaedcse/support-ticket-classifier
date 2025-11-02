"""
Ticket Classifier Package
Production-grade support ticket classification using DistilBERT.
"""

__version__ = "2.0.0"
__author__ = "ML Engineer"

from ticket_classifier.data.preprocessing import DataPreprocessor
from ticket_classifier.models.classifier import TicketClassifier
from ticket_classifier.evaluation.evaluator import ModelEvaluator

__all__ = [
    "DataPreprocessor",
    "TicketClassifier", 
    "ModelEvaluator",
]
