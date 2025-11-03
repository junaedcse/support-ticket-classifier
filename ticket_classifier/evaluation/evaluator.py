"""Model evaluation module."""
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from ticket_classifier.config import Config

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation."""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.results = {}
        
    def evaluate(self, y_true: list, y_pred: list, y_proba: Optional[list] = None) -> Dict[str, Any]:
        """Comprehensive evaluation."""
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=list(range(self.config.NUM_LABELS))
        )
        
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro'
        )
        
        # Per-class metrics
        per_class_metrics = {}
        for idx, label in enumerate(self.config.CATEGORIES):
            per_class_metrics[label] = {
                'precision': float(precision[idx]),
                'recall': float(recall[idx]),
                'f1-score': float(f1[idx]),
                'support': int(support[idx])
            }
        
        self.results = {
            'accuracy': float(accuracy),
            'macro_precision': float(macro_p),
            'macro_recall': float(macro_r),
            'macro_f1': float(macro_f1),
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Macro F1: {macro_f1:.4f}")
        
        return self.results
    
    def plot_confusion_matrix(self, y_true: list, y_pred: list, save_path: str):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.config.CATEGORIES,
                   yticklabels=self.config.CATEGORIES)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {save_path}")
    
    def plot_per_class_metrics(self, save_path: str):
        """Plot per-class metrics."""
        if not self.results:
            logger.warning("No results to plot")
            return
        
        metrics_df = pd.DataFrame(self.results['per_class_metrics']).T
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, metric in enumerate(['precision', 'recall', 'f1-score']):
            axes[idx].bar(range(len(metrics_df)), metrics_df[metric])
            axes[idx].set_title(f'{metric.capitalize()} by Class')
            axes[idx].set_xticks(range(len(metrics_df)))
            axes[idx].set_xticklabels(metrics_df.index, rotation=45, ha='right')
            axes[idx].set_ylim(0, 1)
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Per-class metrics plot saved to {save_path}")
    
    def save_results(self, save_path: str):
        """Save evaluation results to JSON."""
        Path(save_path).parent.mkdir(exist_ok=True, parents=True)
        with open(save_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"Results saved to {save_path}")
    
    def generate_report(self, y_true: list, y_pred: list):
        """Generate and print classification report."""
        report = classification_report(
            y_true, y_pred,
            target_names=self.config.CATEGORIES,
            digits=4
        )
        logger.info(f"\nClassification Report:\n{report}")
        return report
