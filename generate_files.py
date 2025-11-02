"""Generate all remaining project files."""
from pathlib import Path

# Models - classifier.py
classifier_code = '''"""DistilBERT-based ticket classifier model."""
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import torch
from torch.utils.data import DataLoader
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    AdamW,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import pandas as pd
from ticket_classifier.config import Config
from ticket_classifier.utils import set_seed, format_time

logger = logging.getLogger(__name__)

class TicketClassifier:
    """DistilBERT-based classifier for support tickets."""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.device = self.config.get_device()
        self.tokenizer = None
        self.model = None
        self.label2id = {label: idx for idx, label in enumerate(self.config.CATEGORIES)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        
    def initialize_model(self):
        """Initialize model and tokenizer."""
        logger.info(f"Initializing {self.config.MODEL_NAME} on {self.device}")
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.config.MODEL_NAME)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.config.MODEL_NAME,
            num_labels=self.config.NUM_LABELS
        )
        self.model.to(self.device)
        
    def prepare_data(self, df: pd.DataFrame) -> DataLoader:
        """Prepare dataloader from DataFrame."""
        encodings = self.tokenizer(
            df['text'].tolist(),
            truncation=True,
            padding=True,
            max_length=self.config.MAX_LENGTH,
            return_tensors='pt'
        )
        
        dataset = torch.utils.data.TensorDataset(
            encodings['input_ids'],
            encodings['attention_mask'],
            torch.tensor(df['label'].values)
        )
        
        return DataLoader(dataset, batch_size=self.config.BATCH_SIZE, shuffle=True)
    
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        """Train the model."""
        set_seed(self.config.RANDOM_SEED)
        
        if self.model is None:
            self.initialize_model()
        
        train_loader = self.prepare_data(train_df)
        val_loader = self.prepare_data(val_df)
        
        optimizer = AdamW(self.model.parameters(), lr=self.config.LEARNING_RATE, 
                         weight_decay=self.config.WEIGHT_DECAY)
        
        total_steps = len(train_loader) * self.config.NUM_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=self.config.WARMUP_STEPS,
            num_training_steps=total_steps
        )
        
        logger.info(f"Starting training for {self.config.NUM_EPOCHS} epochs")
        
        for epoch in range(self.config.NUM_EPOCHS):
            self.model.train()
            total_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
            for batch in pbar:
                input_ids, attention_mask, labels = [b.to(self.device) for b in batch]
                
                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_loss = total_loss / len(train_loader)
            val_acc = self.evaluate(val_loader)
            logger.info(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Acc={val_acc:.4f}")
    
    def evaluate(self, dataloader: DataLoader) -> float:
        """Evaluate model on dataloader."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids, attention_mask, labels = [b.to(self.device) for b in batch]
                outputs = self.model(input_ids, attention_mask=attention_mask)
                predictions = torch.argmax(outputs.logits, dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        
        return correct / total
    
    def predict(self, texts: list) -> Dict[str, Any]:
        """Make predictions on text list."""
        self.model.eval()
        
        encodings = self.tokenizer(
            texts, truncation=True, padding=True,
            max_length=self.config.MAX_LENGTH, return_tensors='pt'
        )
        
        with torch.no_grad():
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            outputs = self.model(input_ids, attention_mask=attention_mask)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(probs, dim=1)
            confidences = torch.max(probs, dim=1)[0]
        
        return {
            'predictions': [self.id2label[p.item()] for p in predictions],
            'confidences': confidences.cpu().tolist()
        }
    
    def save(self, save_dir: str):
        """Save model and tokenizer."""
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load(self, load_dir: str):
        """Load model and tokenizer."""
        logger.info(f"Loading model from {load_dir}")
        self.tokenizer = DistilBertTokenizer.from_pretrained(load_dir)
        self.model = DistilBertForSequenceClassification.from_pretrained(load_dir)
        self.model.to(self.device)
'''

Path('ticket_classifier/models/classifier.py').write_text(classifier_code)
print("Created models/classifier.py")

# Evaluation - evaluator.py
evaluator_code = '''"""Model evaluation module."""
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
        logger.info(f"\\nClassification Report:\\n{report}")
        return report
'''

Path('ticket_classifier/evaluation/evaluator.py').write_text(evaluator_code)
print("Created evaluation/evaluator.py")

print("File generation complete!")
