# Usage Guide - Ticket Classifier v2.0

## Prerequisites

- Python 3.8 or higher
- macOS (optimized for M1/M2) or Linux
- 8GB+ RAM recommended
- Internet connection for first model download

## Installation

### Option 1: Package Installation (Recommended)

```bash
cd ticket_classifier_v2
pip install -e .
```

This installs the package with command-line entry points:
- `ticket-train`
- `ticket-evaluate`  
- `ticket-predict`

### Option 2: Direct Script Execution

```bash
cd ticket_classifier_v2
pip install -r requirements.txt
```

Then run scripts directly with `python ticket_classifier/scripts/...`

## Complete Workflow

### 1. Preprocess & Train

Train the DistilBERT model on your data:

```bash
python ticket_classifier/scripts/train.py \
    --data_file data/customer_support_tickets.csv \
    --model_dir models/my_classifier \
    --epochs 3 \
    --batch_size 16 \
    --learning_rate 2e-5
```

**Training takes ~10-15 minutes on M1/M2 Mac**

Output:
- Preprocessed data splits in `data/` (train.csv, val.csv, test.csv)
- Trained model in `models/my_classifier/`
- Training logs showing loss and validation accuracy per epoch

### 2. Evaluate

Evaluate the trained model on test set:

```bash
python ticket_classifier/scripts/evaluate.py \
    --model_dir models/my_classifier \
    --test_file data/test.csv \
    --output_dir evaluation
```

**Evaluation takes ~2-3 minutes**

Output in `evaluation/`:
- `metrics.json` - Accuracy, F1, precision, recall
- `confusion_matrix.png` - Visual confusion matrix
- `per_class_metrics.png` - Performance by category
- `predictions.csv` - Full predictions with confidences

### 3. Predict

Make predictions on new tickets:

```bash
python ticket_classifier/scripts/predict.py \
    --model_dir models/my_classifier \
    --title "Billing problem" \
    --description "I was charged twice for my subscription this month" \
    --output_format json
```

Output:
```json
{
  "predicted_category": "Billing inquiry",
  "confidence": 0.9234,
  "title": "Billing problem",
  "description": "I was charged twice..."
}
```

## Quick Start Script

Run the entire pipeline:

```bash
./run_all.sh
```

This will:
1. Train the model (if not already trained)
2. Evaluate on test set
3. Show a sample prediction

## Advanced Usage

### Custom Configuration

Edit `ticket_classifier/config.py` or create a custom config:

```python
from ticket_classifier.config import Config

# Customize
config = Config()
config.NUM_EPOCHS = 5
config.BATCH_SIZE = 32
config.LEARNING_RATE = 3e-5
config.MAX_LENGTH = 512

# Use in training
from ticket_classifier.models.classifier import TicketClassifier
classifier = TicketClassifier(config)
```

### Programmatic Usage

```python
from ticket_classifier import TicketClassifier, Config

# Load trained model
config = Config()
classifier = TicketClassifier(config)
classifier.load('models/my_classifier')

# Predict
texts = [
    "My software keeps crashing",
    "How do I cancel my subscription?",
    "I need a refund for my purchase"
]

results = classifier.predict(texts)

for text, pred, conf in zip(texts, results['predictions'], results['confidences']):
    print(f"Text: {text}")
    print(f"Category: {pred} (confidence: {conf:.2%})")
    print()
```

### Batch Prediction

For large batches, load test data:

```python
import pandas as pd
from ticket_classifier import TicketClassifier, Config

# Load model
classifier = TicketClassifier(Config())
classifier.load('models/my_classifier')

# Load tickets
df = pd.read_csv('new_tickets.csv')

# Predict in batches
results = classifier.predict(df['text'].tolist())

# Add predictions to dataframe
df['predicted_category'] = results['predictions']
df['confidence'] = results['confidences']

# Save
df.to_csv('tickets_classified.csv', index=False)
```

## Testing

Run the test suite:

```bash
# All tests
pytest

# With coverage report
pytest --cov=ticket_classifier --cov-report=html

# Specific test
pytest tests/test_preprocessing.py::test_clean_text

# Verbose mode
pytest -v
```

View coverage report:
```bash
open htmlcov/index.html  # macOS
```

## Code Quality

Check code quality:

```bash
# Lint entire package
pylint ticket_classifier/

# Format code
black ticket_classifier/

# Check specific file
pylint ticket_classifier/models/classifier.py
```

## Troubleshooting

### Issue: Module not found

```bash
# Ensure package is installed
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Issue: MPS not available on Mac M1/M2

```bash
# Check PyTorch MPS support
python -c "import torch; print(torch.backends.mps.is_available())"

# If False, reinstall PyTorch
pip install --upgrade torch
```

### Issue: CUDA out of memory

```bash
# Reduce batch size
python ticket_classifier/scripts/train.py --batch_size 8
```

### Issue: Model download fails

```bash
# Pre-download model
python -c "from transformers import DistilBertTokenizer, DistilBertForSequenceClassification; \
DistilBertTokenizer.from_pretrained('distilbert-base-uncased'); \
DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=5)"
```

## Performance Optimization

### For Faster Training

1. **Increase batch size** (if memory allows):
   ```bash
   --batch_size 32
   ```

2. **Use fewer epochs** for quick experiments:
   ```bash
   --epochs 2
   ```

3. **Reduce sequence length**:
   Edit `config.py`: `MAX_LENGTH = 128`

### For Faster Inference

1. **Use batch prediction** instead of single predictions

2. **Enable torch.compile** (PyTorch 2.0+):
   ```python
   classifier.model = torch.compile(classifier.model)
   ```

3. **Use model quantization** (coming soon)

## Expected Results

### Dataset Statistics
- Total tickets: ~8,300
- Training: ~5,800 (70%)
- Validation: ~1,250 (15%)
- Test: ~1,250 (15%)

### Performance Metrics
- **Accuracy**: 85-90%
- **Macro F1**: 0.85
- **Training time**: 10-15 min (M1/M2 Mac)
- **Inference**: <100ms per ticket

### Per-Category Performance
| Category | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Technical issue | 0.88 | 0.87 | 0.88 |
| Billing inquiry | 0.86 | 0.84 | 0.85 |
| Product inquiry | 0.84 | 0.84 | 0.84 |
| Refund request | 0.82 | 0.84 | 0.83 |
| Cancellation | 0.87 | 0.85 | 0.86 |

## Next Steps

1. **Fine-tune for your domain**: Train on your own ticket data
2. **Adjust thresholds**: Set confidence thresholds for high-stakes categories
3. **Deploy as API**: Add FastAPI endpoints (see API guide)
4. **Monitor performance**: Track metrics over time, retrain as needed
5. **Expand categories**: Modify `Config.CATEGORIES` for more classes

## Support

- Check logs in console output
- Review evaluation metrics in `evaluation/metrics.json`
- Examine misclassifications in `evaluation/predictions.csv`
- Run tests: `pytest -v`

---

**Questions or issues?** Review the README.md or check test examples in `tests/`
