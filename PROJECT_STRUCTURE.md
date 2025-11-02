# Project Structure

## Overview

```
ticket_classifier_v2/
├── ticket_classifier/           # Main package
│   ├── __init__.py
│   ├── config.py               # Central configuration
│   ├── utils.py                # Utility functions
│   │
│   ├── data/                   # Data processing
│   │   ├── __init__.py
│   │   └── preprocessing.py    # DataPreprocessor class
│   │
│   ├── models/                 # Model definitions
│   │   ├── __init__.py
│   │   └── classifier.py       # TicketClassifier (DistilBERT)
│   │
│   ├── evaluation/             # Evaluation framework
│   │   ├── __init__.py
│   │   └── evaluator.py        # ModelEvaluator class
│   │
│   └── scripts/                # CLI scripts
│       ├── __init__.py
│       ├── train.py            # Training script
│       ├── evaluate.py         # Evaluation script
│       └── predict.py          # Prediction script
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── test_config.py
│   └── test_preprocessing.py
│
├── data/                       # Data directory (created at runtime)
│   ├── customer_support_tickets.csv  # Raw data
│   ├── train.csv              # Training set
│   ├── val.csv                # Validation set
│   └── test.csv               # Test set
│
├── models/                     # Model storage (created at runtime)
│   └── distilbert_classifier/ # Trained model
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer files
│
├── evaluation/                 # Evaluation outputs (created at runtime)
│   ├── metrics.json           # Performance metrics
│   ├── confusion_matrix.png   # Confusion matrix plot
│   ├── per_class_metrics.png  # Per-class performance
│   └── predictions.csv        # Test predictions
│
├── docs/                       # Documentation
│
├── setup.py                    # Package setup
├── requirements.txt            # Dependencies
├── pytest.ini                  # Pytest configuration
├── .pylintrc                   # Pylint configuration
├── README.md                   # Main documentation
├── USAGE_GUIDE.md              # Usage instructions
├── PROJECT_STRUCTURE.md        # This file
└── run_all.sh                  # Pipeline execution script
```

## Key Components

### Core Package (`ticket_classifier/`)

#### `config.py`
- Central configuration management
- Model hyperparameters
- Data split ratios
- Device selection (MPS/CUDA/CPU)
- Category definitions

#### `utils.py`
- Logging setup
- Seed setting for reproducibility
- Text cleaning functions
- Helper utilities

### Data Module (`ticket_classifier/data/`)

#### `preprocessing.py` - `DataPreprocessor`
**Purpose**: Handle all data preprocessing tasks

**Key Methods**:
- `load_raw_data()`: Load CSV files
- `clean_data()`: PII removal, text normalization
- `split_data()`: Stratified train/val/test split
- `encode_labels()`: Convert categories to integers
- `process()`: Complete preprocessing pipeline

**Attributes**:
- `label2id`: Category name → integer mapping
- `id2label`: Integer → category name mapping
- `config`: Configuration object

### Models Module (`ticket_classifier/models/`)

#### `classifier.py` - `TicketClassifier`
**Purpose**: DistilBERT-based ticket classifier

**Key Methods**:
- `initialize_model()`: Load DistilBERT model and tokenizer
- `prepare_data()`: Create PyTorch DataLoader
- `train()`: Fine-tune model on training data
- `evaluate()`: Compute accuracy on validation/test
- `predict()`: Make predictions on new text
- `save()`: Save model to disk
- `load()`: Load trained model

**Attributes**:
- `model`: DistilBERT model instance
- `tokenizer`: DistilBERT tokenizer
- `device`: Compute device (MPS/CUDA/CPU)
- `config`: Configuration object

### Evaluation Module (`ticket_classifier/evaluation/`)

#### `evaluator.py` - `ModelEvaluator`
**Purpose**: Comprehensive model evaluation

**Key Methods**:
- `evaluate()`: Compute all metrics
- `plot_confusion_matrix()`: Generate confusion matrix plot
- `plot_per_class_metrics()`: Plot precision/recall/F1 by class
- `save_results()`: Save metrics to JSON
- `generate_report()`: Print classification report

**Outputs**:
- Overall accuracy
- Macro-averaged precision/recall/F1
- Per-class metrics
- Confusion matrix
- Visualizations

### Scripts Module (`ticket_classifier/scripts/`)

#### `train.py`
**Purpose**: Train DistilBERT classifier

**Arguments**:
- `--data_file`: Path to raw CSV
- `--model_dir`: Where to save model
- `--epochs`: Number of training epochs
- `--batch_size`: Training batch size
- `--learning_rate`: Learning rate

**Output**:
- Trained model in `model_dir`
- Data splits in `data/`

#### `evaluate.py`
**Purpose**: Evaluate trained model

**Arguments**:
- `--model_dir`: Trained model directory
- `--test_file`: Test data CSV
- `--output_dir`: Where to save results

**Output**:
- `metrics.json`: Numerical results
- `confusion_matrix.png`: Confusion matrix
- `per_class_metrics.png`: Performance charts
- `predictions.csv`: Test predictions

#### `predict.py`
**Purpose**: Make predictions on new tickets

**Arguments**:
- `--model_dir`: Trained model directory
- `--title`: Ticket title
- `--description`: Ticket description
- `--output_format`: json or text

**Output**:
- Predicted category
- Confidence score

### Tests (`tests/`)

#### `test_config.py`
- Configuration validation
- Category checks
- Split ratio verification

#### `test_preprocessing.py`
- Text cleaning tests
- PII removal validation
- Data split tests
- Label encoding tests

## Data Flow

```
Raw CSV
   ↓
DataPreprocessor.process()
   ├── PII removal
   ├── Text cleaning
   ├── Train/val/test split
   └── Label encoding
   ↓
train.csv, val.csv, test.csv
   ↓
TicketClassifier.train()
   ├── Tokenization
   ├── DistilBERT fine-tuning
   └── Validation
   ↓
Trained Model (saved to disk)
   ↓
TicketClassifier.predict()
   ├── Tokenization
   ├── Forward pass
   └── Softmax
   ↓
Predictions + Confidences
   ↓
ModelEvaluator.evaluate()
   ├── Metrics computation
   ├── Visualization
   └── Report generation
   ↓
Evaluation Results
```

## Configuration

### Default Hyperparameters

```python
MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 5
MAX_LENGTH = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42
```

### Data Splits

```python
TRAIN_RATIO = 0.70  # 70%
VAL_RATIO = 0.15    # 15%
TEST_RATIO = 0.15   # 15%
```

### Categories

```python
CATEGORIES = [
    "Billing inquiry",
    "Cancellation request",
    "Product inquiry",
    "Refund request",
    "Technical issue"
]
```

## Dependencies

### Core ML
- `torch>=2.0.0`: PyTorch framework
- `transformers>=4.30.0`: Hugging Face Transformers
- `datasets>=2.12.0`: Dataset utilities
- `accelerate>=0.20.0`: Training acceleration

### Data & Evaluation
- `pandas>=2.0.0`: Data manipulation
- `numpy>=1.24.0`: Numerical operations
- `scikit-learn>=1.3.0`: Metrics and utilities
- `matplotlib>=3.7.0`: Plotting
- `seaborn>=0.12.0`: Statistical visualizations

### Development
- `pytest>=7.3.0`: Testing framework
- `pylint>=2.17.0`: Code quality
- `black>=23.0.0`: Code formatting

## Entry Points

When installed as package (`pip install -e .`):

```bash
ticket-train          → ticket_classifier.scripts.train:main
ticket-evaluate       → ticket_classifier.scripts.evaluate:main
ticket-predict        → ticket_classifier.scripts.predict:main
```

## Development Workflow

1. **Make changes** to code
2. **Run tests**: `pytest`
3. **Check quality**: `pylint ticket_classifier/`
4. **Format code**: `black ticket_classifier/`
5. **Commit changes**

## Deployment Considerations

- **Model size**: ~250MB (DistilBERT)
- **Memory**: ~2GB RAM for inference
- **GPU**: Optional but recommended
- **Mac M1/M2**: Automatically uses MPS
- **CPU**: Slower but functional

## Extension Points

To extend the system:

1. **Add new preprocessing**: Extend `DataPreprocessor`
2. **Try different models**: Modify `TicketClassifier`
3. **Add metrics**: Extend `ModelEvaluator`
4. **New categories**: Update `Config.CATEGORIES`
5. **API endpoints**: Add FastAPI wrapper (future)

---

**Last updated**: 2024
