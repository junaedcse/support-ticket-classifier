from ticket_classifier import TicketClassifier
from ticket_classifier.config import Config
import pandas as pd

# Load model and training data
classifier = TicketClassifier(Config())
classifier.load('models/distilbert_classifier')

train = pd.read_csv('data/train.csv')
sample = train.head(10)

# Predict on training samples
results = classifier.predict(sample['text'].tolist())

print("Training Data Predictions:")
print("="*70)
for i, (text, true_label, pred, conf) in enumerate(zip(
    sample['text'], sample['label'], results['predictions'], results['confidences']
)):
    print(f"\nSample {i+1}:")
    print(f"Text: {text[:100]}...")
    print(f"True label: {true_label}")
    print(f"Predicted: {pred}")
    print(f"Confidence: {conf:.2%}")
    print(f"Correct: {'✅' if true_label == pred else '❌'}")

print("\n" + "="*70)
print("If model performs well on training data but fails on test data:")
print("→ Data leakage or label mismatch issue")
print("If model also fails on training data:")
print("→ Training didn't work properly")