import pandas as pd
from ticket_classifier.config import Config

config = Config()
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print("Checking label mapping consistency...")
print(f"Expected categories: {config.CATEGORIES}")
print()

# Check unique labels
print(f"Train labels: {sorted(train['label'].unique())}")
print(f"Test labels: {sorted(test['label'].unique())}")

# Check if they match
if set(train['label'].unique()) != set(test['label'].unique()):
    print("\n❌ LABEL MISMATCH! Train and test have different labels")
else:
    print("\n✅ Labels consistent across splits")

# Sample from each label
print("\nSample texts by label:")
for label in sorted(train['label'].unique()):
    sample = train[train['label'] == label]['text'].iloc[0]
    print(f"\nLabel {label}:")
    print(f"  {sample[:150]}...")