import pandas as pd

train = pd.read_csv('data/train.csv')
val = pd.read_csv('data/val.csv')
test = pd.read_csv('data/test.csv')

print("Label Distribution Comparison:")
print("="*70)

# Train
train_dist = train['label'].value_counts().sort_index()
print("\nTrain:")
for label, count in train_dist.items():
    print(f"  Label {label}: {count} ({count/len(train)*100:.1f}%)")

# Val
val_dist = val['label'].value_counts().sort_index()
print("\nValidation:")
for label, count in val_dist.items():
    print(f"  Label {label}: {count} ({count/len(val)*100:.1f}%)")

# Test
test_dist = test['label'].value_counts().sort_index()
print("\nTest:")
for label, count in test_dist.items():
    print(f"  Label {label}: {count} ({count/len(test)*100:.1f}%)")

# Check if distributions are similar
print("\n" + "="*70)
print("Distribution should be similar across splits")
print("If very different, indicates stratification issue")