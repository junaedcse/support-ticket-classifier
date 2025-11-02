import pandas as pd

# Load all splits
train = pd.read_csv('data/train.csv')
val = pd.read_csv('data/val.csv')
test = pd.read_csv('data/test.csv')

print("Split Sizes:")
print(f"Train: {len(train)}")
print(f"Val: {len(val)}")
print(f"Test: {len(test)}")
print(f"Total: {len(train) + len(val) + len(test)}")
print()

# Check for duplicates across splits
print("Checking for leakage...")

# Method 1: Check by text
train_texts = set(train['text'].values)
val_texts = set(val['text'].values)
test_texts = set(test['text'].values)

train_val_overlap = train_texts.intersection(val_texts)
train_test_overlap = train_texts.intersection(test_texts)
val_test_overlap = val_texts.intersection(test_texts)

print(f"Train-Val overlap: {len(train_val_overlap)} records")
print(f"Train-Test overlap: {len(train_test_overlap)} records")
print(f"Val-Test overlap: {len(val_test_overlap)} records")

if len(train_test_overlap) > 0:
    print("\n❌ DATA LEAKAGE DETECTED!")
    print(f"Example leaked text: {list(train_test_overlap)[0][:100]}...")
else:
    print("\n✅ No text-based leakage detected")

# Method 2: Check if any identifier columns exist
print("\nColumn names:")
print(train.columns.tolist())