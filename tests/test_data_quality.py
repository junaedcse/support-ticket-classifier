#!/usr/bin/env python3
"""Check data quality issues."""

import pandas as pd

print("="*70)
print("DATA QUALITY CHECK")
print("="*70)

# Load training data
train = pd.read_csv('data/train.csv')

print(f"\n[1/5] Basic Info:")
print(f"  Rows: {len(train)}")
print(f"  Columns: {train.columns.tolist()}")

print(f"\n[2/5] Label Check:")
print(f"  Unique labels: {sorted(train['label'].unique())}")
print(f"  Expected: [0, 1, 2, 3, 4]")

label_counts = train['label'].value_counts().sort_index()
for label, count in label_counts.items():
    print(f"    Label {label}: {count} samples")

print(f"\n[3/5] Text Quality Check:")
print(f"  Sample texts:")
for i, text in enumerate(train['text'].head(3)):
    print(f"\n  Sample {i+1}:")
    print(f"    {text[:200]}...")

print(f"\n[4/5] Placeholder Check:")
placeholders = ['{product_purchased}', '{customer_name}', '{order_id}']
for placeholder in placeholders:
    count = train['text'].str.contains(placeholder, regex=False).sum()
    if count > 0:
        print(f"  ❌ Found '{placeholder}' in {count} records!")
        print(f"     This should have been replaced during preprocessing!")
    else:
        print(f"  ✅ No '{placeholder}' found")

print(f"\n[5/5] Text Length Check:")
train['text_length'] = train['text'].str.len()
print(f"  Mean length: {train['text_length'].mean():.0f} chars")
print(f"  Min length: {train['text_length'].min()} chars")
print(f"  Max length: {train['text_length'].max()} chars")

if train['text_length'].min() < 10:
    print(f"  ⚠️  Some texts are very short (< 10 chars)!")

print("\n" + "="*70)