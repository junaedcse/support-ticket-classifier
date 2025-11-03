#!/usr/bin/env python3
"""
Train directly on fixed data, with automatic text cleaning.
"""

import pandas as pd
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizer, 
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm import tqdm
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------------------------

def clean_text_data(df, split_name):
    """Automatically fix placeholder or corrupted text rows."""
    if 'text' not in df.columns:
        if 'Ticket Description' in df.columns:
            df = df.rename(columns={'Ticket Description': 'text'})
        else:
            logger.error(f"No text column found in {split_name}!")
            return df

    before = len(df)

    def is_corrupted(text):
        if not isinstance(text, str):
            return True
        text_lower = text.lower().strip()
        # Detect obvious placeholder or template patterns
        bad_patterns = [
            r"\{[^}]+\}",          # placeholders like {something}
            "placeholder", "xxx", "n/a", "na", "none",
            "a question or feature", 'item"',
            r"^$",                 # empty
        ]
        return any(re.search(p, text_lower) for p in bad_patterns)

    df = df[~df['text'].apply(is_corrupted)].copy()

    removed = before - len(df)
    if removed > 0:
        logger.warning(f"⚠️  {split_name}: removed {removed} corrupted rows.")
    else:
        logger.info(f"✅ {split_name}: no corrupted rows found.")

    # Basic cleanup: strip whitespace, remove duplicated fragments
    df['text'] = df['text'].apply(lambda t: re.sub(r'\s+', ' ', str(t)).strip())
    df = df.drop_duplicates(subset=['text'])

    return df.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TicketDataset(Dataset):
    """Simple dataset for tickets."""
    
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def train_epoch(model, dataloader, optimizer, scheduler, device):
    """Train for one epoch with live loss and accuracy display."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(dataloader, desc="Training", leave=True)

    for step, batch in enumerate(progress_bar, start=1):
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        logits = outputs.logits

        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # 🔥 Update progress bar dynamically
        avg_loss = total_loss / step
        accuracy = correct / total
        progress_bar.set_postfix({
            "step_loss": f"{loss.item():.4f}",
            "avg_loss": f"{avg_loss:.4f}",
            "acc": f"{accuracy:.4f}"
        })

    avg_loss = total_loss / len(dataloader)
    avg_acc = correct / total
    return avg_loss, avg_acc


def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("="*70)
    logger.info("DIRECT TRAINING ON FIXED DATA (AUTO-CLEAN ENABLED)")
    logger.info("="*70)
    
    if Path('data/train.csv').exists():
        logger.info("\n✅ Using existing splits from fix_data_permanently.py")
        train_df = pd.read_csv('data/train.csv')
        val_df = pd.read_csv('data/val.csv')
        test_df = pd.read_csv('data/test.csv')
    else:
        logger.error("❌ No train.csv found! Run fix_data_permanently.py first!")
        return
    
    logger.info(f"\nLoaded: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # --- 🔧 Auto-clean step added here ---
    train_df = clean_text_data(train_df, "Train")
    val_df = clean_text_data(val_df, "Val")
    test_df = clean_text_data(test_df, "Test")

    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    logger.info(f"\n✅ Using device: {device}")
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=5
    ).to(device)
    
    train_loader = DataLoader(
        TicketDataset(train_df['text'].values, train_df['label'].values, tokenizer),
        batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        TicketDataset(val_df['text'].values, val_df['label'].values, tokenizer),
        batch_size=32, shuffle=False
    )

    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * 3
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    # Training loop
    best_val_acc = 0
    for epoch in range(3):
        logger.info(f"\nEpoch {epoch+1}/3\n" + "-"*60)
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        logger.info(f"Train Loss {train_loss:.4f}, Acc {train_acc:.4f} | Val Loss {val_loss:.4f}, Acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            Path('models/distilbert_classifier').mkdir(parents=True, exist_ok=True)
            model.save_pretrained('models/distilbert_classifier')
            tokenizer.save_pretrained('models/distilbert_classifier')
            logger.info(f"✅ Saved best model (val_acc={val_acc:.4f})")

    logger.info("="*70)
    logger.info(f"TRAINING COMPLETE – Best Validation Accuracy: {best_val_acc*100:.2f}%")
    logger.info("="*70)

if __name__ == "__main__":
    main()
