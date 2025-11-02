#!/usr/bin/env python3
"""Evaluate with CPU only (no MPS)."""
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'

# Force CPU
import torch
torch.backends.mps.is_available = lambda: False

# Now run the actual evaluation
import sys
sys.path.insert(0, '.')

from ticket_classifier.scripts.evaluate import main
main()