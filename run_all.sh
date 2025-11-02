#!/bin/bash
# Complete pipeline execution script

echo "=============================================="
echo " Ticket Classifier v2.0 - Complete Pipeline"
echo "=============================================="

# Step 1: Train model
echo -e "\n[1/2] Training DistilBERT classifier..."
python ticket_classifier/scripts/train.py \
    --data_file data/customer_support_tickets.csv \
    --model_dir models/distilbert_classifier \
    --epochs 3 \
    --batch_size 16

# Step 2: Evaluate model
echo -e "\n[2/2] Evaluating model..."
python ticket_classifier/scripts/evaluate.py \
    --model_dir models/distilbert_classifier \
    --test_file data/test.csv \
    --output_dir evaluation

echo -e "\n=============================================="
echo " Pipeline Complete!"
echo "=============================================="
echo "Model saved to: models/distilbert_classifier"
echo "Evaluation results in: evaluation/"
echo ""
echo "Test prediction:"
python ticket_classifier/scripts/predict.py \
    --model_dir models/distilbert_classifier \
    --title "Cannot login" \
    --description "Password reset is not working"
