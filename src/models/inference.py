"""
Inference module for TruthLens fake review detection.
"""

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from pathlib import Path

# Global variables
model = None
tokenizer = None
device = None


def load_model():
    """Load the trained model and tokenizer."""
    global model, tokenizer, device
    
    # Set device (CPU)
    device = torch.device('cpu')
    
    # Path to model (go up from src/models to project root)
    current_file = Path(__file__)
    project_root = current_file.parent.parent.parent
    model_path = project_root / "models" / "truthlens_model"
    
    print(f"Loading model from: {model_path}")
    
    # Load tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(str(model_path))
    
    # Load model
    model = DistilBertForSequenceClassification.from_pretrained(str(model_path))
    model.to(device)
    model.eval()
    
    print("✅ Model loaded successfully!")
    return model, tokenizer


def predict_single(review_text: str):
    """
    Predict if a review is fake or real.
    
    Args:
        review_text: Review text to analyze
        
    Returns:
        tuple: (prediction, confidence)
            prediction: "fake" or "real"
            confidence: float between 0 and 1
    """
    global model, tokenizer, device
    
    # Tokenize
    inputs = tokenizer(
        review_text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
    
    # Get result
    probs = probabilities[0].cpu().numpy()
    fake_conf = float(probs[0])  # Index 0 = fake (CG)
    real_conf = float(probs[1])  # Index 1 = real (OR)
    
    if real_conf > fake_conf:
        prediction = "real"
        confidence = real_conf
    else:
        prediction = "fake"
        confidence = fake_conf
    
    return prediction, confidence