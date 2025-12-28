import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch.nn.functional as F

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_path = "./finadvice_model"
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Set to eval mode to freeze weights and dropout
model.eval()

def is_financial_advice(text, threshold=0.35):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Convert raw logits to probabilities
    probs = F.softmax(outputs.logits, dim=1)
    
    # Check your diagnostic: is Advice at index 1 or 0?
    # Based on your previous test, adjust this index if needed
    advice_prob = probs[0][1].item() 
    
    return advice_prob >= threshold, advice_prob

# Test with a known "Advice" sentence to verify the index
text = "I do not know. But many people think cars to get cheaper in the future."
is_advice, score = is_financial_advice(text)

print(f"Text: {text}")
print(f"Is Advice: {is_advice} (Confidence Score: {score:.4f})")