import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------
# 1. Setup & Load Model
# -------------------------
MODEL_PATH = "./finadvice_model"
TEST_CSV = "realistic_dataset.csv"  # Ensure this file is in the directory

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model.eval() # Set to evaluation mode

# -------------------------
# 2. Data Preparation
# -------------------------
df = pd.read_csv(TEST_CSV)
texts = df['text'].tolist()
labels = df['label'].tolist()

def tokenize(batch_texts):
    return tokenizer(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

encodings = tokenize(texts)

class TestDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

test_dataset = TestDataset(encodings, labels)

# -------------------------
# 3. Diagnostic: Check Class Mapping
# -------------------------
print("--- CLASS MAPPING DIAGNOSTIC ---")
test_sentence = "You should invest in a diverse portfolio of index funds."
diag_inputs = tokenizer(test_sentence, return_tensors="pt", truncation=True)
with torch.no_grad():
    diag_logits = model(**diag_inputs).logits
    diag_probs = F.softmax(diag_logits, dim=1)

p0, p1 = diag_probs[0][0].item(), diag_probs[0][1].item()
print(f"Test Sentence: '{test_sentence}' (Should be Advice/1)")
print(f"Model Probabilities -> Class 0: {p0:.4f}, Class 1: {p1:.4f}")

# AUTO-DETECT TARGET INDEX
# If Class 1 is higher for the advice sentence, index 1 is our target.
TARGET_INDEX = 1 if p1 > p0 else 0
print(f"Auto-detected Advice Index: {TARGET_INDEX}\n")

# -------------------------
# 4. Run Predictions
# -------------------------
training_args = TrainingArguments(output_dir="./eval_temp", per_device_eval_batch_size=16, do_train=False)
trainer = Trainer(model=model, args=training_args)

raw_predictions = trainer.predict(test_dataset)
# Convert logits to probabilities
all_probs = F.softmax(torch.tensor(raw_predictions.predictions), dim=1).numpy()

# -------------------------
# 5. Evaluate Multiple Thresholds
# -------------------------
print("--- THRESHOLD PERFORMANCE ANALYSIS ---")
thresholds = [0.35, 0.4, 0.5, 0.6]
best_f1 = 0
best_threshold = 0.5

for t in thresholds:
    # Use the TARGET_INDEX identified in the diagnostic
    preds = (all_probs[:, TARGET_INDEX] >= t).astype(int)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    
    print(f"Threshold {t}: Acc={acc:.4f} | Prec={precision:.4f} | Rec={recall:.4f} | F1={f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

# -------------------------
# 6. Final Confusion Matrix (Best Threshold)
# -------------------------
final_preds = (all_probs[:, TARGET_INDEX] >= best_threshold).astype(int)
cm = confusion_matrix(labels, final_preds)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['Fact', 'Advice'], yticklabels=['Fact', 'Advice'])
plt.xlabel(f"Predicted (Threshold {best_threshold})")
plt.ylabel("Actual")
plt.title(f"Final Confusion Matrix\nBest Threshold: {best_threshold}")
plt.show()

print(f"\nRecommended Threshold: {best_threshold}")