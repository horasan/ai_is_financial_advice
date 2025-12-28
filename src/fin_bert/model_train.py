from datasets import load_dataset
from transformers import AutoTokenizer, AutoConfig
from transformers import EarlyStoppingCallback

# Load FinBERT and Prepare Dataset
dataset = load_dataset("csv", data_files="synthetic_financial_advice_dataset.csv")

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")

def tokenize(batch):
    # do not pad here; let the data collator pad to the longest sequence in each batch
    #return tokenizer(batch["text"], truncation=True, max_length=128)
    return tokenizer(
        batch["text"], 
        padding="max_length",   # Adds zeros to short sentences
        truncation=True,        # Cuts off long sentences
        max_length=128          # Standard length for short text
    )

tokenized_dataset = dataset.map(tokenize, batched=True)
tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
tokenized_dataset.set_format("torch", columns=["input_ids","attention_mask","labels"])

# Split into train/test:
tokenized = tokenized_dataset["train"].train_test_split(test_size=0.2)
train_dataset = tokenized["train"]
test_dataset = tokenized["test"]

# Fine-Tune FinBERT
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


config = AutoConfig.from_pretrained("ProsusAI/finbert", num_labels=2)
model = AutoModelForSequenceClassification.from_pretrained(
    "ProsusAI/finbert",
    config=config,
    ignore_mismatched_sizes=True
)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

training_args = TrainingArguments(
    output_dir="./finadvice_results",
    num_train_epochs=5,              # Number of passes over the data
    eval_strategy="epoch",    # Run evaluation every epoch
    logging_strategy="epoch",        # Log metrics every epoch
    save_strategy="epoch",           # Save checkpoint every epoch
    load_best_model_at_end=True,     # Keep the best version of the model
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.1,   # Helps prevent overfitting
    learning_rate=2e-5
)

# Pass both datasets to the trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,     # Add your training data here
    eval_dataset=test_dataset,      # Validation data
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # Stops if no improvement for 2 evals
)

trainer.train()

# Save model:
trainer.save_model("./finadvice_model")
tokenizer.save_pretrained("./finadvice_model")
print("Model training complete and saved to ./finadvice_model")


import matplotlib.pyplot as plt

history = trainer.state.log_history

# Extract losses
train_loss = [log['loss'] for log in history if 'loss' in log]
eval_loss = [log['eval_loss'] for log in history if 'eval_loss' in log]
epochs = range(1, len(train_loss) + 1)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, 'bo-', label='Training Loss')
plt.plot(epochs, eval_loss, 'ro-', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

plt.savefig('loss_curve.png') # Save as image file
print("Plot saved as loss_curve.png")
