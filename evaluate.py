"""
evaluate.py — Emotion Detection from Text
Loads the saved model and runs full evaluation on the test split.
Outputs:
  • Classification report (console)
  • Confusion matrix image → ./outputs/confusion_matrix.png
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config ─────────────────────────────────────────────────────────────────────
SAVE_DIR   = "./saved_model"
OUTPUT_DIR = "./outputs"
MAX_LEN    = 128
BATCH_SIZE = 64
LABELS     = ["sadness", "joy", "love", "anger", "fear", "surprise"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ── Load model & tokeniser ─────────────────────────────────────────────────────
def load_model():
    print(f"Loading model from {SAVE_DIR}…")
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model


# ── Predict on dataset split ───────────────────────────────────────────────────
def get_predictions(tokenizer, model, dataset):
    def tokenize(batch):
        return tokenizer(
            batch["text"], padding="max_length",
            truncation=True, max_length=MAX_LEN
        )

    tokenized = dataset.map(tokenize, batched=True)
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    loader = DataLoader(tokenized, batch_size=BATCH_SIZE)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].cpu().numpy()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds   = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)

    return np.array(all_labels), np.array(all_preds)


# ── Plot confusion matrix ──────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100  # row-normalised %

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Confusion Matrix — Emotion Detection", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS,
                linewidths=0.5, ax=axes[0])
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=30)

    # Normalised %
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="YlOrRd",
                xticklabels=LABELS, yticklabels=LABELS,
                linewidths=0.5, vmin=0, vmax=100, ax=axes[1])
    axes[1].set_title("Row-Normalised (%)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    tokenizer, model = load_model()

    print("Loading test split…")
    dataset = load_dataset("dair-ai/emotion", trust_remote_code=True)["test"]

    y_true, y_pred = get_predictions(tokenizer, model, dataset)

    print("\n── Classification Report ─────────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))

    plot_confusion_matrix(y_true, y_pred)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
