"""
FAST train.py — Emotion Detection (Small Dataset for quick training)
"""

import os
import random
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score
import torch

# ── Seed ─────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config ───────────────────────
MODEL_NAME = "distilbert-base-uncased"
SAVE_DIR = "./saved_model"
OUTPUT_DIR = "./outputs"

MAX_LEN = 128
BATCH_SIZE = 8       # 🔥 small for speed
EPOCHS = 3           # 🔥 fast training
LR = 2e-5

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

os.makedirs(SAVE_DIR, exist_ok=True)

# ── Load Dataset ─────────────────
def load_data():
    dataset = load_dataset("dair-ai/emotion")

    # 🔥 SMALL DATASET (FAST)
    dataset["train"] = dataset["train"].select(range(1000))
    dataset["validation"] = dataset["validation"].select(range(200))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )

    dataset = dataset.map(tokenize, batched=True)
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    return dataset, tokenizer

# ── Metrics ──────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }

# ── Main ─────────────────────────
def main():
    dataset, tokenizer = load_data()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,

        eval_strategy="epoch",   # ✅ fixed
        save_strategy="no",      # 🔥 faster

        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
    )

    print("🚀 Training start...")
    trainer.train()

    trainer.save_model(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

    print("✅ Model saved!")

    results = trainer.evaluate(dataset["validation"])
    print("📊 Results:", results)


if __name__ == "__main__":
    main()