import sys
import random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Config ─────────────────────────────────────────────────────────────────────
SAVE_DIR = "./saved_model"
MAX_LEN  = 128

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMOJIS = {
    "sadness":  "😢",
    "joy":      "😄",
    "love":     "❤️",
    "anger":    "😠",
    "fear":     "😨",
    "surprise": "😲",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model loader (cached after first call) ─────────────────────────────────────
_tokenizer = None
_model     = None

def _load():
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"Loading model from '{SAVE_DIR}'…")
        _tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
        _model     = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
        _model.to(device)
        _model.eval()
        print("Model ready.\n")
    return _tokenizer, _model


# ── Core prediction function ───────────────────────────────────────────────────
def predict(text: str) -> dict:
    """
    Returns:
        {
          "text":        str,
          "emotion":     str,
          "emoji":       str,
          "confidence":  float,          # 0-1 for predicted class
          "scores":      {label: float}  # softmax scores for all 6 classes
        }
    """
    tokenizer, model = _load()

    encoding = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
    )
    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    probs      = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    pred_idx   = int(np.argmax(probs))
    pred_label = LABELS[pred_idx]

    return {
        "text":       text,
        "emotion":    pred_label,
        "emoji":      EMOJIS[pred_label],
        "confidence": float(probs[pred_idx]),
        "scores":     {label: float(probs[i]) for i, label in enumerate(LABELS)},
    }


# ── Pretty printer ─────────────────────────────────────────────────────────────
def print_result(result: dict):
    bar_width = 30
    print(f"\nText      : {result['text']}")
    print(f"Emotion   : {result['emoji']}  {result['emotion'].upper()}  "
          f"({result['confidence']*100:.1f}% confidence)")
    print("─" * 50)
    print("Scores:")
    for label, score in sorted(result["scores"].items(), key=lambda x: -x[1]):
        filled = int(score * bar_width)
        bar    = "█" * filled + "░" * (bar_width - filled)
        print(f"  {label:<10} {bar} {score*100:5.1f}%  {EMOJIS[label]}")
    print()


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) > 1:
        # Single prediction from command-line argument
        text   = " ".join(sys.argv[1:])
        result = predict(text)
        print_result(result)
    else:
        # Interactive mode
        _load()
        print("=" * 55)
        print("  Emotion Detection — Interactive Mode")
        print("  Type 'quit' or 'exit' to stop.")
        print("=" * 55)
        while True:
            text = input("\nEnter text: ").strip()
            if text.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break
            if not text:
                continue
            print_result(predict(text))


if __name__ == "__main__":
    main()
