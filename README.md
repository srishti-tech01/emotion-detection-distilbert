# 🎭 Emotion Detection from Text

Fine-tuning **DistilBERT** on the [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) dataset to classify text into **6 emotions**:

| Label    | Emoji |
|----------|-------|
| sadness  | 😢    |
| joy      | 😄    |
| love     | ❤️    |
| anger    | 😠    |
| fear     | 😨    |
| surprise | 😲    |

---

## 📁 Project Structure

```
emotion_detection/
├── train.py          # Fine-tune DistilBERT & save model
├── evaluate.py       # Confusion matrix + classification report
├── predict.py        # CLI inference (single text or interactive)
├── app.py            # Streamlit web app
├── requirements.txt  # All dependencies
├── saved_model/      # Created after training
└── outputs/          # Training curves, confusion matrix
```

---

## ⚙️ Setup

### 1 — Clone / copy the project
```bash
git clone <your-repo-url>
cd emotion_detection
```

### 2 — Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> **GPU users:** Install the CUDA-enabled PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/) before running the above command.

---

## 🚀 Usage

### Train the model
```bash
python train.py
```
- Downloads the dataset automatically from Hugging Face Hub.
- Fine-tunes `distilbert-base-uncased` for 5 epochs (early stopping enabled).
- Saves the best model and tokenizer to `./saved_model/`.
- Saves `training_curves.png` to `./outputs/`.

**Expected training time:**
| Hardware | Time (approx.) |
|----------|----------------|
| GPU (T4) | ~8 min         |
| CPU only | ~90–120 min    |

---

### Evaluate the model
```bash
python evaluate.py
```
Outputs:
- **Classification report** (precision, recall, F1 per class) to console.
- **Confusion matrix** image → `./outputs/confusion_matrix.png`.

---

### Run inference

**Interactive mode:**
```bash
python predict.py
```

**Single prediction:**
```bash
python predict.py "I feel so happy and grateful today!"
```

**Expected output:**
```
Text      : I feel so happy and grateful today!
Emotion   : 😄  JOY  (97.3% confidence)
──────────────────────────────────────────────────
Scores:
  joy        ████████████████████████████░░  97.3%  😄
  love       █░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   1.9%  ❤️
  surprise   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   0.4%  😲
  ...
```

---

### Launch the Streamlit app
```bash
streamlit run app.py
```
Opens a browser at `http://localhost:8501`.

Features:
- 6 one-click example sentences.
- Live emotion prediction with confidence badge.
- Interactive horizontal bar chart (Plotly) for all 6 emotion scores.

---

## 📊 Expected Model Performance

| Metric   | Value (approx.) |
|----------|-----------------|
| Accuracy | ~93%            |
| F1 Score | ~93%            |

> Results may vary slightly due to hardware differences; `random_seed=42` is set everywhere for maximum reproducibility.

---

## 🧠 Model Details

| Setting          | Value                       |
|------------------|-----------------------------|
| Base model       | `distilbert-base-uncased`   |
| Dataset          | `dair-ai/emotion` (~20k)    |
| Max token length | 128                         |
| Batch size       | 32                          |
| Learning rate    | 2e-5                        |
| Epochs           | 5 (early stopping, patience=2) |
| Optimizer        | AdamW + linear warmup       |
| Mixed precision  | fp16 (GPU only)             |

---

## 🔧 Customisation Tips

- **Use your own dataset:** Replace the `load_dataset(...)` call in `train.py` with your own CSV loader and adjust `LABELS`.
- **Larger model:** Change `MODEL_NAME = "bert-base-uncased"` for potentially higher accuracy (~+1–2%).
- **Fewer training samples:** Add `dataset["train"] = dataset["train"].select(range(5000))` for quick experiments.
- **REST API:** Wrap `predict.py`'s `predict()` function with FastAPI for a production endpoint.

---

## 📝 License

MIT — free to use and modify.
