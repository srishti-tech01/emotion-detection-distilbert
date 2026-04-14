"""
app.py — Streamlit UI for Emotion Detection from Text
Run with: streamlit run app.py
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detector",
    page_icon="🎭",
    layout="centered",
)

# ── Constants ──────────────────────────────────────────────────────────────────
SAVE_DIR = "./saved_model"
MAX_LEN  = 128
LABELS   = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMOJIS   = {
    "sadness":  "😢",
    "joy":      "😄",
    "love":     "❤️",
    "anger":    "😠",
    "fear":     "😨",
    "surprise": "😲",
}
COLORS = {
    "sadness":  "#5b8dee",
    "joy":      "#f9ca24",
    "love":     "#e84393",
    "anger":    "#e55039",
    "fear":     "#8e44ad",
    "surprise": "#27ae60",
}

EXAMPLES = [
    "I can't believe how happy I am today, everything is going so well!",
    "I'm feeling really down and hopeless lately.",
    "I absolutely love spending time with my family.",
    "This makes me so furious, I can't stand it!",
    "I'm terrified of what might happen next.",
    "Oh wow, I never expected that at all!",
]


# ── Model loading (cached) ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
    model.to(device)
    model.eval()
    return tokenizer, model, device


# ── Inference ──────────────────────────────────────────────────────────────────
def predict(text: str, tokenizer, model, device):
    enc = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
    )
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    probs      = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    pred_idx   = int(np.argmax(probs))
    pred_label = LABELS[pred_idx]
    scores     = {label: float(probs[i]) for i, label in enumerate(LABELS)}
    return pred_label, float(probs[pred_idx]), scores


# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Main result card */
  .result-card {
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    margin: 20px 0;
    box-shadow: 0 4px 20px rgba(0,0,0,0.12);
  }
  .emotion-emoji { font-size: 72px; margin-bottom: 8px; }
  .emotion-label {
    font-size: 36px; font-weight: 800; letter-spacing: 2px;
    text-transform: uppercase;
  }
  .confidence-text { font-size: 18px; opacity: 0.8; margin-top: 6px; }

  /* Example chips */
  .example-chip {
    display: inline-block;
    background: #f0f2f6;
    border-radius: 20px;
    padding: 6px 14px;
    margin: 4px;
    font-size: 13px;
    cursor: pointer;
  }
  /* Sidebar */
  section[data-testid="stSidebar"] { background: #1a1a2e; }
  section[data-testid="stSidebar"] * { color: #eee !important; }
</style>
""", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("## 🎭 Emotion Detection from Text")
st.markdown(
    "Powered by **DistilBERT** fine-tuned on the `dair-ai/emotion` dataset. "
    "Detects **6 emotions**: sadness, joy, love, anger, fear, surprise."
)
st.divider()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.markdown(
        "This app uses a **DistilBERT** model fine-tuned for multi-class emotion "
        "classification. It was trained on ~20k English Twitter messages."
    )
    st.markdown("---")
    st.markdown("**Labels & Emojis**")
    for label in LABELS:
        st.markdown(f"{EMOJIS[label]}  `{label}`")
    st.markdown("---")
    st.markdown("**Model**: `distilbert-base-uncased`  \n**Classes**: 6  \n**Max tokens**: 128")


# ── Load model (with spinner) ──────────────────────────────────────────────────
with st.spinner("Loading model… (first run may take a moment)"):
    try:
        tokenizer, model, device = load_model()
        model_loaded = True
    except Exception as e:
        model_loaded = False
        st.error(
            f"⚠️ Could not load model from `{SAVE_DIR}`.  \n"
            f"Please run `python train.py` first.  \n\n**Error:** {e}"
        )


# ── Text input ─────────────────────────────────────────────────────────────────
if model_loaded:
    # Example sentences
    st.markdown("**Try an example:**")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(f"{EMOJIS[LABELS[i]]} Example {i+1}", use_container_width=True):
            st.session_state["input_text"] = ex

    user_text = st.text_area(
        "Or type your own text:",
        value=st.session_state.get("input_text", ""),
        height=120,
        placeholder="e.g. I feel so grateful and happy right now!",
        key="input_text",
    )

    col_btn, col_clear = st.columns([3, 1])
    run_btn   = col_btn.button("🔍 Detect Emotion", type="primary", use_container_width=True)
    clear_btn = col_clear.button("✖ Clear", use_container_width=True)

    if clear_btn:
        st.session_state["input_text"] = ""
        st.rerun()

    if run_btn and user_text.strip():
        with st.spinner("Analysing…"):
            emotion, confidence, scores = predict(
                user_text.strip(), tokenizer, model, device
            )

        # ── Result card ────────────────────────────────────────────────────────
        card_color = COLORS[emotion]
        st.markdown(
            f"""
            <div class="result-card" style="background: linear-gradient(135deg, {card_color}22, {card_color}44);
                 border: 2px solid {card_color};">
              <div class="emotion-emoji">{EMOJIS[emotion]}</div>
              <div class="emotion-label" style="color:{card_color};">{emotion}</div>
              <div class="confidence-text">Confidence: <b>{confidence*100:.1f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Bar chart ──────────────────────────────────────────────────────────
        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
        labels_sorted = [s[0] for s in sorted_scores]
        values_sorted = [s[1] * 100 for s in sorted_scores]
        bar_colors    = [COLORS[l] for l in labels_sorted]
        emoji_labels  = [f"{EMOJIS[l]}  {l}" for l in labels_sorted]

        fig = go.Figure(
            go.Bar(
                x=values_sorted,
                y=emoji_labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.1f}%" for v in values_sorted],
                textposition="outside",
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            title="Confidence Scores — All Emotions",
            xaxis=dict(title="Confidence (%)", range=[0, 110]),
            yaxis=dict(autorange="reversed"),
            height=320,
            margin=dict(l=10, r=60, t=50, b=30),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif run_btn and not user_text.strip():
        st.warning("Please enter some text first.")
