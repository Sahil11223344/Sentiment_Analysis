"""Verdict: a Streamlit app for a fine-tuned DistilBERT text classifier."""
import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="Verdict · DistilBERT", page_icon="📰", layout="wide")

# ---------------------------------------------------------------- config
TASKS = {
    "Sentiment": {
        "key": "sentiment",
        "fallback": "distilbert-base-uncased-finetuned-sst-2-english",
        "question": "Is this text positive or negative?",
        "examples": {
            "Glowing review": "I went in with low expectations and came out grinning. The acting is sharp, the pacing never drags, and the ending actually earns its emotion.",
            "Angry customer": "Third time the package arrived late and damaged. Support kept me on hold for 40 minutes and then hung up. I want a refund and I am done with this company.",
            "Mixed feelings": "The camera is fantastic and the screen is gorgeous, but the battery barely lasts a day and the price is hard to justify.",
        },
    },
    "Fake news": {
        "key": "fakenews",
        "fallback": None,
        "question": "Does this article read like real reporting or fabricated news?",
        "examples": {
            "Sensational claim": "BREAKING: Scientists confirm drinking hot water with lemon cures all forms of cancer, but doctors are hiding the truth to protect big pharma profits. Share before this gets deleted!",
            "Wire-style report": "The central bank held interest rates steady on Wednesday, saying inflation had eased but remained above its target. Officials said future decisions would depend on incoming data.",
        },
    },
}
COLORS = {"POSITIVE": "#0F9D8A", "REAL": "#0F9D8A", "NEGATIVE": "#D6336C", "FAKE": "#D6336C"}

# ---------------------------------------------------------------- style
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,700;1,6..72,500&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1100px; }
.masthead { border-bottom: 2px solid #14213D; padding-bottom: .6rem; margin-bottom: 1.4rem; }
.masthead h1 { font-family: 'Newsreader', serif; font-weight: 700; font-size: 3.4rem; letter-spacing: -0.02em; margin: 0; line-height: 1; }
.masthead p { margin: .5rem 0 0; font-size: 1.05rem; color: #44506b; }
.verdict { background: #fff; border: 2px solid #14213D; border-radius: 4px; padding: 1.4rem 1.6rem; box-shadow: 6px 6px 0 var(--c); }
.verdict .tag { font-size: .85rem; color: #44506b; }
.verdict .word { font-family: 'Newsreader', serif; font-size: 3.6rem; font-weight: 700; line-height: 1.05; color: var(--c); }
.verdict .conf { font-size: 1.05rem; color: #14213D; margin-top: .2rem; }
.bar { height: 14px; background: #E6EAF2; border-radius: 2px; overflow: hidden; margin: .25rem 0 .8rem; }
.bar > div { height: 100%; }
.barlabel { display: flex; justify-content: space-between; font-size: .9rem; }
.marked { font-family: 'Newsreader', serif; font-size: 1.25rem; line-height: 2; background: #fff; border: 1px solid #cfd6e4; border-radius: 4px; padding: 1rem 1.2rem; }
.marked span { padding: 0 2px; }
.stButton > button { border-radius: 2px; font-weight: 700; border: 2px solid #14213D; }
</style>
<div class="masthead">
  <h1>Verdict</h1>
  <p>A fine-tuned DistilBERT model that reads your text and tells you what it thinks, and which words convinced it.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    task_name = st.radio("Task", list(TASKS), help="Each task uses its own fine-tuned model.")
    max_len = st.slider("Max tokens", 64, 512, 256, step=32)
    explain = st.toggle("Highlight influential words", value=True)
    st.caption("Highlights come from removing one word at a time and measuring how much the confidence drops.")

task = TASKS[task_name]
model_dir = Path("models") / task["key"]


@st.cache_resource(show_spinner="Loading model…")
def load_model(source: str):
    tok = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source).eval()
    return tok, model


if model_dir.exists():
    source, trained = str(model_dir), True
elif task["fallback"]:
    source, trained = task["fallback"], False
else:
    st.error(f"No model found in `{model_dir}`. Train one first: `python train.py --task {task['key']}`")
    st.stop()

if not trained:
    st.info(f"Using the public `{source}` model. Run `python train.py --task {task['key']}` to use your own fine-tuned model.")

tok, model = load_model(source)
id2label = {int(k): v for k, v in model.config.id2label.items()}


@torch.no_grad()
def predict(texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        out.append(torch.softmax(model(**enc).logits, dim=-1))
    return torch.cat(out).numpy()


def word_scores(text, cls, base_p):
    words = text.split()[:80]
    variants = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    probs = predict(variants)[:, cls]
    return words, base_p - probs


def render_marked(words, scores, color):
    top = max(scores.max(), 1e-6)
    parts = []
    for w, s in zip(words, scores):
        a = max(0.0, s) / top
        bg = f"linear-gradient(transparent 45%, {color}{int(20 + a * 90):02x} 45%)" if a > 0.08 else "none"
        parts.append(f'<span style="background:{bg}">{html.escape(w)}</span>')
    return " ".join(parts)


# ---------------------------------------------------------------- tabs
tab_analyze, tab_batch, tab_report = st.tabs(["Analyze text", "Analyze a CSV", "Model report"])

with tab_analyze:
    st.subheader(task["question"])
    example = st.selectbox("Start from an example", ["Write my own"] + list(task["examples"]))
    default = task["examples"].get(example, "")
    text = st.text_area("Text", value=default, height=170, key=f"text_{task['key']}_{example}",
                        placeholder="Paste a review, headline or article…")

    if st.button("Analyze text", type="primary"):
        if len(text.split()) < 3:
            st.warning("Enter at least a few words so the model has something to read.")
        else:
            probs = predict([text])[0]
            cls = int(probs.argmax())
            label = id2label[cls]
            color = COLORS.get(label.upper(), "#2B50F0")

            left, right = st.columns([1, 1], gap="large")
            with left:
                st.markdown(
                    f'<div class="verdict" style="--c:{color}"><div class="tag">The model reads this as</div>'
                    f'<div class="word">{label.title()}</div>'
                    f'<div class="conf">{probs[cls]*100:.1f}% confident</div></div>',
                    unsafe_allow_html=True,
                )
            with right:
                for i in sorted(id2label):
                    lab = id2label[i]
                    c = COLORS.get(lab.upper(), "#2B50F0")
                    st.markdown(
                        f'<div class="barlabel"><b>{lab.title()}</b><span>{probs[i]*100:.1f}%</span></div>'
                        f'<div class="bar"><div style="width:{probs[i]*100:.1f}%;background:{c}"></div></div>',
                        unsafe_allow_html=True,
                    )

            if explain:
                with st.spinner("Finding the words that mattered…"):
                    words, scores = word_scores(text, cls, probs[cls])
                st.markdown("##### Words that pushed the verdict")
                st.markdown(f'<div class="marked">{render_marked(words, scores, color)}</div>', unsafe_allow_html=True)
                if len(text.split()) > 80:
                    st.caption("Highlights cover the first 80 words.")
    else:
        st.caption("Pick an example or paste your own text, then select Analyze text.")

with tab_batch:
    st.subheader("Classify many rows at once")
    up = st.file_uploader("Upload a CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        col = st.selectbox("Column that holds the text", df.columns)
        if st.button("Classify all rows"):
            rows = df[col].fillna("").astype(str).tolist()[:2000]
            with st.spinner(f"Classifying {len(rows)} rows…"):
                p = predict(rows)
            res = df.head(len(rows)).copy()
            res["prediction"] = [id2label[int(i)] for i in p.argmax(1)]
            res["confidence"] = p.max(1).round(3)
            st.bar_chart(res["prediction"].value_counts())
            st.dataframe(res, use_container_width=True)
            st.download_button("Download results", res.to_csv(index=False), "predictions.csv", "text/csv")
        st.caption("The first 2,000 rows are processed.")
    else:
        st.caption("Your file needs one column of text. A header row is expected.")

with tab_report:
    st.subheader("How well does it perform?")
    mfile = model_dir / "metrics.json"
    if mfile.exists():
        m = json.loads(mfile.read_text())
        c = st.columns(4)
        for col, k in zip(c, ["accuracy", "precision", "recall", "f1"]):
            col.metric(k.upper() if k == "f1" else k.title(), f"{m[k]*100:.1f}%")
        st.caption(f"Evaluated on {m['test_size']:,} held-out examples after training on {m['train_size']:,}.")
    else:
        st.write("No metrics yet. They appear here after you run `train.py`.")
    with st.expander("How it works"):
        st.markdown(
            "- **Model:** DistilBERT, a distilled version of BERT with about 40% fewer parameters.\n"
            "- **Fine-tuning:** a classification head is trained on labelled examples with the Hugging Face `Trainer`.\n"
            "- **Highlights:** each word is removed in turn, and the drop in confidence shows how much it mattered."
        )
