# Verdict: DistilBERT text classifier

Fine-tune DistilBERT with Hugging Face and explore it in a Streamlit app.
Two tasks share one codebase:

| Task | Data | Labels |
|------|------|--------|
| Sentiment | IMDB (downloads automatically) | NEGATIVE / POSITIVE |
| Fake news | ISOT dataset from Kaggle (`True.csv`, `Fake.csv` in `data/`) | FAKE / REAL |

## Setup
```bash
pip install -r requirements.txt
```

## Train
```bash
python train.py --task sentiment
python train.py --task fakenews
```
A GPU helps a lot: use a free Colab T4 if your laptop has none. On CPU, lower the cost with
`--train_size 2000 --max_len 128 --epochs 1`.

The model, tokenizer and `metrics.json` are saved to `models/<task>/`.

## Run the app
```bash
streamlit run app.py
```
Before you train, the sentiment tab falls back to a public SST-2 DistilBERT model so the UI works right away.

## Features
- Verdict card with confidence and class probabilities
- Word highlighting by occlusion (remove a word, measure the confidence drop)
- CSV batch classification with download
- Model report page showing accuracy, precision, recall and F1

## Ideas to extend
- Add a confusion matrix to the report tab
- Compare against a TF-IDF + logistic regression baseline
- Deploy free on Streamlit Community Cloud (push `models/` to the Hugging Face Hub and load it by name)

## Fake-news caveat
The ISOT dataset is easy, and models often score about 99%. That can mean the model learned source style rather than truth, so treat it as a demo, not a fact-checker.
# Sentiment_Analysis
