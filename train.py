"""Fine-tune DistilBERT for sentiment (IMDB) or fake-news detection (ISOT CSVs).

Usage:
    python train.py --task sentiment
    python train.py --task fakenews        # needs data/True.csv and data/Fake.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
LABELS = {
    "sentiment": {0: "NEGATIVE", 1: "POSITIVE"},
    "fakenews": {0: "FAKE", 1: "REAL"},
}


def load_sentiment(train_size, test_size, seed):
    ds = load_dataset("imdb")
    train = ds["train"].shuffle(seed=seed).select(range(train_size))
    test = ds["test"].shuffle(seed=seed).select(range(test_size))
    return train, test


def load_fakenews(train_size, test_size, seed):
    real = pd.read_csv("data/True.csv").assign(label=1)
    fake = pd.read_csv("data/Fake.csv").assign(label=0)
    df = pd.concat([real, fake], ignore_index=True)
    df["text"] = df["title"].fillna("") + ". " + df["text"].fillna("")
    # Real articles start with "CITY (Reuters) - ", which lets a model cheat. Remove it.
    df["text"] = df["text"].apply(lambda t: re.sub(r"^.{0,60}\(Reuters\)\s*-\s*", "", t))
    df = df.drop_duplicates("text").sample(frac=1, random_state=seed)
    df = df[["text", "label"]]
    test = df.iloc[:test_size]
    train = df.iloc[test_size : test_size + train_size]
    return Dataset.from_pandas(train, preserve_index=False), Dataset.from_pandas(test, preserve_index=False)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sentiment", "fakenews"], default="sentiment")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--train_size", type=int, default=8000)
    ap.add_argument("--test_size", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    loader = load_sentiment if args.task == "sentiment" else load_fakenews
    train_ds, test_ds = loader(args.train_size, args.test_size, args.seed)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    encode = lambda batch: tok(batch["text"], truncation=True, max_length=args.max_len)
    train_ds = train_ds.map(encode, batched=True)
    test_ds = test_ds.map(encode, batched=True)

    id2label = LABELS[args.task]
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
    )

    out_dir = Path("models") / args.task
    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    metrics = trainer.evaluate()
    metrics.update(task=args.task, train_size=len(train_ds), test_size=len(test_ds), max_len=args.max_len)
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
