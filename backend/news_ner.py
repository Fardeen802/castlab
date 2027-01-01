"""Skills 19–21 on News Summary headlines."""
import csv
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/news"
TEACHER = os.getenv("NER_TEACHER", "dslim/bert-base-NER")
BASE = os.getenv("NER_BASE", "bert-base-cased")
torch.set_num_threads(4)


def publish(value):
    print(json.dumps(value), flush=True)


def skill19():
    with (DATA / "news_summary.csv").open(encoding="latin1", newline="") as source:
        headlines = list(dict.fromkeys(r["headlines"].strip() for r in csv.DictReader(source)
                                       if r["headlines"].strip()))[:120]
    tokenizer = AutoTokenizer.from_pretrained(TEACHER)
    teacher = AutoModelForTokenClassification.from_pretrained(TEACHER).eval()
    rows = []
    for start in range(0, len(headlines), 8):
        texts = headlines[start:start+8]
        words = [[w for w, _ in tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(t)]
                 for t in texts]
        batch = tokenizer(words, is_split_into_words=True, padding=True, return_tensors="pt")
        with torch.no_grad():
            scores = teacher(**batch).logits
            for idx, name in teacher.config.id2label.items():
                if name.startswith("UNUSED"):
                    scores[:, :, idx] = -torch.inf
            predictions = scores.argmax(-1)
        for i, text in enumerate(texts):
            ids = batch.word_ids(i)
            tags = []
            for j in range(len(words[i])):
                tag = teacher.config.id2label[int(predictions[i, ids.index(j)])]
                if tag.startswith("I-") and (not tags or tags[-1][2:] != tag[2:]):
                    tag = "B-" + tag[2:]
                tags.append(tag)
            rows.append(dict(text=text, words=words[i], tags=tags))
    return rows


def skill20(rows):
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    names = sorted({tag for row in rows for tag in row["tags"]})
    for row in rows:
        batch = tokenizer(row["words"], is_split_into_words=True, max_length=40,
                          padding="max_length", truncation=True)
        ids = batch.word_ids()
        labels = [-100 if w is None or (i and w == ids[i-1]) else names.index(row["tags"][w])
                  for i, w in enumerate(ids)]
        row.update(tokens=batch.tokens(), ids=batch.input_ids, mask=batch.attention_mask, labels=labels)
    return names, rows


def skill21(names, rows):
    torch.manual_seed(42)
    dataset = TensorDataset(*(torch.tensor([r[key] for r in rows]) for key in ("ids","mask","labels")))
    train, valid = random_split(dataset, [0.8, 0.2])
    model = AutoModelForTokenClassification.from_pretrained(
        BASE, id2label=dict(enumerate(names)), label2id={n:i for i,n in enumerate(names)},
        num_labels=len(names))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    history = []
    for epoch in range(1, 6):
        model.train()
        total = count = 0
        for x, mask, y in DataLoader(train, batch_size=8, shuffle=True):
            optimizer.zero_grad()
            loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            n = int((y != -100).sum())
            total += loss.item()*n
            count += n
        model.eval()
        predictions = {}
        correct = size = validation = tp = predicted = positive = 0
        with torch.no_grad():
            for index in valid.indices:
                x, mask, y = dataset[index]
                out = model(input_ids=x[None], attention_mask=mask[None], labels=y[None])
                keep = y != -100
                p = out.logits[0].argmax(-1)[keep]
                actual = y[keep]
                predictions[index] = [names[i] for i in p.tolist()]
                validation += out.loss.item()*len(p)
                size += len(p)
                correct += int((p == actual).sum())
                entity = p != names.index("O")
                tp += int((entity & (p == actual)).sum())
                predicted += int(entity.sum())
                positive += int((actual != names.index("O")).sum())
        history.append(dict(epoch=epoch, loss=total/count, validation=validation/size,
                            agreement=correct/size, f1=2*tp/max(1,predicted+positive)))
        publish(dict(history=history, predictions=predictions))


def run_pipeline():
    rows = skill19()
    publish(dict(rows=rows, stage=19))
    names, rows = skill20(rows)
    publish(dict(names=names, rows=rows, stage=20))
    skill21(names, rows)
    publish(dict(stage=21))


if __name__ == "__main__":
    run_pipeline()
