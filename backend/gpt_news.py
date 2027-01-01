"""Frozen GPT-2 sentence features with a supervised extractive summarizer."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)
folder = Path(__file__).resolve().parents[1] / 'data/news/gpt2'
base = folder / 'base' if (folder / 'base').exists() else 'openai-community/gpt2'


def words(text):
    return Counter(re.findall(r"\w+", text.lower()))


def rouge(a, b):
    x, y = words(a), words(b)
    return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“])', text)
            if len(s.split()) >= 5][:8]


def articles():
    seen = set()
    with (folder.parent / 'news_summary.csv').open(encoding='latin1', newline='') as f:
        for row in csv.DictReader(f):
            article = ' '.join(row['ctext'].split())
            key = article[:150].lower()
            if key in seen or len(sentences(article)) < 3 or not row['text'].strip():
                continue
            seen.add(key)
            yield dict(article=article, reference=row['text'], headline=row['headlines'])
            if len(seen) == 120:
                return


@torch.inference_mode()
def features(lines, progress=False):
    vectors = []
    for i in range(0, len(lines), 16):
        inputs = tokenizer(lines[i:i+16], return_tensors='pt', padding=True,
                           truncation=True, max_length=48)
        mask = inputs.attention_mask.unsqueeze(-1)
        hidden = model.transformer(**inputs, use_cache=False).last_hidden_state
        if progress:
            print(json.dumps(dict(processed=min(i+16,len(lines)), total=len(lines))), flush=True)
        vectors.append((hidden * mask).sum(1) / mask.sum(1))
    return torch.cat(vectors)


def summarize(lines, vectors, weights):
    mean, scale, coef = weights
    position = torch.arange(len(lines)).float()
    scores = ((vectors - mean) / scale) @ coef + 0.08 / (1 + position)
    chosen = []
    for i in scores.argsort(descending=True).tolist():
        if all(rouge(lines[i], lines[j]) < 0.72 for j in chosen):
            chosen.append(i)
        if len(chosen) == 2:
            break
    return ' '.join(lines[i] for i in sorted(chosen))


def train():
    rows = list(articles())
    groups = [sentences(r['article']) for r in rows]
    if len(rows) != 120:
        raise ValueError("Training needs 120 eligible articles.")
    vectors = features([s for group in groups for s in group], progress=True).split(list(map(len, groups)))
    x = torch.cat(vectors[:96])
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-5)
    targets = [torch.tensor([rouge(s, r['reference']) for s in group])
               for group, r in zip(groups, rows)]
    train_x, val_x = (x-mean)/scale, (torch.cat(vectors[96:])-mean)/scale
    train_y, val_y = torch.cat(targets[:96]), torch.cat(targets[96:])
    offset = train_y.mean()
    coef = torch.zeros(x.size(1), requires_grad=True)
    optimizer = torch.optim.Adam([coef], lr=0.0002)
    generator = torch.Generator().manual_seed(42)
    for epoch in range(1, 31):
        for ids in torch.randperm(len(x), generator=generator).split(32):
            optimizer.zero_grad()
            loss = (train_x[ids] @ coef + offset - train_y[ids]).square().mean()
            (loss + 500 / len(x) * coef.square().sum()).backward()
            optimizer.step()
        with torch.no_grad():
            # A common intercept does not change the order of sentences.
            weights = (mean, scale, coef)
            scores = [rouge(summarize(group, v, weights), row['reference'])
                      for group, v, row in zip(groups, vectors, rows)]
            metrics = dict(epoch=epoch,
                           loss=(train_x @ coef + offset - train_y).square().mean().item(),
                           validation=(val_x @ coef + offset - val_y).square().mean().item(),
                           train_score=sum(scores[:96])/96, val_score=sum(scores[96:])/24)
            print(json.dumps(dict(metrics=metrics), allow_nan=False), flush=True)
    print(json.dumps(dict(weights=[w.tolist() for w in weights]), allow_nan=False))


@torch.inference_mode()
def predict(text, mode, weights):
    lines = sentences(text)
    if mode == 'summary':
        if not lines:
            raise ValueError('Enter at least one sentence with five words.')
        return summarize(lines, features(lines), tuple(torch.tensor(w) for w in weights))
    examples = list(articles())[:3]
    prompt = ''.join('News: '+r['reference']+'\nHeadline: '+r['headline']+'\n\n' for r in examples)
    prompt += 'News: ' + tokenizer.decode(tokenizer.encode(text)[:180]) + '\nHeadline:'
    inputs = tokenizer(prompt, return_tensors='pt')
    result = model.generate(**inputs, max_new_tokens=22, do_sample=False, no_repeat_ngram_size=3,
                            pad_token_id=tokenizer.eos_token_id, eos_token_id=[198, tokenizer.eos_token_id])
    return tokenizer.decode(result[0,inputs.input_ids.size(1):], skip_special_tokens=True).strip()


if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base).eval()
    if sys.argv[1] == 'train':
        train()
    else:
        request = json.load(sys.stdin)
        print(json.dumps(predict(request["text"], sys.argv[1], request["weights"])))
