import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

DATA = Path(__file__).resolve().parents[1] / "data/news/news_summary.csv"
BATCH_SIZE = 16
BLOCK_SIZE = 64
EMBEDDING_SIZE = 64
NUM_HEADS = 4
NUM_LAYERS = 2
LEARNING_RATE = 0.001
STEPS = 1000

DEVICE = torch.device("cpu")


# ==================================================
# 3. CHARACTER-LEVEL TOKENIZATION
# ==================================================

def tokenize_text(text):

    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    encoded_data = torch.tensor(
        [stoi[ch] for ch in text],
        dtype=torch.long
    )

    return encoded_data, stoi, itos, vocab_size


# ==================================================
# 4. SPLIT DATASET
# ==================================================

def news_articles():
    articles = {}
    with DATA.open(encoding="latin1", newline="") as source:
        for row in csv.DictReader(source):
            body = " ".join((row.get("ctext") or "").split())
            headline = " ".join((row.get("headlines") or "").split())
            if body and headline:
                articles.setdefault(body, headline)
    if len(articles) < 2:
        raise ValueError("News Summary needs at least two distinct articles with headlines.")
    return [f"{title}\n{body}\n\n" for body, title in articles.items()]


# ==================================================
# 5. PREPARE INPUT AND TARGET BATCHES
# ==================================================

def get_batch(data):

    ix = torch.randint(
        len(data) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[i:i + BLOCK_SIZE] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + BLOCK_SIZE + 1] for i in ix
    ])

    return x.to(DEVICE), y.to(DEVICE)


# ==================================================
# 6. CREATE TRANSFORMER MODEL
# ==================================================

def create_model(vocab_size):

    head_size = EMBEDDING_SIZE // NUM_HEADS

    model = nn.ModuleDict({

        "token_embedding": nn.Embedding(
            vocab_size, EMBEDDING_SIZE
        ),

        "position_embedding": nn.Embedding(
            BLOCK_SIZE, EMBEDDING_SIZE
        ),

        "layers": nn.ModuleList(),

        "final_norm": nn.LayerNorm(EMBEDDING_SIZE),

        "output": nn.Linear(
            EMBEDDING_SIZE, vocab_size
        )
    })

    # Create Transformer layers

    for layer in range(NUM_LAYERS):

        heads = nn.ModuleList()

        # Create attention heads

        for head in range(NUM_HEADS):

            head_parameters = nn.ModuleDict({

                "query": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size,
                    bias=False
                ),

                "key": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size,
                    bias=False
                ),

                "value": nn.Linear(
                    EMBEDDING_SIZE,
                    head_size,
                    bias=False
                )
            })

            heads.append(head_parameters)

        # Create complete Transformer layer

        layer_parameters = nn.ModuleDict({

            "heads": heads,

            "projection": nn.Linear(
                EMBEDDING_SIZE,
                EMBEDDING_SIZE
            ),

            "norm1": nn.LayerNorm(
                EMBEDDING_SIZE
            ),

            "feedforward": nn.Sequential(

                nn.Linear(
                    EMBEDDING_SIZE,
                    4 * EMBEDDING_SIZE
                ),

                nn.ReLU(),

                nn.Linear(
                    4 * EMBEDDING_SIZE,
                    EMBEDDING_SIZE
                )
            ),

            "norm2": nn.LayerNorm(
                EMBEDDING_SIZE
            )
        })

        model["layers"].append(layer_parameters)

    return model.to(DEVICE)


# ==================================================
# 7. SELF-ATTENTION
# ==================================================

def self_attention(x, head_parameters):

    B, T, C = x.shape

    # Query, Key and Value projections

    query = head_parameters["query"](x)
    key = head_parameters["key"](x)
    value = head_parameters["value"](x)

    # Calculate attention scores

    scores = query @ key.transpose(-2, -1)

    # Scaled dot-product attention

    scores = scores / (key.shape[-1] ** 0.5)

    # Create causal mask

    mask = torch.tril(
        torch.ones(T, T, device=x.device)
    )

    # Prevent attention to future characters

    scores = scores.masked_fill(
        mask == 0,
        float("-inf")
    )

    # Convert scores into probabilities

    attention_weights = F.softmax(scores, dim=-1)

    # Calculate weighted values

    output = attention_weights @ value

    return output


# ==================================================
# 8. MULTI-HEAD ATTENTION
# ==================================================

def multi_head_attention(x, attention_parameters):

    head_outputs = []

    for head in attention_parameters["heads"]:

        output = self_attention(x, head)

        head_outputs.append(output)

    # Concatenate all attention head outputs

    output = torch.cat(head_outputs, dim=-1)

    # Apply linear projection

    output = attention_parameters["projection"](output)

    return output


# ==================================================
# 9. FEED-FORWARD NETWORK
# ==================================================

def feed_forward(x, feedforward_parameters):

    output = feedforward_parameters["feedforward"](x)

    return output


# ==================================================
# 10. TRANSFORMER FORWARD PASS
# ==================================================

def forward(x, model, targets=None):

    B, T = x.shape

    # Token embeddings

    token_emb = model["token_embedding"](x)

    # Positional embeddings

    positions = torch.arange(T, device=x.device)

    position_emb = model["position_embedding"](positions)

    # Combine token and positional embeddings

    x = token_emb + position_emb

    # Process each Transformer layer

    for layer_parameters in model["layers"]:

        # Multi-head attention

        attention_output = multi_head_attention(
            x, layer_parameters
        )

        # Residual connection

        x = x + attention_output

        # Layer normalization

        x = layer_parameters["norm1"](x)

        # Feed-forward network

        ff_output = feed_forward(
            x, layer_parameters
        )

        # Residual connection

        x = x + ff_output

        # Layer normalization

        x = layer_parameters["norm2"](x)

    # Final layer normalization

    x = model["final_norm"](x)

    # Output vocabulary scores

    logits = model["output"](x)

    # Calculate loss

    loss = None

    if targets is not None:

        logits = logits.reshape(
            -1, logits.shape[-1]
        )

        targets = targets.reshape(-1)

        loss = F.cross_entropy(logits, targets)

    return logits, loss


# ==================================================
# 11. TRAIN THE TRANSFORMER MODEL
# ==================================================

def train_model(model, train_data, val_data, progress):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    val_x, val_y = get_batch(val_data)
    for step in range(1, STEPS + 1):
        model.train()
        x, y = get_batch(train_data)
        _, loss = forward(x, model, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                _, val_loss = forward(val_x, model, val_y)
            progress(step, loss.item(), val_loss.item())


def generate(model, start, max_tokens):

    model.eval()

    with torch.no_grad():

        for i in range(max_tokens):

            # Use only the latest BLOCK_SIZE characters

            idx = start[:, -BLOCK_SIZE:]

            # Forward pass

            logits, loss = forward(idx, model)

            # Select the last character's predictions

            logits = logits[:, -1, :]

            # Convert logits into probabilities

            probabilities = F.softmax(
                logits, dim=-1
            )

            # Sample the next character

            next_char = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append predicted character

            start = torch.cat(
                (start, next_char),
                dim=1
            )

    return start


router = APIRouter(prefix="/api/scratch")
lock = Lock()
session = None
report = dict(status="idle", history=[], steps=STEPS, elapsed=0)


@router.get("")
def status():
    with lock:
        result = dict(report, history=list(report["history"]))
        if result["status"] == "training":
            result["elapsed"] = round(monotonic() - result["started"], 1)
        return result


def fit():
    global session
    def record(step, loss, validation):
        with lock:
            report["history"].append(dict(step=step, loss=loss, validation=validation))

    try:
        articles = news_articles()
        split = int(0.9 * len(articles))
        boundary = sum(map(len, articles[:split]))
        data, stoi, itos, size = tokenize_text("".join(articles))
        training, validation = data[:boundary], data[boundary:]
        if min(len(training), len(validation)) <= BLOCK_SIZE + 1:
            raise ValueError("Insufficient news text for training and validation.")
        model = create_model(size)
        with lock:
            report.update(train_articles=split, val_articles=len(articles)-split,
                          vocabulary=size, train_chars=len(training), val_chars=len(validation),
                          parameters=sum(p.numel() for p in model.parameters()))
        train_model(model, training, validation, record)
        model.zero_grad(set_to_none=True)
        with lock:
            session = (model.eval(), stoi, itos)
            report.update(status="completed", elapsed=round(monotonic()-report["started"], 1))
    except Exception as exc:
        with lock:
            report.update(status="failed", error=str(exc))


@router.post("/train", status_code=202)
def start():
    global session
    with lock:
        if report["status"] == "training":
            raise HTTPException(409, "Training is already running.")
        if not DATA.is_file():
            raise HTTPException(400, "Place the News Summary CSV in data/news/news_summary.csv.")
        session = None
        report.clear()
        report.update(status="training", started=monotonic(), history=[], steps=STEPS)
    Thread(target=fit, daemon=True).start()
    return status()


class Prompt(BaseModel):
    text: str = Field(min_length=1, max_length=256)
    length: int = Field(default=300, ge=1, le=500)


@router.post("/generate")
def complete(prompt: Prompt):
    with lock:
        current = session
    if current is None:
        raise HTTPException(409, "Train the Transformer first.")
    model, stoi, itos = current
    missing = sorted(set(prompt.text) - set(stoi))
    if missing:
        raise HTTPException(400, "Characters outside the training vocabulary: " + repr(missing))
    seed = torch.tensor([[stoi[ch] for ch in prompt.text]], device=DEVICE)
    output = generate(model, seed, prompt.length)
    return {"text": "".join(itos[i] for i in output[0].tolist())}
