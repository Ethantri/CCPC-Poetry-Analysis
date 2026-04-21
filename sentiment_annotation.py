"""
Line-by-line sentiment annotation of CCPC poems.
Model: IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment

Output (ccpc_sentiment_map.json)
---------------------------------
Key:   "<title>|||<author>"   — both fields exist verbatim in every CCPC record,
       so you can reconstruct the key from any poem dict as:
           key = f"{poem['title']}|||{poem['author']}"
       and look up additional metadata (dynasty, content, keywords) from the
       original dataset using the same expression.

Value: 4-element list of per-line sentiment dicts (one per poem line).

  {
    "锦屏岩|||翁万达": [
      {"label": "Negative", "score": 0.78},
      {"label": "Negative", "score": 0.99},
      {"label": "Negative", "score": 0.87},
      {"label": "Negative", "score": 0.96}
    ],
    ...
  }

Cross-referencing with the original dataset
--------------------------------------------
  import json

  poems = [json.loads(l) for l in open("CCPC/ccpc_train_v1.0.json") if l.strip()]
  idx   = {f"{p['title']}|||{p['author']}": p for p in poems}

  for key, sentiment in sentiment_map.items():
      poem = idx[key]          # dynasty, author, title, content, keywords
      print(poem["dynasty"], poem["keywords"], sentiment)

Speed strategy
--------------
Collect every line from every poem into one flat list, run batched inference
(BATCH_SIZE lines at a time) on MPS/CUDA/CPU, then reassemble per-poem lists.
"""

import json
import torch
from pathlib import Path
from transformers import BertTokenizer, BertForSequenceClassification

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH   = Path("CCPC/ccpc_train_v1.0.json")
OUTPUT_PATH = Path("data/ccpc_sentiment_map.json")
OUTPUT_PATH.parent.mkdir(exist_ok=True)
MODEL_NAME  = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"
BATCH_SIZE  = 128   # lines per forward pass — tune up/down to fit VRAM/RAM

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Device: {device}")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
print(f"Loading model: {MODEL_NAME}")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model     = BertForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval().to(device)

id2label = model.config.id2label   # {0: "Negative", 1: "Positive"}
print(f"Labels: {id2label}")

# ---------------------------------------------------------------------------
# Load poems  (JSONL — one JSON object per line)
# ---------------------------------------------------------------------------
print(f"\nLoading: {DATA_PATH}")
poems = []
with DATA_PATH.open(encoding="utf-8") as fh:
    for raw in fh:
        raw = raw.strip()
        if raw:
            poems.append(json.loads(raw))
print(f"Poems: {len(poems):,}")

# ---------------------------------------------------------------------------
# Flatten all poem lines into one list, keeping track of (poem_idx, line_idx)
# ---------------------------------------------------------------------------
all_lines   = []   # flat list of line strings
line_index  = []   # parallel list of (poem_idx, line_idx) tuples

for p_idx, poem in enumerate(poems):
    for l_idx, line in enumerate(poem["content"].split("|")):
        all_lines.append(line)
        line_index.append((p_idx, l_idx))

print(f"Total lines to score: {len(all_lines):,}  (batch size: {BATCH_SIZE})")

# ---------------------------------------------------------------------------
# Batched inference
# ---------------------------------------------------------------------------
n_lines   = len(all_lines)
all_preds = []   # list of (label_str, score_float)

for start in range(0, n_lines, BATCH_SIZE):
    batch_texts = all_lines[start : start + BATCH_SIZE]

    encoded = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**encoded).logits                          # (B, num_labels)

    probs    = torch.nn.functional.softmax(logits, dim=-1)       # (B, num_labels)
    pred_idx = probs.argmax(dim=-1)                              # (B,)

    for i in range(len(batch_texts)):
        idx   = pred_idx[i].item()
        score = probs[i, idx].item()
        all_preds.append({"label": id2label[idx], "score": round(score, 4)})

    if (start // BATCH_SIZE + 1) % 100 == 0 or start + BATCH_SIZE >= n_lines:
        done = min(start + BATCH_SIZE, n_lines)
        print(f"  lines scored: {done:,} / {n_lines:,}", flush=True)

# ---------------------------------------------------------------------------
# Reassemble per-poem sentiment lists
# ---------------------------------------------------------------------------
# Figure out max lines per poem so we can pre-allocate
max_lines_per_poem = max(
    len(poem["content"].split("|")) for poem in poems
)
poem_sentiments = [None] * len(poems)
for (p_idx, l_idx), pred in zip(line_index, all_preds):
    if poem_sentiments[p_idx] is None:
        n = len(poems[p_idx]["content"].split("|"))
        poem_sentiments[p_idx] = [None] * n
    poem_sentiments[p_idx][l_idx] = pred

# ---------------------------------------------------------------------------
# Build output map:  "<title>|||<author>" -> [sent_line1, sent_line2, ...]
# The key is reconstructible from any CCPC record as:
#     f"{poem['title']}|||{poem['author']}"
# ---------------------------------------------------------------------------
sentiment_map = {}
for poem, sentiments in zip(poems, poem_sentiments):
    key = f"{poem['title']}|||{poem['author']}"
    sentiment_map[key] = sentiments

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
    json.dump(sentiment_map, fh, ensure_ascii=False, indent=2)

print(f"\nSaved {len(sentiment_map):,} poems → {OUTPUT_PATH}")

# ---------------------------------------------------------------------------
# Quick sample
# ---------------------------------------------------------------------------
print("\n--- Sample ---")
for poem in poems[:3]:
    key        = f"{poem['title']}|||{poem['author']}"
    lines      = poem["content"].split("|")
    sentiments = sentiment_map[key]
    print(f"\nkey: {key!r}")
    print(f"《{poem['title']}》 ({poem['author']}, {poem['dynasty']})")
    for line, s in zip(lines, sentiments):
        print(f"  {line}  →  {s['label']} ({s['score']})")
