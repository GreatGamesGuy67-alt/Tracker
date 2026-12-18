import json
import math
import os
import re
import urllib.request
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. ORIGINAL HYPERPARAMETERS (From trainer.html)
# ==========================================
BASE_URL = "https://grapegreen-inc.github.io/GrapeGreen/dashboard/site/Grape_Ai/Training%20tools/"

URLS = {
    "code": BASE_URL + "CodeTraining.txt",
    "pairs": BASE_URL + "PromptResponsePairs.txt",
    "wiki": BASE_URL + "WikiArtcilesTrain.txt",
}

# Exact OG Training Variables from trainer.html
EPOCHS = 5
LEARNING_RATE = 0.003
VALIDATION_FRACTION = 0.2

# Exact OG Generation Settings from trainer.html
TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.1
FREQUENCY_PENALTY = 0.0
PRESENCE_PENALTY = 0.0
MAX_NEW_TOKENS = 40

# ~108K Parameter Architecture
MODEL_CONFIG = {
    "vocab_size": 512,
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 128,
    "max_seq_len": 128,
    "dropout": 0.1,
    "batch_size": 16,
}

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<USER>", "<AI>"]


# ==========================================
# 2. FETCH DATASETS DIRECTLY FROM URLS
# ==========================================
def fetch_url_text(url):
    print(f"Fetching: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "GrapeGreen-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read().decode("utf-8")


def load_training_texts_from_urls():
    texts = []

    # A. Prompt/response pairs — one JSON object per line
    raw_pairs = fetch_url_text(URLS["pairs"])
    pair_count = 0
    for line in raw_pairs.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            p = obj.get("prompt", "").strip()
            r = obj.get("response", "").strip()
            if p and r:
                texts.append(f"<BOS> <USER> {p} <AI> {r} <EOS>")
                pair_count += 1
        except json.JSONDecodeError:
            pass
    print(f"Loaded {pair_count} prompt/response pairs.")

    # B. Code snippets — format: language:["purpose";"snippet"]
    raw_code = fetch_url_text(URLS["code"])
    code_count = 0
    pattern = re.compile(r'^([a-zA-Z0-9_+-]+):\["(.*?)";"(.*)"\]$')
    for line in raw_code.splitlines():
        line = line.strip()
        m = pattern.match(line)
        if m:
            lang, purpose, snippet = m.groups()
            texts.append(f"<BOS> <USER> {lang}: {purpose} <AI> {snippet} <EOS>")
            code_count += 1
    print(f"Loaded {code_count} code snippets.")

    # C. Wikipedia-style articles — separate each article with a line containing -----
    raw_wiki = fetch_url_text(URLS["wiki"])
    articles = [a.strip() for a in re.split(r"(?m)^-----$", raw_wiki) if a.strip()]
    wiki_chunks = 0
    for art in articles:
        words = art.split()
        for i in range(0, len(words), 90):
            chunk = " ".join(words[i : i + 90])
            texts.append(f"<BOS> {chunk} <EOS>")
            wiki_chunks += 1
    print(f"Loaded {len(articles)} wiki articles ({wiki_chunks} chunks).")

    if not texts:
        raise RuntimeError("No training examples parsed from the fetched URLs.")
    return texts


# ==========================================
# 3. TOKENIZER
# ==========================================
TOKEN_REGEX = re.compile(r"<[A-Z]+>|[A-Za-z0-9_']+|[.,!?;:\-\(\)\[\]\{\}\"'/=+*<>]+")


def tokenize(text):
    return TOKEN_REGEX.findall(text)


class WordTokenizer:
    def __init__(self, texts, max_vocab):
        counts = Counter()
        for t in texts:
            for tok in tokenize(t):
                if tok not in SPECIAL_TOKENS:
                    counts[tok] += 1

        most_common = [w for w, _ in counts.most_common(max_vocab - len(SPECIAL_TOKENS))]
        self.id_to_tok = SPECIAL_TOKENS + most_common
        self.tok_to_id = {tok: i for i, tok in enumerate(self.id_to_tok)}

    def encode(self, text):
        unk_id = self.tok_to_id["<UNK>"]
        return [self.tok_to_id.get(tok, unk_id) for tok in tokenize(text)]

    def decode(self, ids):
        out = []
        for i in ids:
            tok = self.id_to_tok[i]
            if tok in ("<PAD>", "<BOS>", "<USER>", "<AI>"):
                continue
            if tok == "<EOS>":
                break
            if out and re.match(r"^[.,!?;:\)\]\}'\"]+$", tok):
                out[-1] += tok
            else:
                out.append(tok)
        return " ".join(out)


# ==========================================
# 4. DECODER-ONLY TRANSFORMER (~108K PARAMS)
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_len, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len)))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, max_len, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GrapeMiniTransformer(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.max_seq_len = cfg["max_seq_len"]
        self.tok_emb = nn.Embedding(vocab_size, cfg["d_model"])
        self.pos_emb = nn.Embedding(cfg["max_seq_len"], cfg["d_model"])
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    cfg["d_model"],
                    cfg["n_heads"],
                    cfg["d_ff"],
                    cfg["max_seq_len"],
                    cfg["dropout"],
                )
                for _ in range(cfg["n_layers"])
            ]
        )
        self.ln_f = nn.LayerNorm(cfg["d_model"])
        self.lm_head = nn.Linear(cfg["d_model"], vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        tokenizer,
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        frequency_penalty=FREQUENCY_PENALTY,
        presence_penalty=PRESENCE_PENALTY,
    ):
        self.eval()
        formatted = f"<BOS> <USER> {prompt} <AI>"
        ids = tokenizer.encode(formatted)
        idx = torch.tensor([ids[-self.max_seq_len :]], dtype=torch.long)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits = self(idx_cond)[:, -1, :]

            # Apply Repetition, Frequency, and Presence Penalties
            seen_counts = Counter(idx[0].tolist())
            for token_id, count in seen_counts.items():
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty
                logits[0, token_id] -= frequency_penalty * count + presence_penalty

            # Apply Temperature
            logits = logits / max(temperature, 1e-5)

            # Apply Top-K
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Apply Top-P (Nucleus sampling)
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if next_id.item() == tokenizer.tok_to_id["<EOS>"]:
                break

        generated_ids = idx[0].tolist()[len(ids) :]
        return tokenizer.decode(generated_ids)


# ==========================================
# 5. DATASET & TRAIN / VALIDATION SPLIT
# ==========================================
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len):
        self.samples = []
        pad_id = tokenizer.tok_to_id["<PAD>"]
        for t in texts:
            ids = tokenizer.encode(t)[: max_len + 1]
            if len(ids) < 3:
                continue
            x = ids[:-1]
            y = ids[1:]
            pad_len = max_len - len(x)
            x = x + [pad_id] * pad_len
            y = y + [-100] * pad_len
            self.samples.append((torch.tensor(x), torch.tensor(y)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def main():
    torch.manual_seed(42)
    texts = load_training_texts_from_urls()
    tokenizer = WordTokenizer(texts, MODEL_CONFIG["vocab_size"])
    actual_vocab = len(tokenizer.id_to_tok)

    full_dataset = TextDataset(texts, tokenizer, MODEL_CONFIG["max_seq_len"])
    val_size = max(1, int(len(full_dataset) * VALIDATION_FRACTION))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=False)

    model = GrapeMiniTransformer(MODEL_CONFIG, actual_vocab)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Vocab size: {actual_vocab} | Total parameters: {total_params:,}")
    print(
        f"Training with OG vars -> Epochs: {EPOCHS}, LR: {LEARNING_RATE}, "
        f"Val fraction: {VALIDATION_FRACTION} (Train: {train_size}, Val: {val_size})"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, actual_vocab), y.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, actual_vocab), y.view(-1), ignore_index=-100)
                val_loss += loss.item()

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

    # Test with exact OG Generation Settings
    print("\n--- SAMPLE GENERATIONS (OG SETTINGS) ---")
    for test_prompt in ["Hi, how are you?", "Hey Grape AI, what's up?", "What's your favorite color, Grape AI?"]:
        reply = model.generate(tokenizer, test_prompt)
        print(f"Prompt: {test_prompt}\nGenerated response: {reply}\n")

    # Export JSON
    os.makedirs("models", exist_ok=True)
    export_path = "models/grape_ai_model.json"
    export_data = {
        "architecture": "GrapeMiniTransformer-PyTorch",
        "total_params": total_params,
        "hyperparameters": {
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "validation_fraction": VALIDATION_FRACTION,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
            "frequency_penalty": FREQUENCY_PENALTY,
            "presence_penalty": PRESENCE_PENALTY,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "config": MODEL_CONFIG,
        "vocab": tokenizer.id_to_tok,
        "weights": {k: v.cpu().tolist() for k, v in model.state_dict().items()},
    }
    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f)
    print(f"Exported model JSON to {export_path}")


if __name__ == "__main__":
    main()
