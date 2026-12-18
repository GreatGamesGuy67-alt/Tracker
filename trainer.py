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

# Exact OG Architecture (vocabularySize: 259 = 3 special tokens + 256 UTF-8 bytes)
MODEL_CONFIG = {
    "dimension": 64,
    "heads": 4,
    "layers": 2,
    "feedForwardDimension": 128,
    "maxContext": 128,
    "vocabularySize": 259,
    "dropout": 0.1,
    "batch_size": 16,
}

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]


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
                texts.append(f"User: {p}\nAssistant: {r}")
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
            texts.append(f"User: {lang} - {purpose}\nAssistant: {snippet}")
            code_count += 1
    print(f"Loaded {code_count} code snippets.")

    # C. Wikipedia-style articles — separate each article with a line containing -----
    raw_wiki = fetch_url_text(URLS["wiki"])
    articles = [a.strip() for a in re.split(r"(?m)^-----$", raw_wiki) if a.strip()]
    wiki_chunks = 0
    for art in articles:
        # Slice into maxContext-sized chunks so UTF-8 bytes fit inside 128 tokens
        for i in range(0, len(art), MODEL_CONFIG["maxContext"] - 4):
            chunk = art[i : i + MODEL_CONFIG["maxContext"] - 4]
            texts.append(chunk)
            wiki_chunks += 1
    print(f"Loaded {len(articles)} wiki articles ({wiki_chunks} chunks).")

    if not texts:
        raise RuntimeError("No training examples parsed from the fetched URLs.")
    return texts


# ==========================================
# 3. BYTE-LEVEL TOKENIZER (Vocab Size = 259)
# ==========================================
class ByteTokenizer:
    def __init__(self):
        # 0: <PAD>, 1: <BOS>, 2: <EOS>, 3..258: raw byte values 0..255
        self.special_tokens = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2}
        self.id_to_token = {0: "<PAD>", 1: "<BOS>", 2: "<EOS>"}
        for b in range(256):
            self.id_to_token[b + 3] = chr(b)

    def encode(self, text, add_special=True):
        raw_bytes = list(text.encode("utf-8"))
        ids = [b + 3 for b in raw_bytes]
        if add_special:
            return [1] + ids + [2]
        return ids

    def decode(self, ids):
        byte_vals = []
        for idx in ids:
            if idx == 2:  # <EOS>
                break
            if idx >= 3:
                byte_vals.append(idx - 3)
        return bytes(byte_vals).decode("utf-8", errors="replace")

    def to_json_dict(self):
        return {
            "type": "byte",
            "specialTokens": self.special_tokens,
            "vocabularySize": MODEL_CONFIG["vocabularySize"],
        }


# ==========================================
# 4. DECODER-ONLY TRANSFORMER (~108K PARAMS)
# ==========================================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_len, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len)))

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = self.dropout(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, max_len, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.dropout(self.ff2(F.gelu(self.ff1(self.ln2(x)))))
        return x


class GrapeMiniTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.max_context = cfg["maxContext"]
        self.tok_emb = nn.Embedding(cfg["vocabularySize"], cfg["dimension"])
        self.pos_emb = nn.Embedding(cfg["maxContext"], cfg["dimension"])
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    cfg["dimension"],
                    cfg["heads"],
                    cfg["feedForwardDimension"],
                    cfg["maxContext"],
                    cfg["dropout"],
                )
                for _ in range(cfg["layers"])
            ]
        )
        self.ln_f = nn.LayerNorm(cfg["dimension"])
        self.lm_head = nn.Linear(cfg["dimension"], cfg["vocabularySize"], bias=False)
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
        formatted = f"User: {prompt}\nAssistant:"
        ids = [1] + tokenizer.encode(formatted, add_special=False)
        idx = torch.tensor([ids[-self.max_context :]], dtype=torch.long)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_context :]
            logits = self(idx_cond)[:, -1, :]

            seen_counts = Counter(idx[0].tolist())
            for token_id, count in seen_counts.items():
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= repetition_penalty
                else:
                    logits[0, token_id] *= repetition_penalty
                logits[0, token_id] -= frequency_penalty * count + presence_penalty

            logits = logits / max(temperature, 1e-5)

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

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
            if next_id.item() == 2:  # <EOS>
                break

        generated_ids = idx[0].tolist()[len(ids) :]
        return tokenizer.decode(generated_ids)


# ==========================================
# 5. DATASET & TRAIN / VALIDATION SPLIT
# ==========================================
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len):
        self.samples = []
        for t in texts:
            ids = tokenizer.encode(t, add_special=True)[: max_len + 1]
            if len(ids) < 3:
                continue
            x = ids[:-1]
            y = ids[1:]
            pad_len = max_len - len(x)
            x = x + [0] * pad_len
            y = y + [-100] * pad_len
            self.samples.append((torch.tensor(x), torch.tensor(y)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


# ==========================================
# 6. EXPORT IN EXACT GRAPEGREEN JSON FORMAT
# ==========================================
def export_grapegreen_json(model, tokenizer, filepath):
    parameters_dict = {}
    for name, param in model.named_parameters():
        # Transpose 2D linear weights from PyTorch [out, in] to TF.js [in, out] convention
        tensor = param.detach().cpu()
        if tensor.ndim == 2 and name != "tok_emb.weight" and name != "pos_emb.weight":
            tensor = tensor.t().contiguous()
        parameters_dict[name] = {
            "shape": list(tensor.shape),
            "values": [round(float(v), 6) for v in tensor.flatten().tolist()],
        }

    # Allow <EOS> (2) and printable UTF-8 byte tokens (3..258)
    allowed_tokens = [2] + list(range(3, MODEL_CONFIG["vocabularySize"]))

    export_payload = {
        "format": "grapegreen-mini-transformer",
        "version": 1,
        "architecture": {
            "dimension": MODEL_CONFIG["dimension"],
            "heads": MODEL_CONFIG["heads"],
            "layers": MODEL_CONFIG["layers"],
            "feedForwardDimension": MODEL_CONFIG["feedForwardDimension"],
            "maxContext": MODEL_CONFIG["maxContext"],
            "vocabularySize": MODEL_CONFIG["vocabularySize"],
        },
        "tokenizer": tokenizer.to_json_dict(),
        "allowedGenerationTokens": allowed_tokens,
        "parameters": parameters_dict,
    }

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)
    print(f"Exported model JSON in 'grapegreen-mini-transformer' v1 format to {filepath}")


def main():
    torch.manual_seed(42)
    texts = load_training_texts_from_urls()
    tokenizer = ByteTokenizer()

    full_dataset = TextDataset(texts, tokenizer, MODEL_CONFIG["maxContext"])
    val_size = max(1, int(len(full_dataset) * VALIDATION_FRACTION))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=MODEL_CONFIG["batch_size"], shuffle=False)

    model = GrapeMiniTransformer(MODEL_CONFIG)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Vocab size: {MODEL_CONFIG['vocabularySize']} | Total parameters: {total_params:,}")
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
            loss = F.cross_entropy(
                logits.view(-1, MODEL_CONFIG["vocabularySize"]), y.view(-1), ignore_index=-100
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, MODEL_CONFIG["vocabularySize"]), y.view(-1), ignore_index=-100
                )
                val_loss += loss.item()

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch}/{EPOCHS} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

    print("\n--- SAMPLE GENERATIONS (OG SETTINGS) ---")
    for test_prompt in ["Hi, how are you?", "Hey Grape AI, what's up?", "What's your favorite color, Grape AI?"]:
        reply = model.generate(tokenizer, test_prompt)
        print(f"Prompt: {test_prompt}\nGenerated response: {reply}\n")

    export_grapegreen_json(model, tokenizer, "models/grape_ai_model.json")


if __name__ == "__main__":
    main()
