"""
STEP 2 and 3 - The tokenizer and the GPT model, written from scratch.

"""

import math

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------
# STEP 2: Tokenizer - turn text into numbers and back
# ---------------------------------------------------------------
class CharTokenizer:
    """Gives every character a number. 'a' -> 5, 'b' -> 6, and so on."""

    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string -> id
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # id -> string

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[ch] for ch in text if ch in self.stoi]  # skips unknown characters

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------
# STEP 3: The model
# ---------------------------------------------------------------
class SelfAttention(nn.Module):
    """Lets every character look back at the characters before it
    and decide which ones matter for predicting the next one."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)  # query, key, value in one layer
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        # The mask stops the model from "cheating" by looking at future characters
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch, time (characters), channels
        q, k, v = self.qkv(x).split(C, dim=2)
        head_size = C // self.n_head
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_size)  # how related each pair is
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))

        out = weights @ v  # mix the values using the attention weights
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.proj(out))


class Block(nn.Module):
    """One transformer block: attention (communicate) + feed-forward (think)."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_embd=128, n_head=4, n_layer=4, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)      # what each character means
        self.pos_emb = nn.Embedding(block_size, n_embd)        # where it is in the sentence
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)              # a score for every possible next character

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:  # during training: how wrong were the guesses?
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.5, stop_id=None):
        """Write new text one character at a time."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]          # only the last block_size characters fit
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)              # scores -> probabilities
            next_id = torch.multinomial(probs, num_samples=1)  # pick the next character
            idx = torch.cat((idx, next_id), dim=1)
            if stop_id is not None and next_id.item() == stop_id:
                break
        return idx


# ---------------------------------------------------------------
# Helpers used by chat.py and app.py
# ---------------------------------------------------------------
def load_model(path="minigpt.pt", device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    tokenizer = CharTokenizer("")
    tokenizer.chars = checkpoint["chars"]
    tokenizer.stoi = {ch: i for i, ch in enumerate(tokenizer.chars)}
    tokenizer.itos = {i: ch for i, ch in enumerate(tokenizer.chars)}
    model = MiniGPT(tokenizer.vocab_size, **checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, tokenizer


def ask(model, tokenizer, question, temperature=0.3, device="cpu"):
    """Format the question like the training data, then let the model write the answer."""
    prompt = f"User: {question.strip().lower()}\nBot:"
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=200, temperature=temperature, stop_id=tokenizer.stoi.get("\n"))
    answer = tokenizer.decode(out[0, ids.shape[1]:].tolist())
    return answer.strip()
