"""
STEP 4 - Train the model.

"""

import time

import torch

from minigpt import CharTokenizer, MiniGPT, ask

# ---------------- Settings you can change ----------------
CONFIG = dict(block_size=128, n_embd=128, n_head=4, n_layer=4, dropout=0.1)
BATCH_SIZE = 32        # how many text pieces the model reads at once
MAX_STEPS = 1500       # how many times it updates itself
LEARNING_RATE = 1e-3   # how big each update is
EVAL_EVERY = 250       # print progress every N steps
# ---------------------------------------------------------

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", device)

# 1. Load the data and turn it into numbers
text = open("chat_data.txt", encoding="utf-8").read()
tokenizer = CharTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
print(f"Characters in data: {len(data):,}  |  Unique characters (vocabulary): {tokenizer.vocab_size}")

split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]  # 90% to learn from, 10% to test


def get_batch(source):
    """Pick random pieces of text. x = input, y = the same text shifted by one (the answers)."""
    starts = torch.randint(len(source) - CONFIG["block_size"] - 1, (BATCH_SIZE,))
    x = torch.stack([source[s : s + CONFIG["block_size"]] for s in starts])
    y = torch.stack([source[s + 1 : s + CONFIG["block_size"] + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    model.eval()
    result = {}
    for name, source in (("train", train_data), ("val", val_data)):
        losses = [model(*get_batch(source))[1].item() for _ in range(20)]
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


# 2. Build the model
model = MiniGPT(tokenizer.vocab_size, **CONFIG).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model size: {n_params:,} parameters  (ChatGPT-class models have hundreds of billions)")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# 3. The training loop
start = time.time()
for step in range(MAX_STEPS + 1):
    if step % EVAL_EVERY == 0:
        losses = estimate_loss()
        minutes = (time.time() - start) / 60
        print(f"step {step:5d} | train loss {losses['train']:.3f} | val loss {losses['val']:.3f} | {minutes:.1f} min")

    xb, yb = get_batch(train_data)
    _, loss = model(xb, yb)          # 1) guess and measure the error
    optimizer.zero_grad()
    loss.backward()                  # 2) work out how to change each number
    optimizer.step()                 # 3) change them a little

# 4. Save the trained model
torch.save({"model": model.state_dict(), "config": CONFIG, "chars": tokenizer.chars}, "minigpt.pt")
print("\nSaved the trained model to minigpt.pt")

# 5. Quick test
model.eval()
for q in ["hello", "what is python", "what is a stack", "who are you"]:
    print(f"User: {q}\nBot: {ask(model, tokenizer, q, device=device)}\n")
