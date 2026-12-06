# MiniGPT: A ChatGPT-Style Model Built from Scratch

A small GPT language model written from scratch in Python and PyTorch, trained on my own chat data, with a terminal chatbot and a ChatGPT-style web page.

No ready-made AI model or API is used. The tokenizer, the Transformer (self-attention, feed-forward layers, residual connections), the training loop and the text generation are all implemented in about 150 lines of code.

![MiniGPT web app](screenshot.png)

## Highlights

- **GPT architecture from scratch:** character tokenizer, token and position embeddings, multi-head causal self-attention, 4 Transformer blocks and an output layer
- **Own training pipeline:** dataset builder, batching, cross-entropy loss, AdamW optimiser, train/validation split
- **Small and fast:** about 826,000 parameters; trains on a normal laptop CPU in about 8 minutes
- **Two ways to chat:** a terminal chatbot and a web page that uses only Python's built-in web server

## Results

| | |
| --- | --- |
| Model size | 826,433 parameters |
| Training data | 72,580 characters of User/Bot conversations |
| Vocabulary | 65 characters |
| Training | 1,500 steps, about 8 minutes on a 2-core CPU |
| Loss | 4.29 at the start → about 0.11 after training |

Example after training:

```
User: what is a stack
Bot: A stack is last in first out. Think of a pile of plates.
```

## How it works

1. **Data:** example questions and answers are written as `User: ...` / `Bot: ...` text.
2. **Tokenizer:** every character is turned into a number.
3. **Model:** a decoder-only Transformer, the same design family as GPT, reads the numbers and predicts the next character.
4. **Training:** the model guesses the next character, measures its error (cross-entropy loss), and adjusts its weights with backpropagation and AdamW, thousands of times.
5. **Chatting:** the question is formatted as `User: <question>\nBot:` and the model writes the answer one character at a time until the end of the line.

## Project structure

| File | What it does |
| --- | --- |
| `step1_make_dataset.py` | Builds the training conversations (`chat_data.txt`) |
| `minigpt.py` | The tokenizer and the GPT model |
| `step4_train.py` | Trains the model and saves it as `minigpt.pt` |
| `step5_chat.py` | Chat in the terminal |
| `step6_web_app_simple.py` | ChatGPT-style web page, no extra libraries |
| `step6_web_app.py` | Alternative web page built with Gradio |
| `minigpt.pt` | A trained model, ready to use |
| `GUIDE.md` | Detailed step-by-step guide and experiments |

## Run it

Requires Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate
python -m pip install torch
```

On Mac or Linux, use `source venv/bin/activate` instead.

Then:

```
python step1_make_dataset.py        # make the training data
python step4_train.py               # train the model (about 5 to 10 minutes)
python step5_chat.py                # chat in the terminal
python step6_web_app_simple.py      # chat in the browser at http://127.0.0.1:8000
```

You can skip training: `minigpt.pt` is already included.

## Limitations

This is a learning project, not a replacement for ChatGPT.

- It is trained on only about 150 example questions, so it **memorises** its answers rather than truly understanding language.
- It answers well when asked something close to its training data.
- For new questions it gives confident but wrong answers (**hallucination**). For example, "what is java" returns the answer about Python lists.

Real LLMs use the same next-token idea but with billions of parameters and trillions of words of training data.

## Ideas for future work

- Add a subword (BPE) tokenizer
- Pre-train on public-domain books before training on Q&A
- Plot the training and validation loss
- Deploy online with Hugging Face Spaces

## Built with

Python · PyTorch

## Author

Ananda Sherin, IT Engineer, IPCS Global
