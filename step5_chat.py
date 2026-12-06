"""
STEP 5 - Chat with your model in the terminal.

"""

from minigpt import ask, load_model

model, tokenizer = load_model("minigpt.pt")
print("MiniGPT is ready! Type 'quit' to exit.\n")

while True:
    question = input("You: ")
    if question.strip().lower() in {"quit", "exit"}:
        print("Bot: Goodbye!")
        break
    print("Bot:", ask(model, tokenizer, question), "\n")
