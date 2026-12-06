"""
STEP 6 - A ChatGPT-style web page for your model.

"""

import gradio as gr

from minigpt import ask, load_model

model, tokenizer = load_model("minigpt.pt")


def respond(message, history):
    return ask(model, tokenizer, message)


demo = gr.ChatInterface(
    fn=respond,
    title="🤖 MiniGPT",
    description="A small ChatGPT built and trained from scratch by CSE students.",
    examples=["hello", "what is python", "what is a stack", "what is deadlock"],
)

if __name__ == "__main__":
    demo.launch()
