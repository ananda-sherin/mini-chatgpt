"""
STEP 1 - Make the training data.

"""

import random

# Each entry: (different ways to ask the question, the answer)
KNOWLEDGE = [
    # --- Greetings and about the bot ---
    (["hi", "hello", "hey", "good morning", "hello there"],
     "Hello! I am MiniGPT. Ask me anything about computer science."),
    (["how are you", "how are you doing", "how is it going"],
     "I am doing great, thank you! How can I help you today?"),
    (["who are you", "what is your name", "what are you", "introduce yourself"],
     "I am MiniGPT, a small chatbot built from scratch by CSE students."),
    (["who made you", "who created you", "who built you"],
     "I was built and trained from scratch by students of Kaimanam Polytechnic College."),
    (["thank you", "thanks", "thanks a lot", "thank you so much"],
     "You are welcome! Happy to help."),
    (["bye", "goodbye", "see you", "see you later"],
     "Goodbye! Keep learning and keep coding."),
    (["what can you do", "how can you help me", "help"],
     "I can answer simple questions about programming, data structures, networks and AI."),

    # --- Programming basics ---
    (["what is python", "tell me about python", "explain python", "define python"],
     "Python is an easy programming language used for web apps, data and AI."),
    (["what is a variable", "explain variable", "define variable"],
     "A variable is a name that stores a value, like age = 18."),
    (["what is a loop", "explain loops", "define loop"],
     "A loop repeats a block of code. Python has for loops and while loops."),
    (["what is a function", "explain function", "define function"],
     "A function is a reusable block of code. In Python we create it with def."),
    (["what is a list", "explain list in python", "define list"],
     "A list stores many values in order, like marks = [80, 90, 75]."),
    (["what is a dictionary", "explain dictionary in python", "define dictionary"],
     "A dictionary stores key and value pairs, like {'name': 'Anu', 'age': 18}."),
    (["what is oop", "explain object oriented programming", "define oop"],
     "OOP means object oriented programming. It organises code into classes and objects."),
    (["what is a class", "explain class", "define class"],
     "A class is a blueprint for creating objects."),
    (["what is an object", "explain object", "define object"],
     "An object is an instance of a class, with its own data and methods."),
    (["what is inheritance", "explain inheritance", "define inheritance"],
     "Inheritance lets a class reuse the code of another class."),
    (["what is recursion", "explain recursion", "define recursion"],
     "Recursion is when a function calls itself to solve a smaller part of the problem."),
    (["what is a compiler", "explain compiler", "define compiler"],
     "A compiler translates the whole program into machine code before it runs."),
    (["what is an interpreter", "explain interpreter", "define interpreter"],
     "An interpreter runs the program line by line. Python uses an interpreter."),
    (["what is a bug", "what is debugging", "explain debugging"],
     "A bug is a mistake in code. Debugging means finding and fixing bugs."),

    # --- Data structures and algorithms ---
    (["what is an array", "explain array", "define array"],
     "An array stores items of the same type in continuous memory."),
    (["what is a stack", "explain stack", "define stack"],
     "A stack is last in first out. Think of a pile of plates."),
    (["what is a queue", "explain queue", "define queue"],
     "A queue is first in first out. Think of a line at a ticket counter."),
    (["what is a linked list", "explain linked list", "define linked list"],
     "A linked list is a chain of nodes where each node points to the next one."),
    (["what is an algorithm", "explain algorithm", "define algorithm"],
     "An algorithm is a step by step method to solve a problem."),
    (["what is sorting", "explain sorting", "define sorting"],
     "Sorting arranges items in order, for example bubble sort or merge sort."),
    (["what is binary search", "explain binary search", "define binary search"],
     "Binary search finds an item in a sorted list by halving the search area each step."),

    # --- Databases, OS and networks ---
    (["what is a database", "explain database", "define database"],
     "A database stores data in an organised way so it is easy to search and update."),
    (["what is sql", "explain sql", "define sql"],
     "SQL is a language used to create, read, update and delete data in a database."),
    (["what is a primary key", "explain primary key", "define primary key"],
     "A primary key is a column that uniquely identifies each row in a table."),
    (["what is an operating system", "explain operating system", "define os"],
     "An operating system manages the hardware and runs programs, like Windows or Linux."),
    (["what is a process", "explain process", "define process"],
     "A process is a program that is running."),
    (["what is deadlock", "explain deadlock", "define deadlock"],
     "Deadlock is when processes wait for each other forever and none can continue."),
    (["what is a network", "explain computer network", "define network"],
     "A network connects computers so they can share data."),
    (["what is an ip address", "explain ip address", "define ip address"],
     "An IP address is a unique number that identifies a device on a network."),
    (["what is http", "explain http", "define http"],
     "HTTP is the protocol web browsers use to talk to web servers."),
    (["what is html", "explain html", "define html"],
     "HTML is the language used to build the structure of web pages."),
    (["what is css", "explain css", "define css"],
     "CSS is used to style web pages with colours, fonts and layouts."),
    (["what is the cloud", "explain cloud computing", "define cloud computing"],
     "Cloud computing means using servers on the internet instead of your own computer."),
    (["what is git", "explain git", "define git"],
     "Git is a tool that tracks changes in your code and lets teams work together."),
    (["what is an api", "explain api", "define api"],
     "An API lets one program talk to another program."),

    # --- AI ---
    (["what is ai", "explain artificial intelligence", "define ai"],
     "AI means artificial intelligence: computers doing tasks that need human-like thinking."),
    (["what is machine learning", "explain machine learning", "define machine learning"],
     "Machine learning lets computers learn patterns from data instead of fixed rules."),
    (["what is a neural network", "explain neural network", "define neural network"],
     "A neural network is a model made of layers of connected numbers that learn from data."),
    (["what is gpt", "explain gpt", "what does gpt mean"],
     "GPT means generative pre-trained transformer. It predicts the next piece of text."),
    (["what is chatgpt", "explain chatgpt", "how does chatgpt work"],
     "ChatGPT is a very large GPT model trained on huge amounts of text to chat with people."),
    (["how do you work", "how were you trained", "how do you answer"],
     "I read example conversations and learned to predict the next letter, one at a time."),
]

COPIES = 5  # how many times each conversation appears (more copies = learns faster)


def main():
    pairs = []
    for questions, answer in KNOWLEDGE:
        for q in questions:
            pairs.append(f"User: {q}\nBot: {answer}\n\n")

    random.seed(42)
    lines = []
    for _ in range(COPIES):
        random.shuffle(pairs)
        lines.extend(pairs)

    with open("chat_data.txt", "w", encoding="utf-8") as f:
        f.write("".join(lines))

    print(f"Saved {len(pairs)} conversations x {COPIES} copies to chat_data.txt")
    print(f"Total characters: {sum(len(x) for x in lines):,}")


if __name__ == "__main__":
    main()
