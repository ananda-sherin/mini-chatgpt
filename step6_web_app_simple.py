"""
STEP 6 (simple version) - A ChatGPT-style web page

"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from minigpt import ask, load_model

HOST = "127.0.0.1"   # use "0.0.0.0" to let other computers on the same Wi-Fi open it
PORT = 8000

model, tokenizer = load_model("minigpt.pt")

# The web page: HTML (structure), CSS (looks) and JavaScript (sends your message)
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MiniGPT</title>
<style>
  body { margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #f6f5f0; color: #13203a; }
  header { background: #13203a; color: #f6f5f0; padding: 16px 24px; }
  header h1 { margin: 0; font-size: 22px; }
  header p { margin: 4px 0 0; font-size: 14px; color: #c5d1e0; }
  #chat { max-width: 760px; margin: 0 auto; padding: 20px 16px 140px; }
  .msg { padding: 12px 16px; border-radius: 14px; margin: 10px 0; max-width: 80%; line-height: 1.45; white-space: pre-wrap; }
  .user { background: #136f7e; color: #fff; margin-left: auto; }
  .bot { background: #fff; border: 1px solid #d3dce5; }
  .examples { display: flex; flex-wrap: wrap; gap: 8px; }
  .examples button { background: #e6ecf2; border: none; border-radius: 16px; padding: 8px 14px; cursor: pointer; }
  form { position: fixed; bottom: 0; left: 0; right: 0; background: #f6f5f0; padding: 16px; border-top: 1px solid #d3dce5; }
  .row { max-width: 760px; margin: 0 auto; display: flex; gap: 8px; }
  input { flex: 1; font-size: 16px; padding: 12px 14px; border: 1px solid #b9c6d3; border-radius: 10px; }
  form button { background: #f2a541; border: none; border-radius: 10px; padding: 0 22px; font-size: 16px; font-weight: 600; cursor: pointer; }
</style>
</head>
<body>
<header>
  <h1>🤖 MiniGPT</h1>
  <p>A small ChatGPT built and trained from scratch by CSE students.</p>
</header>
<div id="chat">
  <div class="examples">
    <button>hello</button><button>what is python</button>
    <button>what is a stack</button><button>what is deadlock</button>
  </div>
</div>
<form id="form">
  <div class="row">
    <input id="box" placeholder="Ask MiniGPT something..." autocomplete="off" autofocus>
    <button type="submit">Send</button>
  </div>
</form>
<script>
  const chat = document.getElementById("chat");
  const box = document.getElementById("box");

  function addMessage(text, who) {
    const div = document.createElement("div");
    div.className = "msg " + who;
    div.textContent = text;          // textContent keeps the page safe from odd input
    chat.appendChild(div);
    window.scrollTo(0, document.body.scrollHeight);
    return div;
  }

  async function send(text) {
    if (!text.trim()) return;
    addMessage(text, "user");
    const thinking = addMessage("...", "bot");
    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text })
      });
      const data = await res.json();
      thinking.textContent = data.reply || "(no answer)";
    } catch (err) {
      thinking.textContent = "Could not reach the server. Is the Python program still running?";
    }
  }

  document.getElementById("form").addEventListener("submit", (e) => {
    e.preventDefault();
    send(box.value);
    box.value = "";
  });
  document.querySelectorAll(".examples button").forEach(b =>
    b.addEventListener("click", () => send(b.textContent)));
</script>
</body>
</html>
"""


class ChatHandler(BaseHTTPRequestHandler):
    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """The browser asks for the page: send the HTML."""
        self.send_body(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))

    def do_POST(self):
        """The page sends a question: answer it with the model."""
        if self.path != "/chat":
            self.send_body(404, "text/plain", b"Not found")
            return
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        answer = ask(model, tokenizer, data.get("message", ""))
        reply = json.dumps({"reply": answer}).encode("utf-8")
        self.send_body(200, "application/json", reply)

    def log_message(self, *args):
        pass  # keep the terminal quiet


if __name__ == "__main__":
    server = HTTPServer((HOST, PORT), ChatHandler)
    print(f"MiniGPT web app is running. Open http://127.0.0.1:{PORT} in your browser.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
