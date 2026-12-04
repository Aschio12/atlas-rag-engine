"""The chat inside the iframe. Self-contained, with a nonce for its one script and one style.
Nothing the model writes is ever treated as HTML: every message is set with `textContent`."""

from html import escape

STYLE = """
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;font:14px/1.5 system-ui,sans-serif;
color:#1b1830;background:#f4f3f9}
header{padding:14px 16px;background:#1e1b2e;color:#ece9f8;font-weight:600}
#log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}
.you,.bot{max-width:88%;padding:9px 12px;border-radius:14px;white-space:pre-wrap;
overflow-wrap:anywhere}
.you{align-self:flex-end;background:#5f50c7;color:#fff}
.bot{align-self:flex-start;background:#fff;border:1px solid #e3e0f0}
small{display:block;margin-top:6px;color:#5f5b7a;font-size:12px}
#starters{display:flex;flex-wrap:wrap;gap:6px}
#starters button{border:1px solid #cfcae6;background:#fff;color:#1b1830;border-radius:999px;
padding:6px 11px;cursor:pointer;font:inherit}
form{display:flex;gap:8px;padding:10px;border-top:1px solid #e3e0f0;background:#fff}
input{flex:1;min-width:0;padding:9px 11px;border:1px solid #cfcae6;border-radius:10px;font:inherit}
form button{border:0;border-radius:10px;background:#5f50c7;color:#fff;padding:0 14px;
font:600 14px system-ui,sans-serif;cursor:pointer}
:focus-visible{outline:2px solid #7c6fd6;outline-offset:2px}
"""

SCRIPT = r"""
const log = document.getElementById("log");
const form = document.getElementById("ask");
const input = document.getElementById("question");
const starters = document.getElementById("starters");
let history = [];
let busy = false;

function add(role, text, sources) {
  const bubble = document.createElement("div");
  bubble.className = role;
  bubble.textContent = text;
  if (sources && sources.length) {
    const note = document.createElement("small");
    note.textContent = "Sources: " + sources
      .map((s) => s.title + (s.page ? ", p. " + s.page : ""))
      .join("; ");
    bubble.appendChild(note);
  }
  log.appendChild(bubble);
  bubble.scrollIntoView({ block: "end" });
  return bubble;
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true;
  if (starters) starters.hidden = true;
  add("you", question);
  const waiting = add("bot", "…");
  try {
    const response = await fetch(location.pathname.replace(/\/$/, "") + "/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, history }),
    });
    const data = await response.json();
    waiting.remove();
    if (!response.ok) {
      add("bot", response.status === 429
        ? "Too many messages. Please try again in a moment."
        : "Sorry, I can't answer right now.");
      return;
    }
    add("bot", data.answer.replace(/\s*\[S\d+\]/g, ""), data.citations);
    history = history.concat(
      { role: "user", content: question.slice(0, 2000) },
      { role: "assistant", content: data.answer.slice(0, 2000) },
    ).slice(-6);
  } catch (error) {
    waiting.remove();
    add("bot", "Sorry, I can't reach the server.");
  } finally {
    busy = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value;
  input.value = "";
  ask(question);
});
if (starters) {
  for (const button of starters.querySelectorAll("button")) {
    button.addEventListener("click", () => ask(button.textContent));
  }
}
"""


def render(title: str, suggestions: list[str], nonce: str) -> str:
    chips = "".join(f'<button type="button">{escape(s)}</button>' for s in suggestions[:4])
    starters = f'<div id="starters">{chips}</div>' if chips else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)}</title><style nonce="{nonce}">{STYLE}</style></head><body>'
        f"<header>{escape(title)}</header>"
        f'<main id="log" role="log" aria-live="polite">{starters}</main>'
        '<form id="ask"><input id="question" aria-label="Your question" maxlength="1000" '
        'placeholder="Ask a question…" autocomplete="off"><button>Send</button></form>'
        f'<script nonce="{nonce}">{SCRIPT}</script></body></html>'
    )


def content_security_policy(nonce: str, origins: list[str]) -> str:
    """`frame-ancestors` is what enforces the allow-list: the browser refuses to show the chat
    inside a page from any other origin."""
    return (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; "
        f"frame-ancestors {' '.join(origins) or chr(39) + 'none' + chr(39)}"
    )
