#!/usr/bin/env python3
"""A minimal multi-turn web UI. Standard library only — no Flask, no build step.

    python ui.py            # http://127.0.0.1:8000
    python ui.py 8080       # a different port

The point is not the interface, it is that the interface is HONEST about what the pipeline
does. Three things a plain text answer hides, and this shows:

  * CLARIFICATION as buttons, not prose. When a mention matches five firms equally well the
    system stops and asks; rendering that as clickable options is the difference between a
    HITL pause that works and one people learn to ignore.
  * THE PLAN, collapsed. Each answer carries the DAG that produced it — which nodes ran,
    which waited on which. A wrong answer is diagnosable only if you can see that.
  * SESSION CONTINUITY. Every turn goes to the same session id, so follow-ups ("and what
    about its recalls") resolve against real history — which is the whole reason the session
    store exists and the thing a stateless demo page would quietly break.

One request is one question, answered synchronously; a question takes 10-30s because it is
three to five sequential model calls. `ThreadingHTTPServer` keeps concurrent sessions from
blocking each other. This is a demo surface, bound to localhost, with no auth — do not put
it on a network.
"""
from __future__ import annotations
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cli import answer
from triage.serve.session import Session, SESSION_DB_PATH

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Supply Q&amp;A</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fbfbfa;--fg:#1a1a1a;--mut:#6b6b6b;--line:#e3e3e0;--accent:#2b5c8a;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e8e8e6;--mut:#9a9a96;
  --line:#2e2e2c;--accent:#7aa9d4;--card:#1e1e1d}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,
  BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;
  align-items:baseline;gap:12px}
h1{font-size:15px;margin:0;font-weight:600}
#sid{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--mut)}
#reset{margin-left:auto;font-size:12px;color:var(--accent);cursor:pointer;
  background:none;border:none}
main{max-width:820px;margin:0 auto;padding:20px}
.turn{margin-bottom:22px}
.q{font-weight:600;margin-bottom:8px}
.q::before{content:"› ";color:var(--mut)}
.a{white-space:pre-wrap;background:var(--card);border:1px solid var(--line);
  border-radius:8px;padding:12px 14px;overflow-x:auto}
.a table,pre{font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.err{border-color:#c2704a}
.opts{margin-top:10px;display:flex;flex-wrap:wrap;gap:8px}
.opts button{font:inherit;font-size:13px;padding:6px 11px;border:1px solid var(--line);
  background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
.opts button:hover{border-color:var(--accent);color:var(--accent)}
.src{margin-top:10px;font-size:12.5px;color:var(--mut)}
.src code{font-size:12px}
details{margin-top:10px;font-size:12.5px;color:var(--mut)}
details pre{white-space:pre-wrap;margin:8px 0 0;color:var(--mut)}
form{display:flex;gap:8px;margin-top:26px}
input{flex:1;font:inherit;padding:10px 12px;border:1px solid var(--line);
  border-radius:8px;background:var(--card);color:var(--fg)}
button.send{font:inherit;padding:10px 18px;border:1px solid var(--accent);
  background:var(--accent);color:#fff;border-radius:8px;cursor:pointer}
button.send:disabled{opacity:.5;cursor:default}
.pending{color:var(--mut);font-style:italic}
.hint{color:var(--mut);font-size:13px;margin-bottom:20px}
</style></head><body>
<header><h1>Supply Q&amp;A</h1><span id="sid"></span>
  <button id="reset">new conversation</button></header>
<main>
  <p class="hint">FDA drug shortages and recalls, plus the risk factors companies file with
    the SEC. Follow-ups work &mdash; ask about a firm, then say &ldquo;and what about its
    recalls&rdquo;.</p>
  <div id="log"></div>
  <form id="f"><input id="q" autocomplete="off" autofocus
      placeholder="how many shortages does Hospira have"><button class="send">Ask</button></form>
</main>
<script>
let sid = localStorage.getItem("sid") || "";
const log = document.getElementById("log"), f = document.getElementById("f"),
      qi = document.getElementById("q"), btn = f.querySelector("button"),
      sidEl = document.getElementById("sid");
const showSid = () => sidEl.textContent = sid ? "session " + sid : "";
showSid();
document.getElementById("reset").onclick = () => {
  sid = ""; localStorage.removeItem("sid"); log.innerHTML = ""; showSid(); qi.focus();
};
function el(tag, cls, text){ const e=document.createElement(tag);
  if(cls) e.className=cls; if(text!==undefined) e.textContent=text; return e; }

async function ask(question){
  if(!question.trim()) return;
  const turn = el("div","turn");
  turn.append(el("div","q",question));
  const body = el("div","a pending","thinking…");
  turn.append(body); log.append(turn); window.scrollTo(0,document.body.scrollHeight);
  btn.disabled = true; qi.value = "";
  try{
    const r = await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},
      body: JSON.stringify({question, session_id: sid})});
    const d = await r.json();
    if(d.session_id){ sid = d.session_id; localStorage.setItem("sid", sid); showSid(); }
    body.className = "a" + (d.ok ? "" : " err");
    body.textContent = d.answer || "(no answer)";
    if(d.options && d.options.length){
      const box = el("div","opts");
      d.options.forEach(o => { const b = el("button", null, o.name);
        b.onclick = () => ask(o.name); box.append(b); });
      turn.append(box);
    }
    if(d.citations && d.citations.length){
      const s = el("div","src");
      s.innerHTML = "Sources: " + d.citations.map(c =>
        "<code>"+c.chunk_id+"</code> &middot; "+ (c.registrant||c.title||c.doc_id)).join("<br>");
      turn.append(s);
    }
    if(d.plan){
      const det = el("details"); det.append(el("summary",null,"how this was answered"));
      det.append(el("pre",null,d.plan)); turn.append(det);
    }
  }catch(e){
    body.className = "a err"; body.textContent = "Request failed: " + e;
  }
  btn.disabled = false; qi.focus(); window.scrollTo(0,document.body.scrollHeight);
}
f.onsubmit = e => { e.preventDefault(); ask(qi.value); };
</script></body></html>"""


def describe_plan(res: dict) -> str:
    """The DAG, flattened for the disclosure panel. An answer you cannot trace is an answer
    you cannot check."""
    stages = {s["node"]: s for s in res.get("trace", {}).get("stage", [])}
    lines = []
    g = stages.get("gate")
    if g:
        lines.append(f"question understood as: {g.get('question')}")
        if g.get("mentions"):
            lines.append(f"entities mentioned:  {', '.join(g['mentions'])}")
    ln = stages.get("linker")
    if ln:
        for m in ln.get("mentions", []):
            lines.append(f"  {m['surface']} -> {m['best']} ({m['status']}, {m['score']})")
    p = stages.get("planner")
    if p:
        lines.append("plan:")
        for n in p.get("nodes", []):
            dep = f"  after {', '.join(n['depends_on'])}" if n["depends_on"] else ""
            lines.append(f"  [{n['kind']}] {n['id']}{dep}: {n['question']}")
    e = stages.get("executor")
    if e:
        lines.append(f"ran in waves: {[w['ran'] for w in e.get('waves', [])]}")
        if e.get("failures"):
            for nid, fail in e["failures"].items():
                lines.append(f"  {nid} failed: {fail.get('code')} {fail.get('message','')}")
    for nid, plan in res.get("plans") or []:
        lines.append(f"sql[{nid}]: {json.dumps(plan)}")
    s = stages.get("synthesizer")
    if s and s.get("hallucinated_citations"):
        lines.append(f"stripped invented citations: {s['hallucinated_citations']}")
    return "\n".join(lines)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/ask":
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            question = (payload.get("question") or "").strip()
            # An empty session id means "start one"; the client stores what comes back, so
            # a follow-up lands on the same conversation and the gate can see the history.
            session = Session(payload.get("session_id") or None)
            try:
                res = answer(question, session=session)
                out = {
                    "ok": bool(res.get("ok")),
                    "session_id": session.session_id,
                    "answer": res.get("answer") or "",
                    "options": res.get("options") or [],
                    "citations": [{"chunk_id": c["chunk_id"], "registrant": c.get("registrant"),
                                   "title": c.get("title"), "doc_id": c.get("doc_id")}
                                  for c in res.get("citations") or []],
                    "plan": describe_plan(res),
                }
            finally:
                session.close()
        except Exception:
            traceback.print_exc()
            out = {"ok": False, "answer": "Something broke server-side; see the console.",
                   "options": [], "citations": [], "plan": ""}
        self._send(200, json.dumps(out).encode(), "application/json")

    def log_message(self, fmt, *args):
        pass                                    # the pipeline prints enough on its own


class Server(ThreadingHTTPServer):
    # Without this, restarting after Ctrl-C fails with "Address already in use" for a minute
    # while the old socket sits in TIME_WAIT — which during development is every restart.
    allow_reuse_address = True
    daemon_threads = True


def main(argv: list[str]) -> int:
    port = int(argv[1]) if len(argv) > 1 else 8000
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError as e:
        print(f"cannot bind port {port}: {e}\n"
              f"Something else is listening. Try: python ui.py {port + 1}", file=sys.stderr)
        return 1
    print(f"Supply Q&A  ->  http://127.0.0.1:{port}")
    print(f"sessions: {SESSION_DB_PATH}\nCtrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
