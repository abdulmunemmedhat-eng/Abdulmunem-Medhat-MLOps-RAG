"""End-to-end test of the LLM layer against a local stub server.

No account, no key, no network: a tiny HTTP server speaks the OpenAI chat
completions protocol, so the request shape, the reply parsing, the citation
check and the fallbacks are all exercised for real.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STATE = {"requests": []}


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        user = body["messages"][-1]["content"]
        STATE["requests"].append(body)
        first = re.search(r"\[1\] section: (.+?) \| page: (\d+)", user)
        section, page = (first.group(1), first.group(2)) if first else ("unknown", "1")
        if "STUB_NOTFOUND" in user:
            reply = "NOT_FOUND"
        elif "STUB_BADPAGE" in user:
            reply = f"The answer is 42. [SOURCE: {section} | page 99]"
        else:
            reply = f"Stub answer from the first passage. [SOURCE: {section} | page {page}]"
        payload = {"choices": [{"message": {"role": "assistant", "content": reply}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_case(rag, question, label):
    res = rag.answer(question)
    print(f"{label}: mode={res['mode']} refused={res['refused']} page={res['page']} "
          f"err={res.get('llm_error','')[:60]}")
    print(f"   answer: {res['answer'].replace(chr(10), ' | ')[:140]}")
    return res


def main() -> int:
    server = HTTPServer(("127.0.0.1", 0), Stub)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{port}/v1/chat/completions"
    os.environ["LLM_MODEL"] = "stub-model"
    os.environ["LLM_API_KEY"] = "stub-key"

    from src import llm
    from src.rag import Rag

    print("provider:", llm.available())
    rag = Rag(use_dense=True)
    ok = True

    r1 = run_case(rag, "مين مؤسسة المجتمع؟", "normal")
    ok = ok and r1["mode"] == "llm" and r1["page"] is not None and not r1["refused"]
    ok = ok and len(STATE["requests"]) == 1 and STATE["requests"][0]["model"] == "stub-model"

    r2 = run_case(rag, "STUB_NOTFOUND كام سعر كورس مش موجود؟", "not-found")
    ok = ok and r2["mode"] == "llm" and r2["refused"]

    r3 = run_case(rag, "STUB_BADPAGE مين مؤسسة المجتمع؟", "bad-citation")
    ok = ok and r3["mode"] == "extractive_fallback" and "citation" in r3.get("llm_error", "")

    server.shutdown()
    os.environ["LLM_BASE_URL"] = "http://127.0.0.1:9/v1/chat/completions"
    r4 = run_case(rag, "مين مؤسسة المجتمع؟", "endpoint-down")
    ok = ok and r4["mode"] == "extractive_fallback" and bool(r4.get("llm_error"))

    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        os.environ.pop(var, None)

    # SovereignEG: the key alone must be enough, and the base URL gets
    # /chat/completions appended
    os.environ["SOVEREIGNEG_API_KEY"] = "sk-stub"
    cfg_s = llm.config()
    print("sovereigneg config:", cfg_s["provider"], cfg_s["url"], cfg_s["model"])
    ok = ok and cfg_s["provider"] == "sovereigneg"
    ok = ok and cfg_s["url"] == "https://backend.sovereigneg.com/v1/chat/completions"
    ok = ok and cfg_s["model"] == "SovereignEG/Qwen3.8-27B-FP8"
    server2 = HTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server2.serve_forever, daemon=True).start()
    os.environ["SOVEREIGNEG_BASE_URL"] = f"http://127.0.0.1:{server2.server_address[1]}/v1"
    os.environ["SOVEREIGNEG_MODEL"] = "stub-model"
    r5 = run_case(rag, "مين مؤسسة المجتمع؟", "sovereigneg-path")
    ok = ok and r5["mode"] == "llm" and r5.get("provider") == "sovereigneg"
    server2.shutdown()
    for var in ("SOVEREIGNEG_API_KEY", "SOVEREIGNEG_BASE_URL", "SOVEREIGNEG_MODEL"):
        os.environ.pop(var, None)
    os.environ["GEMINI_API_KEY"] = "stub"
    cfg = llm.config()
    print("gemini config:", cfg["provider"], cfg["url"])
    ok = ok and cfg["provider"] == "gemini" and "generateContent" in cfg["url"]
    os.environ.pop("GEMINI_API_KEY", None)
    print("no key ->", llm.available())
    ok = ok and llm.available() is None

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
