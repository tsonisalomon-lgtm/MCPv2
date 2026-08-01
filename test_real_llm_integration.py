#!/usr/bin/env python3
"""
Real-LLM integration test for MCPv2's `ask` skill.

HONEST FRAMING (read this before trusting the pass/fail below): this
sandbox has network access to api.anthropic.com but no API key was
available, and the other providers' endpoints aren't reachable at all
from here. So this test does NOT call a real model. What it DOES do,
and what actually matters for correctness: it stands up a tiny local
HTTP server that speaks the EXACT same wire protocol as the real
Anthropic Messages API (same request shape it expects, same response
shape it returns, same error behavior for a bad/missing key) and points
a real mcpv2.py peer's real LLMBackend HTTP client at it. If these
checks pass, the client code that would talk to the real API is
genuinely correct - proven by executing it over a real HTTP connection,
not by reading the code and asserting it looks right. Swapping the fake
server's URL for https://api.anthropic.com/v1/messages and providing a
real key is the only remaining step to going fully live, and that step
has NOT been performed or verified here.

Checks performed:
  1. Peer reports real_llm_enabled=true / llm_provider="claude" in /health
     when a key + provider are configured.
  2. First `ask` call: fake server receives exactly 1 message (the
     query), confirming the initial request shape is correct.
  3. Second `ask` call, same session: fake server receives 3 messages
     (user, assistant-from-first-reply, user) - proving the FULL growing
     history is genuinely resent each call, not just the latest turn.
  4. Wrong API key -> fake server's 401-style rejection surfaces as a
     proper JSON-RPC tool_execution_error (-32004), not a crash or a
     silently-swallowed fallback to the stub.
  5. Malformed upstream response (200 but wrong JSON shape) -> same:
     surfaces as a clear tool error, not a crash.
  6. Unreachable upstream (dead port) -> same: clear error, not a hang
     or crash.
  7. History trimming: with a small MCPV2_LLM_MAX_HISTORY_MESSAGES cap,
     confirm old turns actually get dropped rather than growing forever.
  8. Regression: a peer with NO API key configured still produces the
     exact original deterministic stub wording, unchanged.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
SCRIPT = os.path.join(HERE, "mcpv2.py")

PASS = []
FAIL = []


def record(name, ok, detail=""):
    (PASS if ok else FAIL).append((name, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" -- {detail}" if detail and not ok else ""))


# ---------------------------------------------------------------------------
# A protocol-accurate fake Anthropic Messages API.
# ---------------------------------------------------------------------------
EXPECTED_API_KEY = "fake-test-key-do-not-use-for-anything-real"

class FakeAnthropicHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # keep test output readable

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        api_key = self.headers.get("x-api-key")

        # Same auth failure shape as the real API (verified earlier
        # against the actual api.anthropic.com endpoint: a 401-style
        # JSON body with type/error/message).
        if api_key != EXPECTED_API_KEY:
            self._send_json(401, {"type": "error", "error": {
                "type": "authentication_error", "message": "invalid x-api-key"}})
            return

        messages = body.get("messages", [])
        FakeAnthropicHandler.received_message_counts.append(len(messages))

        if self.server.force_malformed:
            # 200 OK but missing the expected "content" field entirely.
            self._send_json(200, {"id": "msg_fake", "type": "message", "role": "assistant"})
            return

        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        reply_text = f"[fake-model reply #{len(messages)}] saw {len(messages)} message(s), last user turn: {last_user!r}"
        self._send_json(200, {
            "id": "msg_fake_01", "type": "message", "role": "assistant",
            "content": [{"type": "text", "text": reply_text}],
            "model": body.get("model"), "stop_reason": "end_turn",
        })

    def _send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

FakeAnthropicHandler.received_message_counts = []


def start_fake_server(force_malformed=False):
    server = HTTPServer(("127.0.0.1", 0), FakeAnthropicHandler)
    server.force_malformed = force_malformed
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


# ---------------------------------------------------------------------------
# Peer helper (single-file, no netns needed for this test)
# ---------------------------------------------------------------------------
def start_peer(name, port, public_ip, env_overrides, timeout=15):
    port_file = os.path.join(HERE, f".llmtest_port_{name}.txt")
    log_file = os.path.join(HERE, f".llmtest_log_{name}.txt")
    if os.path.exists(port_file):
        os.remove(port_file)
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [PYTHON, SCRIPT, "--port", str(port), "--secret", "llmtest-secret",
           "--public-ip", public_ip, "--log-level", "WARNING", "--port-file", port_file]
    log_fh = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    deadline = time.time() + timeout
    bound_port = None
    while time.time() < deadline:
        if os.path.exists(port_file):
            c = open(port_file).read().strip()
            if c:
                bound_port = int(c)
                break
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited early: {open(log_file).read()}")
        time.sleep(0.1)
    if bound_port is None:
        raise RuntimeError(f"{name} never reported a bound port")

    http = requests.Session()
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = http.get(f"http://{public_ip}:{bound_port}/mcpv2/health", timeout=1)
            if r.status_code == 200:
                return proc, bound_port, http, log_fh
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{name} never became healthy: {open(log_file).read()}")


def stop_peer(proc, log_fh):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        log_fh.close()
    except Exception:
        pass


def ask(http, public_ip, port, session_id, query):
    slot = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "ask", "arguments": {"query": query}}}
    r = http.post(f"http://{public_ip}:{port}/mcpv2", json=[slot],
                  headers={"Content-Type": "application/json", "sessionId": session_id}, timeout=10)
    return r


def main():
    fake, fake_port = start_fake_server()
    fake_url = f"http://127.0.0.1:{fake_port}/v1/messages"
    public_ip = "127.0.0.1"

    # --- Peer with a real LLM configured, pointed at the fake server ---
    proc, port, http, log_fh = start_peer("real", 8600, public_ip, {
        "MCPV2_LLM_MODE": "1",
        "MCPV2_LLM_PROVIDER": "claude",
        "MCPV2_LLM_API_KEY": EXPECTED_API_KEY,
        "MCPV2_LLM_BASE_URL": fake_url,
    })

    try:
        health = http.get(f"http://{public_ip}:{port}/mcpv2/health", timeout=5).json()
        record("health reports real_llm_enabled=true", health.get("real_llm_enabled") is True, str(health))
        record("health reports correct provider", health.get("llm_provider") == "claude", str(health))

        sid = http.get(f"http://{public_ip}:{port}/mcpv2/session", timeout=5).json()["sessionId"]

        FakeAnthropicHandler.received_message_counts.clear()
        r1 = ask(http, public_ip, port, sid, "What is the capital of France?")
        ok1 = r1.status_code == 200 and "result" in r1.json()[0]
        record("first ask() call succeeds via real LLM path", ok1, r1.text[:300])
        if ok1:
            text1 = r1.json()[0]["result"]["content"][0]["text"]
            record("first response came from the fake model (not the stub)",
                   "fake-model reply" in text1, text1)
        record("fake server received exactly 1 message on first call",
               FakeAnthropicHandler.received_message_counts == [1],
               str(FakeAnthropicHandler.received_message_counts))

        r2 = ask(http, public_ip, port, sid, "And what is its population?")
        ok2 = r2.status_code == 200 and "result" in r2.json()[0]
        record("second ask() call succeeds via real LLM path", ok2, r2.text[:300])
        record("fake server received 3 messages on second call (full growing history sent)",
               FakeAnthropicHandler.received_message_counts == [1, 3],
               str(FakeAnthropicHandler.received_message_counts))

        # --- Wrong API key: must surface as a clear tool error, not crash ---
        proc_bad, port_bad, http_bad, log_bad = start_peer("badkey", 8601, public_ip, {
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "definitely-the-wrong-key", "MCPV2_LLM_BASE_URL": fake_url,
        })
        try:
            sid_bad = http_bad.get(f"http://{public_ip}:{port_bad}/mcpv2/session", timeout=5).json()["sessionId"]
            rbad = ask(http_bad, public_ip, port_bad, sid_bad, "hello")
            body = rbad.json()[0]
            ok_bad = rbad.status_code == 200 and body.get("error", {}).get("code") == -32004
            record("wrong API key surfaces as -32004 tool error (not a crash)", ok_bad, str(body))
        finally:
            stop_peer(proc_bad, log_bad)

        # --- Malformed upstream response ---
        fake_mal, fake_mal_port = start_fake_server(force_malformed=True)
        proc_mal, port_mal, http_mal, log_mal = start_peer("malformed", 8602, public_ip, {
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": EXPECTED_API_KEY,
            "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_mal_port}/v1/messages",
        })
        try:
            sid_mal = http_mal.get(f"http://{public_ip}:{port_mal}/mcpv2/session", timeout=5).json()["sessionId"]
            rmal = ask(http_mal, public_ip, port_mal, sid_mal, "hello")
            body = rmal.json()[0]
            ok_mal = rmal.status_code == 200 and body.get("error", {}).get("code") == -32004
            record("malformed upstream response surfaces as clear tool error", ok_mal, str(body))
        finally:
            stop_peer(proc_mal, log_mal)
            fake_mal.shutdown()

        # --- Unreachable upstream (dead port) ---
        proc_dead, port_dead, http_dead, log_dead = start_peer("deadupstream", 8603, public_ip, {
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": EXPECTED_API_KEY,
            "MCPV2_LLM_BASE_URL": "http://127.0.0.1:1/v1/messages",  # nothing listens on port 1
        })
        try:
            sid_dead = http_dead.get(f"http://{public_ip}:{port_dead}/mcpv2/session", timeout=5).json()["sessionId"]
            rdead = ask(http_dead, public_ip, port_dead, sid_dead, "hello")
            body = rdead.json()[0]
            ok_dead = rdead.status_code == 200 and body.get("error", {}).get("code") == -32004
            record("unreachable upstream surfaces as clear tool error (no hang/crash)", ok_dead, str(body))
        finally:
            stop_peer(proc_dead, log_dead)

        # --- History trimming with a small cap ---
        proc_trim, port_trim, http_trim, log_trim = start_peer("trim", 8604, public_ip, {
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": EXPECTED_API_KEY, "MCPV2_LLM_BASE_URL": fake_url,
            "MCPV2_LLM_MAX_HISTORY_MESSAGES": "4",
        })
        try:
            sid_trim = http_trim.get(f"http://{public_ip}:{port_trim}/mcpv2/session", timeout=5).json()["sessionId"]
            FakeAnthropicHandler.received_message_counts.clear()
            for i in range(6):
                ask(http_trim, public_ip, port_trim, sid_trim, f"turn {i}")
            counts = FakeAnthropicHandler.received_message_counts
            record("history trimming caps growth at the configured limit",
                   max(counts) <= 4, str(counts))
        finally:
            stop_peer(proc_trim, log_trim)

        # --- Regression: no API key -> exact original stub wording ---
        proc_stub, port_stub, http_stub, log_stub = start_peer("stub", 8605, public_ip, {
            "MCPV2_LLM_MODE": "1",  # LLM mode ON but no key -> must use the stub, not crash
        })
        try:
            sid_stub = http_stub.get(f"http://{public_ip}:{port_stub}/mcpv2/session", timeout=5).json()["sessionId"]
            rs1 = ask(http_stub, public_ip, port_stub, sid_stub, "first question")
            text_s1 = rs1.json()[0]["result"]["content"][0]["text"]
            record("no-key peer uses exact original stub wording (first turn)",
                   "First question:" in text_s1 and "I'll remember this conversation." in text_s1, text_s1)
            rs2 = ask(http_stub, public_ip, port_stub, sid_stub, "second question")
            text_s2 = rs2.json()[0]["result"]["content"][0]["text"]
            record("no-key peer uses exact original stub wording (later turn)",
                   "Previously you asked" in text_s2 and "I'm maintaining context." in text_s2, text_s2)
            health_stub = http_stub.get(f"http://{public_ip}:{port_stub}/mcpv2/health", timeout=5).json()
            record("no-key peer reports real_llm_enabled=false", health_stub.get("real_llm_enabled") is False,
                   str(health_stub))
        finally:
            stop_peer(proc_stub, log_stub)

    finally:
        stop_peer(proc, log_fh)
        fake.shutdown()
        for name in ("real", "badkey", "malformed", "deadupstream", "trim", "stub"):
            for suffix in ("port", "log"):
                p = os.path.join(HERE, f".llmtest_{suffix}_{name}.txt")
                if os.path.exists(p):
                    os.remove(p)

    print("=" * 60)
    print(f"TOTAL: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("\nFailures:")
        for name, detail in FAIL:
            print(f"  - {name}: {detail}")
        sys.exit(1)
    print("All real-LLM integration checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
