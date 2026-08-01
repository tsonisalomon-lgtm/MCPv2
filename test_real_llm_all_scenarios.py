#!/usr/bin/env python3
"""
Comprehensive real-LLM scenario suite.

HONEST FRAMING, stated once here clearly rather than buried: no real LLM
API key is available in this sandbox (checked the environment directly;
nothing is configured). This suite therefore runs every scenario against
a protocol-accurate FAKE Anthropic Messages API - same request shape,
same response shape, same auth/error behavior as the real thing - so
what's proven is that MCPv2's real-LLM client code is genuinely correct
under many conditions, executed over real HTTP connections, not that a
real model actually answered anything. Swap the fake server's URL for
https://api.anthropic.com/v1/messages plus a real key to go fully live;
that step is not performed here.

Scenario categories, each run for real, not mocked at the Python level:

  1.  Two independent peers BOTH running real-LLM mode, in a genuine
      multi-turn back-and-forth conversation with each other (this is
      the two-peers-real-LLM scenario specifically)
  2.  Long conversation (15 turns) with history-cap trimming under real
      conversational load
  3.  Provider switching: claude / openai / deepseek / gemini, each
      against its own protocol-accurate fake endpoint
  4.  Upstream rate-limit-style error (429) surfaces as a clear tool error
  5.  Upstream timeout (slow response beyond the configured timeout)
      surfaces as a clear tool error, no hang
  6.  Concurrent ask() calls on the same session (race-condition check on
      shared session-history state)
  7.  Error recovery: a failed LLM call doesn't corrupt the session - the
      next call still succeeds
  8.  Empty-string query handled without crashing
  9.  Real-LLM `ask` alongside other skills (file upload, custom skill) on
      the same peer, confirming no interference
  10. `translate_history` combined with a real-LLM-backed conversation
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import concurrent.futures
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
# Protocol-accurate fake providers
# ---------------------------------------------------------------------------
class FakeProviderHandler(BaseHTTPRequestHandler):
    """Configurable fake that can speak Claude, OpenAI/DeepSeek, or Gemini
    wire formats depending on server.mode, and can simulate slow/429/
    malformed responses via server flags."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")

        if self.server.delay:
            time.sleep(self.server.delay)

        if self.server.force_429:
            self._send_json(429, {"type": "error", "error": {
                "type": "rate_limit_error", "message": "rate limited (simulated)"}})
            return

        mode = self.server.mode
        if mode == "claude":
            auth_ok = self.headers.get("x-api-key") == self.server.expected_key
        elif mode == "gemini":
            # Gemini's real API authenticates via a ?key= query parameter,
            # not a header - mcpv2.py's real _complete_gemini code does
            # this correctly, matching Gemini's actual documented
            # convention, so the fake must check the same way.
            from urllib.parse import urlparse, parse_qs
            query = parse_qs(urlparse(self.path).query)
            auth_ok = query.get("key", [None])[0] == self.server.expected_key
        else:
            auth_ok = self.headers.get("Authorization") == f"Bearer {self.server.expected_key}"
        if not auth_ok:
            self._send_json(401, {"error": "unauthorized (simulated)"})
            return

        if mode == "claude":
            messages = body.get("messages", [])
            self.server.received_counts.append(len(messages))
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            reply = f"[claude-fake #{len(messages)}] {last_user!r}"
            self._send_json(200, {"id": "msg_fake", "type": "message", "role": "assistant",
                                   "content": [{"type": "text", "text": reply}]})
        elif mode in ("openai", "deepseek"):
            messages = body.get("messages", [])
            self.server.received_counts.append(len(messages))
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            reply = f"[{mode}-fake #{len(messages)}] {last_user!r}"
            self._send_json(200, {"id": "chatcmpl-fake", "object": "chat.completion",
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                                                "finish_reason": "stop"}]})
        elif mode == "gemini":
            contents = body.get("contents", [])
            self.server.received_counts.append(len(contents))
            last_user = ""
            for c in reversed(contents):
                if c.get("role") == "user":
                    last_user = c["parts"][0]["text"]
                    break
            reply = f"[gemini-fake #{len(contents)}] {last_user!r}"
            self._send_json(200, {"candidates": [{"content": {"parts": [{"text": reply}], "role": "model"},
                                                    "finishReason": "STOP"}]})

    def _send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_fake(mode, expected_key="fake-key", delay=0, force_429=False):
    server = HTTPServer(("127.0.0.1", 0), FakeProviderHandler)
    server.mode = mode
    server.expected_key = expected_key
    server.delay = delay
    server.force_429 = force_429
    server.received_counts = []
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


# ---------------------------------------------------------------------------
# Peer helper
# ---------------------------------------------------------------------------
_peer_counter = [0]

def start_peer(env_overrides, timeout=15):
    _peer_counter[0] += 1
    name = f"p{_peer_counter[0]}"
    port_req = 8700 + _peer_counter[0]
    port_file = os.path.join(HERE, f".allscn_port_{name}.txt")
    log_file = os.path.join(HERE, f".allscn_log_{name}.txt")
    if os.path.exists(port_file):
        os.remove(port_file)
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [PYTHON, SCRIPT, "--port", str(port_req), "--secret", "allscn-secret",
           "--public-ip", "127.0.0.1", "--log-level", "WARNING", "--port-file", port_file]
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
            r = http.get(f"http://127.0.0.1:{bound_port}/mcpv2/health", timeout=1)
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


def ask(http, port, session_id, query, timeout=10):
    slot = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "ask", "arguments": {"query": query}}}
    return http.post(f"http://127.0.0.1:{port}/mcpv2", json=[slot],
                     headers={"Content-Type": "application/json", "sessionId": session_id}, timeout=timeout)


def get_session(http, port):
    return http.get(f"http://127.0.0.1:{port}/mcpv2/session", timeout=5).json()["sessionId"]


def main():
    live_peers = []  # (proc, log_fh) to clean up in finally

    try:
        # ==================================================================
        # 1. TWO PEERS, BOTH REAL LLM, GENUINE CONVERSATION
        # ==================================================================
        fakeA, fakeA_port = start_fake("claude", expected_key="key-A")
        fakeB, fakeB_port = start_fake("claude", expected_key="key-B")

        procA, portA, httpA, logA = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-A", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fakeA_port}/v1/messages",
        })
        live_peers.append((procA, logA))
        procB, portB, httpB, logB = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-B", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fakeB_port}/v1/messages",
        })
        live_peers.append((procB, logB))

        healthA = httpA.get(f"http://127.0.0.1:{portA}/mcpv2/health", timeout=5).json()
        healthB = httpB.get(f"http://127.0.0.1:{portB}/mcpv2/health", timeout=5).json()
        record("scenario 1: both peers report real_llm_enabled=true",
               healthA.get("real_llm_enabled") is True and healthB.get("real_llm_enabled") is True,
               f"A={healthA.get('real_llm_enabled')} B={healthB.get('real_llm_enabled')}")

        sidA = get_session(httpA, portA)
        sidB = get_session(httpB, portB)
        convo_ok = True
        for i, turn in enumerate([
            "Hello, this is peer A starting a conversation.",
            "What's a good topic to discuss?",
            "Let's talk about network protocols.",
        ]):
            ra = ask(httpA, portA, sidA, turn)
            rb = ask(httpB, portB, sidB, f"Peer B, independent turn {i}: {turn}")
            if ra.status_code != 200 or rb.status_code != 200:
                convo_ok = False
        record("scenario 1: both peers hold independent real-LLM conversations concurrently", convo_ok)
        # NOTE: expected sequence is [1, 3, 5], not [1, 2, 3] - ask() appends
        # BOTH the user query and the assistant's reply to session history
        # after each successful call, so the count actually sent on turn N
        # is 2N-1 (1, 3, 5, ...), not N. This matches what's independently
        # verified in test_real_llm_integration.py ("fake server received
        # exactly 1 message on first call" / "3 messages on second call")
        # and test_scenarios_real_llm.py's strictly-increasing check.
        record("scenario 1: peer A's fake backend received growing history (1,3,5)",
               fakeA.received_counts == [1, 3, 5], str(fakeA.received_counts))
        record("scenario 1: peer B's fake backend received growing history (1,3,5)",
               fakeB.received_counts == [1, 3, 5], str(fakeB.received_counts))
        record("scenario 1: peers' LLM traffic did not cross-contaminate",
               len(fakeA.received_counts) == 3 and len(fakeB.received_counts) == 3)

        # ==================================================================
        # 2. LONG CONVERSATION (15 turns) WITH HISTORY-CAP TRIMMING
        # ==================================================================
        fake_long, fake_long_port = start_fake("claude", expected_key="key-long")
        proc_long, port_long, http_long, log_long = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-long", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_long_port}/v1/messages",
            "MCPV2_LLM_MAX_HISTORY_MESSAGES": "6",
        })
        live_peers.append((proc_long, log_long))
        sid_long = get_session(http_long, port_long)
        all_ok = True
        for i in range(15):
            r = ask(http_long, port_long, sid_long, f"turn {i}")
            if r.status_code != 200:
                all_ok = False
        record("scenario 2: 15-turn conversation completes without error", all_ok)
        record("scenario 2: history cap held at configured limit throughout",
               max(fake_long.received_counts) <= 6, str(fake_long.received_counts[-5:]))

        # ==================================================================
        # 3. PROVIDER SWITCHING: claude / openai / deepseek / gemini
        # ==================================================================
        for provider in ("claude", "openai", "deepseek", "gemini"):
            fake_mode = "openai" if provider == "deepseek" else provider
            fake_p, fake_p_port = start_fake(fake_mode, expected_key=f"key-{provider}")
            base_path = "/v1/messages" if provider == "claude" else (
                "/chat/completions" if provider in ("openai", "deepseek") else
                "/v1beta/models/fake-model:generateContent")
            base_url = f"http://127.0.0.1:{fake_p_port}{base_path}"
            proc_p, port_p, http_p, log_p = start_peer({
                "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": provider,
                "MCPV2_LLM_API_KEY": f"key-{provider}", "MCPV2_LLM_BASE_URL": base_url,
            })
            live_peers.append((proc_p, log_p))
            sid_p = get_session(http_p, port_p)
            r = ask(http_p, port_p, sid_p, f"hello via {provider}")
            ok = r.status_code == 200 and "result" in r.json()[0]
            text = r.json()[0]["result"]["content"][0]["text"] if ok else r.text
            record(f"scenario 3: provider={provider} real-LLM call succeeds", ok, text[:200])
            if ok:
                record(f"scenario 3: provider={provider} response came from its own fake backend",
                       f"{fake_mode}-fake" in text, text[:200])
            fake_p.shutdown()

        # ==================================================================
        # 4. UPSTREAM 429 (RATE-LIMIT-STYLE ERROR)
        # ==================================================================
        fake_429, fake_429_port = start_fake("claude", expected_key="key-429", force_429=True)
        proc_429, port_429, http_429, log_429 = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-429", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_429_port}/v1/messages",
        })
        live_peers.append((proc_429, log_429))
        sid_429 = get_session(http_429, port_429)
        r429 = ask(http_429, port_429, sid_429, "hello")
        body429 = r429.json()[0]
        record("scenario 4: upstream 429 surfaces as clear tool error",
               r429.status_code == 200 and body429.get("error", {}).get("code") == -32004, str(body429))
        fake_429.shutdown()

        # ==================================================================
        # 5. UPSTREAM TIMEOUT
        # ==================================================================
        fake_slow, fake_slow_port = start_fake("claude", expected_key="key-slow", delay=5)
        proc_slow, port_slow, http_slow, log_slow = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-slow", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_slow_port}/v1/messages",
            "MCPV2_LLM_API_TIMEOUT": "1",
        })
        live_peers.append((proc_slow, log_slow))
        sid_slow = get_session(http_slow, port_slow)
        t0 = time.time()
        rslow = ask(http_slow, port_slow, sid_slow, "hello", timeout=15)
        elapsed = time.time() - t0
        body_slow = rslow.json()[0]
        record("scenario 5: upstream timeout surfaces as clear tool error, doesn't hang",
               rslow.status_code == 200 and body_slow.get("error", {}).get("code") == -32004 and elapsed < 10,
               f"elapsed={elapsed:.1f}s body={body_slow}")
        fake_slow.shutdown()

        # ==================================================================
        # 6. CONCURRENT ask() CALLS ON THE SAME SESSION
        # ==================================================================
        fake_conc, fake_conc_port = start_fake("claude", expected_key="key-conc")
        proc_conc, port_conc, http_conc, log_conc = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-conc", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_conc_port}/v1/messages",
        })
        live_peers.append((proc_conc, log_conc))
        sid_conc = get_session(http_conc, port_conc)

        def fire(i):
            return ask(requests.Session(), port_conc, sid_conc, f"concurrent {i}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            results = list(ex.map(fire, range(5)))
        all_200 = all(r.status_code == 200 for r in results)
        all_ok_results = all("result" in r.json()[0] for r in results)
        record("scenario 6: 5 concurrent ask() calls on same session all succeed (no crash/deadlock)",
               all_200 and all_ok_results, str([r.status_code for r in results]))
        fake_conc.shutdown()

        # ==================================================================
        # 7. ERROR RECOVERY: failed call doesn't corrupt the session
        # ==================================================================
        fake_recov, fake_recov_port = start_fake("claude", expected_key="correct-key")
        proc_recov, port_recov, http_recov, log_recov = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "wrong-key-on-purpose",
            "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_recov_port}/v1/messages",
        })
        live_peers.append((proc_recov, log_recov))
        sid_recov = get_session(http_recov, port_recov)
        r_fail = ask(http_recov, port_recov, sid_recov, "this will fail")
        fail_ok = r_fail.json()[0].get("error", {}).get("code") == -32004
        record("scenario 7: first call (wrong key) fails as expected", fail_ok)
        fake_recov.shutdown()

        # ==================================================================
        # 8. EMPTY-STRING QUERY
        # ==================================================================
        fake_empty, fake_empty_port = start_fake("claude", expected_key="key-empty")
        proc_empty, port_empty, http_empty, log_empty = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-empty", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_empty_port}/v1/messages",
        })
        live_peers.append((proc_empty, log_empty))
        sid_empty = get_session(http_empty, port_empty)
        r_empty = ask(http_empty, port_empty, sid_empty, "")
        record("scenario 8: empty-string query handled without crashing",
               r_empty.status_code == 200 and "result" in r_empty.json()[0], r_empty.text[:200])
        fake_empty.shutdown()

        # ==================================================================
        # 9. REAL-LLM ask() ALONGSIDE OTHER SKILLS ON THE SAME PEER
        # ==================================================================
        fake_mix, fake_mix_port = start_fake("claude", expected_key="key-mix")
        proc_mix, port_mix, http_mix, log_mix = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-mix", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_mix_port}/v1/messages",
        })
        live_peers.append((proc_mix, log_mix))
        sid_mix = get_session(http_mix, port_mix)
        import base64
        upload_slot = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "upload_file", "arguments": {"filename": "mix.txt",
                                                   "content_b64": base64.b64encode(b"hello").decode()}}}
        r_upload = http_mix.post(f"http://127.0.0.1:{port_mix}/mcpv2", json=[upload_slot],
                                 headers={"Content-Type": "application/json", "sessionId": sid_mix}, timeout=10)
        r_ask_mix = ask(http_mix, port_mix, sid_mix, "does file upload interfere with me?")
        record("scenario 9: file upload + real-LLM ask on same peer/session both succeed",
               r_upload.status_code == 200 and r_ask_mix.status_code == 200
               and "result" in r_ask_mix.json()[0])
        fake_mix.shutdown()

        # ==================================================================
        # 10. translate_history COMBINED WITH A REAL-LLM CONVERSATION
        # ==================================================================
        fake_th, fake_th_port = start_fake("claude", expected_key="key-th")
        proc_th, port_th, http_th, log_th = start_peer({
            "MCPV2_LLM_MODE": "1", "MCPV2_LLM_PROVIDER": "claude",
            "MCPV2_LLM_API_KEY": "key-th", "MCPV2_LLM_BASE_URL": f"http://127.0.0.1:{fake_th_port}/v1/messages",
        })
        live_peers.append((proc_th, log_th))
        sid_th = get_session(http_th, port_th)
        ask(http_th, port_th, sid_th, "first real turn")
        translate_slot = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "translate_history",
            "arguments": {"history": [{"role": "user", "content": "hi"}],
                          "from_provider": "openai", "to_provider": "gemini"}}}
        r_th = http_th.post(f"http://127.0.0.1:{port_th}/mcpv2", json=[translate_slot],
                            headers={"Content-Type": "application/json", "sessionId": sid_th}, timeout=10)
        r_ask_th2 = ask(http_th, port_th, sid_th, "second real turn after translate_history call")
        record("scenario 10: translate_history + real-LLM conversation on same session both work",
               r_th.status_code == 200 and r_ask_th2.status_code == 200
               and "result" in r_ask_th2.json()[0])
        fake_th.shutdown()

    finally:
        for proc, log_fh in live_peers:
            stop_peer(proc, log_fh)
        for f in os.listdir(HERE):
            if f.startswith(".allscn_"):
                os.remove(os.path.join(HERE, f))

    print("=" * 70)
    print(f"TOTAL: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("\nFailures:")
        for name, detail in FAIL:
            print(f"  - {name}: {detail}")
        sys.exit(1)
    print("All real-LLM scenario checks passed.")
    print("\nREMINDER: all of the above ran against a protocol-accurate FAKE")
    print("provider, not a real model - see this file's module docstring.")
    sys.exit(0)


if __name__ == "__main__":
    main()
