#!/usr/bin/env python3
"""
Starts Peer A (10.200.1.1, stateless) and Peer B (10.200.1.2, LLM-mode
context on) in two REAL separate Linux network namespaces connected by a
veth pair, then runs 10 sequential request/response exchanges from A to
B over that real network link, printing the full raw JSON of every
request and response.
"""
import base64
import json
import os
import signal
import subprocess
import sys
import time

PYTHON = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "mcpv2.py")
SECRET = "live-demo-secret"

import requests


def start_peer(name, port, public_ip, netns, llm_mode):
    port_file = os.path.join(HERE, f".demo_port_{name}.txt")
    log_file = os.path.join(HERE, f".demo_log_{name}.txt")
    if os.path.exists(port_file):
        os.remove(port_file)
    env = os.environ.copy()
    env["MCPV2_LLM_MODE"] = "1" if llm_mode else "0"
    base_cmd = [PYTHON, SCRIPT, "--port", str(port), "--secret", SECRET,
                "--public-ip", public_ip, "--log-level", "WARNING",
                "--port-file", port_file]
    cmd = (["ip", "netns", "exec", netns] + base_cmd) if netns else base_cmd
    log_fh = open(log_file, "w")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                             env=env, preexec_fn=os.setsid)
    deadline = time.time() + 15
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
    return proc, bound_port, log_fh


def wait_healthy(sess, public_ip, port, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = sess.get(f"http://{public_ip}:{port}/mcpv2/health", timeout=1)
            if r.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.1)
    return False


def main():
    print("Starting Peer A (10.200.1.1, this namespace) and Peer B "
          "(10.200.1.2, separate 'peerB' namespace, LLM-mode context on)...\n")

    procA, portA, logA = start_peer("A", 9100, "10.200.1.1", netns=None, llm_mode=False)
    procB, portB, logB = start_peer("B", 9101, "10.200.1.2", netns="peerB", llm_mode=True)

    http = requests.Session()
    if not wait_healthy(http, "10.200.1.1", portA):
        print("Peer A never became healthy:", open(logA.name).read())
        return
    if not wait_healthy(http, "10.200.1.2", portB):
        print("Peer B never became healthy:", open(logB.name).read())
        return

    print(f"Peer A live at mcpv2://10.200.1.1:{portA}/mcpv2 (this network namespace)")
    print(f"Peer B live at mcpv2://10.200.1.2:{portB}/mcpv2 (separate 'peerB' namespace)\n")

    # A genuine session for peer B, obtained the normal way (GET /mcpv2/session),
    # over the real veth link between the two namespaces.
    sid = http.get(f"http://10.200.1.2:{portB}/mcpv2/session", timeout=5).json()["sessionId"]
    print(f"Session obtained from Peer B (bound to Peer A's observed source IP): {sid[:40]}...\n")
    print("=" * 78)

    questions = [
        "Hello Peer B, this is Peer A. Can you confirm you're receiving this over the real network link?",
        "What is 17 multiplied by 6?",
        "Can you remind me what I asked you first in this conversation?",
        "Do you have any memory of conversations before this one?",
        "What is the capital of Japan?",
        "Summarize everything we've discussed so far in one sentence.",
        "If a train leaves at 3pm and travels for 2 hours, what time does it arrive?",
        "What was my second question to you?",
        "Are you running in a different network namespace than me right now?",
        "This is our final exchange - please give a short closing remark.",
    ]

    for i, q in enumerate(questions, 1):
        slot = {
            "jsonrpc": "2.0",
            "id": i,
            "method": "tools/call",
            "params": {"name": "ask", "arguments": {"query": q}},
        }
        print(f"\n--- Exchange {i}/10 ---")
        print("REQUEST  (Peer A -> Peer B, http://10.200.1.2:%d/mcpv2):" % portB)
        print(json.dumps(slot, indent=2))

        resp = http.post(f"http://10.200.1.2:{portB}/mcpv2", json=[slot],
                          headers={"Content-Type": "application/json", "sessionId": sid},
                          timeout=10)
        body = resp.json()
        print(f"RESPONSE (HTTP {resp.status_code}):")
        print(json.dumps(body, indent=2))

    print("\n" + "=" * 78)
    print("10/10 exchanges complete over the real cross-namespace link.")

    for proc in (procA, procB):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
    for f in (logA, logB):
        try:
            f.close()
        except Exception:
            pass
    for name in ("A", "B"):
        for suffix in ("port", "log"):
            p = os.path.join(HERE, f".demo_{suffix}_{name}.txt")
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
