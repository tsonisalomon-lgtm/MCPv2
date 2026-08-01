# MCPv2 Test Report

**Generated:** 2026-07-28, from a fresh clean-room run in the sandbox
**Scope:** all four test suites in the repository, re-run from scratch immediately before writing this report — nothing below is projected or reused from earlier sessions.

## Executive summary

| Suite | What it tests | Checks | Result | Wall time |
|---|---|---|---|---|
| `test_file_transfer.py` | Basic two-peer smoke test (upload → process) | 1 end-to-end flow | ✅ PASS | 1.30s |
| `test_scenarios.py` | 19-category two-peer suite, loopback addressing, ×5 iterations | 95 | ✅ **95/95** | 10.58s |
| `test_cli.py` | Every interactive CLI command, black-box (piped stdin) | 20 | ✅ **20/20** | 6.00s |
| `test_scenarios_crossnet.py` | Same 19-category suite over **real separate network namespaces**, ×10 iterations | 190 | ✅ **190/190** | 17.00s |
| **Total** | | **306** | **✅ 306/306, 0 failures** | **~35s** |

No code changes were needed this run — this is a clean confirmation pass, not a bug-fixing pass. Full detail, methodology, and honest caveats below.

---

## Suite 1: `test_file_transfer.py` — smoke test

Two peers started fresh, one uploads `instructions.md` to the other, the other processes and returns its content. Confirms the basic upload → persist → read round trip works (this is the exact path that was broken by the file-store bug found earlier in this project's history — this test exists specifically to catch a regression of that).

**Result:** PASS, 1.30s. Output confirmed correct file content, line count, and char count round-tripped exactly.

---

## Suite 2: `test_scenarios.py` — full protocol suite, loopback

Two independent peer processes (peer A stateless, peer B with LLM-mode context + custom skills loaded), addressed via `127.0.0.1` / `127.0.0.2`, run through 19 scenario categories, repeated 5 times in this run (95 total checks):

1. Health checks on both peers
2. Session issuance and reuse
3. Tampered-session rejection
4. Expired-session rejection (short TTL)
5. Future-dated / forged-timestamp session rejection
6. `ping`
7. `ask` in stateless mode
8. `ask` in stateful (LLM) mode — **4-turn simulated conversation between two independent agents**, asserting context genuinely carries forward turn over turn
9. Full file lifecycle (`upload_file` → `list_files` → `process_instructions` → `delete_file`) at three sizes
10. `translate_history` across **all 12 provider-pair permutations** (claude/openai/gemini/deepseek)
11. `negotiate`
12. `pay` stub shape check
13. Unsupported-provider error path (`-32010`)
14. Unknown-method error path (`-32601`)
15. Rate limiter actually triggers `429` under a burst of requests (run-1 only, by design — it's slow/stateful)
16. Custom skill loading from `custom_skills.json` and invocation
17. Mixed batch (one call that should succeed + one that should fail) — each slot's result independent
18. Startup banner sanity check — each peer advertises the correct `mcpv2://` address
19. Session-reuse / connection-handling across iterations

**Result:** 95/95 PASS, 10.58s (~2.1s/iteration).

---

## Suite 3: `test_cli.py` — interactive CLI, black-box

Drives the actual `mcpv2_cli.py` process by piping commands into its interactive prompt, exactly like a person would — not importing internals. Covers every command:

`help` · `ReadyTo` (starts a real peer, confirms the printed address is genuinely usable) · `PingTo` · `ConnectTo` (fresh session, and separately — stale/invalid session in the address, confirming it detects the 401, fetches a **genuinely** new session, retries, and succeeds) · `SentTo` prompt and file upload · `SendTo` alias · `PayTo` · an unknown command · `StopTo` by bare port number, by full address, and its `StopPeer` alias — each verified not just by the printed message but by confirming the OS port is actually free afterward (the process really died) · `exit` automatically cleaning up a peer that was never explicitly stopped · `ConnectTo` against nothing listening (clear failure, no hang).

**Result:** 20/20 PASS, 6.00s.

---

## Suite 4: `test_scenarios_crossnet.py` — real cross-network-namespace suite

Same 19 scenario categories as Suite 2, but peer A and peer B run in **two genuinely separate Linux network namespaces** (`peerA`, `peerB`), connected by a real veth pair, each with its own distinct IP (`10.200.1.1` / `10.200.1.2`) — not loopback address aliasing. Rebuilt from scratch immediately before this run via `setup_crossnet_and_run.sh` (namespace state isn't guaranteed to persist between separate shell sessions in every environment, so the script never assumes it does).

Run at 10 iterations (190 checks total, including the two startup-banner sanity checks).

**Result:** 190/190 PASS, 17.00s (~1.70s/iteration) — consistent with prior runs (previously measured 1.65–1.89s/iteration across several runs at different scales).

### What this genuinely proves vs. what it doesn't

**Genuinely verified:** each peer has its own independent network stack and routing table; the root namespace (where a naive test runner would live) cannot reach either peer directly, confirming real isolation, not relabeling; public-IP-binding succeeds because the IP is a real local interface in that namespace; traffic between the two peers actually traverses a link (the veth pair), not the kernel's loopback fast path.

**Still a real limit, stated plainly:** this is one physical machine and one kernel underneath. It is a materially better approximation of "two different network addresses" than loopback aliasing, but it is **not** a substitute for two actually separate hosts on the real internet — this sandbox's outbound networking is restricted to a package-registry allowlist and can't reach arbitrary external hosts. The README's "Cross-host testing" section has the exact steps to validate that on two real machines; that step has not been run by me, by design (I don't have access to a second real host from here).

---

## Environment for this run

- Fresh clean-room virtualenv, dependencies installed from `requirements.txt` with no pinning overrides:
  `fastapi 0.140.7`, `uvicorn 0.51.0`, `pydantic 2.13.4`, `requests 2.34.2`, `python-dotenv 1.2.2`
- All four suites run sequentially, each preceded by removing any runtime artifacts (`mcpv2_files/`, port files, logs) from the previous suite, so no suite's state leaked into the next.
- No code was modified between or during these runs — this report reflects the repository exactly as it currently stands.

## Known, previously-identified limitations (unchanged, still accurate)

These aren't new findings — restated here so this report is a complete, standalone picture rather than requiring the full project history to interpret:

- **Trust model is shared-secret HMAC**, not per-agent identity — anyone holding the secret is fully trusted. Appropriate for a closed mesh of agents you control; not a substitute for per-identity authorization.
- **`pay` is a stub** — plausible JSON shape, no real payment rail behind it.
- **`ToolSandbox`'s isolation is soft** — scratch-directory conventions, not a hard security boundary (no seccomp/namespace/uid isolation for untrusted skill code).
- **Connection-pooling optimization gives a real but modest win** (~2.6% at 20 iterations, within noise at 5) — the dominant cost at this request volume, over a fast local link, is fixed per-request Python/FastAPI/JSON overhead, not TCP connection setup.

## Bottom line

306/306 checks passed, 0 failures, across all four suites, from a genuinely fresh clean-room run. Nothing here should be read as "certified production-safe" — see the project's existing "Status" section in the README for why that specific claim isn't one testing can establish on its own. What this report does establish: the current code, as it stands right now, behaves correctly and consistently across every scenario category this project has built tests for, including the harder-to-fake ones (real multi-turn context, real cross-namespace network traffic, real process lifecycle verification via OS-level port checks rather than trusting printed messages).
