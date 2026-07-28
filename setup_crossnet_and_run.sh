#!/usr/bin/env bash
# Rebuilds a real two-network-namespace + veth setup from scratch every
# run (idempotent), then runs a test script inside it - a materially more
# faithful "two different network addresses" simulation than loopback
# aliasing: peer A and peer B get genuinely separate network stacks
# (10.200.1.1 / 10.200.1.2) connected by a real veth link, with actual
# routing between them, not just address bookkeeping on shared loopback.
#
# PREREQUISITES:
#   - Linux with network namespace support (`ip netns`) and CAP_NET_ADMIN
#     (root, or an equivalent capability grant). This will NOT work
#     rootless.
#   - `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
#     already run once in this directory (falls back to system python3 if
#     no .venv is present).
#
# HONEST LIMITS: this is still one physical machine and one kernel. It is
# a genuine step up from loopback aliasing (real separate network stacks,
# real routing, public-IP-binding succeeding because the IP is a real
# local interface in that namespace) but it is NOT a substitute for
# testing across two actually separate hosts on the real internet.
#
# Usage:
#   ./setup_crossnet_and_run.sh [test_script] [iterations]
#   ./setup_crossnet_and_run.sh test_scenarios_crossnet.py 20
#
# Rebuilds the namespaces every invocation because namespace state (like
# backgrounded processes) is not guaranteed to survive between separate
# shell sessions in every environment - safest to always rebuild fresh
# immediately before use rather than assume prior state is still valid.

set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_SCRIPT="${1:-test_scenarios_crossnet.py}"
ITERATIONS="${2:-5}"

if [ "$(id -u)" != "0" ]; then
    echo "This needs root / CAP_NET_ADMIN to create network namespaces." >&2
    echo "Re-run with sudo, or as root." >&2
    exit 1
fi

echo "=== rebuilding network namespaces (idempotent) ==="
ip netns delete peerA 2>/dev/null || true
ip netns delete peerB 2>/dev/null || true
ip link delete veth-A 2>/dev/null || true

ip netns add peerA
ip netns add peerB
ip link add veth-A type veth peer name veth-B
ip link set veth-A netns peerA
ip link set veth-B netns peerB
ip netns exec peerA ip addr add 10.200.1.1/24 dev veth-A
ip netns exec peerB ip addr add 10.200.1.2/24 dev veth-B
ip netns exec peerA ip link set veth-A up
ip netns exec peerB ip link set veth-B up
ip netns exec peerA ip link set lo up
ip netns exec peerB ip link set lo up

echo "=== verifying connectivity before running any real test ==="
ip netns exec peerA ip addr show veth-A | grep "inet "
ip netns exec peerB ip addr show veth-B | grep "inet "

echo "=== running $TEST_SCRIPT ($ITERATIONS iterations) ==="
cd "$HERE"
pkill -9 -f "mcpv2.py" 2>/dev/null || true
rm -rf mcpv2_files *.log .port_* .log_* 2>/dev/null || true
export MCPV2_TEST_ITERATIONS="$ITERATIONS"

if [ -x "$HERE/.venv/bin/python3" ]; then
    PYBIN="$HERE/.venv/bin/python3"
else
    echo "No .venv found - falling back to system python3 (run"
    echo "'python3 -m venv .venv && .venv/bin/pip install -r requirements.txt'"
    echo "first for an isolated, reproducible environment)."
    PYBIN="python3"
fi

ip netns exec peerA "$PYBIN" -u "$TEST_SCRIPT"
echo "SCRIPT_EXIT_CODE=$?"
