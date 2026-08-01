#!/usr/bin/env python3
"""
MCPv2 - Secure, Cross-Provider P2P AI Agent Protocol
Supports Gemini, Claude, OpenAI, DeepSeek with full bidirectional translation.

SECURITY MODEL (read this before deploying):
  MCPv2 uses a single shared HMAC secret between peers. Anyone holding the
  secret can mint valid sessions and call any registered skill. This is a
  "trusted mesh" model suitable for a closed set of agents you control
  (e.g. processes on a private network, or over mTLS-terminated links).
  It is NOT per-agent identity/authorization (no public-key auth, no
  scoped capabilities per peer) and the `pay` skill is a stub, not a
  real payment rail. Do not expose an MCPv2 peer directly to the open
  internet without a reverse proxy doing real authentication/authorization
  and TLS termination in front of it.
"""

import os
import sys
import json
import base64
import argparse
import logging
import asyncio
import socket
import time
import hmac
import hashlib
import tempfile
from functools import lru_cache
from typing import Dict, Any, Callable, List, Optional, Union
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from collections import defaultdict
from enum import Enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from contextvars import ContextVar

import requests
import uvicorn
from fastapi import FastAPI, Request, Header, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

load_dotenv()

# ---------- Environment ----------
ENV_PORT = os.getenv("MCPV2_PORT", "8000")
ENV_SECRET = os.getenv("MCPV2_SECRET")
ENV_PUBLIC_IP = os.getenv("MCPV2_PUBLIC_IP")
ENV_LOG_LEVEL = os.getenv("MCPV2_LOG_LEVEL", "INFO").upper()
ENV_RATE_LIMIT = int(os.getenv("MCPV2_RATE_LIMIT", "200"))
ENV_SESSION_RATE_LIMIT = int(os.getenv("MCPV2_SESSION_RATE_LIMIT", "20"))
ENV_AUDIT_FILE = os.getenv("MCPV2_AUDIT_FILE", "mcpv2_audit.log")
ENV_LLM_MODE = os.getenv("MCPV2_LLM_MODE", "0") == "1"
ENV_SESSION_TIMEOUT = int(os.getenv("MCPV2_SESSION_TIMEOUT", "3600"))
ENV_CLOCK_SKEW = int(os.getenv("MCPV2_CLOCK_SKEW", "300"))  # tolerance for future-dated tokens
ENV_TOOL_TIMEOUT = int(os.getenv("MCPV2_TOOL_TIMEOUT", "30"))
ENV_MEMORY_LIMIT_MB = int(os.getenv("MCPV2_MEMORY_LIMIT_MB", "256"))
# Resolved to an ABSOLUTE path once, at import time, BEFORE any sandbox
# chdir() can happen. This is the fix for the "uploaded files vanish"
# bug: previously this stayed relative, and ToolSandbox.execute() chdirs
# into a throwaway tempdir for every tool call, so relative file-store
# paths resolved *inside* that tempdir and were deleted milliseconds later.
ENV_FILE_STORE = os.path.abspath(os.getenv("MCPV2_FILE_STORE", "./mcpv2_files"))
ENV_ENABLE_MTLS = os.getenv("MCPV2_ENABLE_MTLS", "0") == "1"

# ---------- Real LLM backend config ----------
# When MCPV2_LLM_MODE=1, the `ask` skill maintains per-session context
# (as before). Whether it uses a REAL model to generate that context's
# responses, vs. a deterministic stub, depends entirely on whether an API
# key is configured here - never silently pretend to be a real model
# when one isn't actually configured.
ENV_LLM_PROVIDER = os.getenv("MCPV2_LLM_PROVIDER", "claude")
ENV_LLM_MODEL = os.getenv("MCPV2_LLM_MODEL", "claude-sonnet-4-6")
ENV_LLM_MAX_TOKENS = int(os.getenv("MCPV2_LLM_MAX_TOKENS", "500"))
ENV_LLM_API_TIMEOUT = int(os.getenv("MCPV2_LLM_API_TIMEOUT", "30"))
ENV_LLM_MAX_HISTORY_MESSAGES = int(os.getenv("MCPV2_LLM_MAX_HISTORY_MESSAGES", "40"))
# Optional override of the API base URL (self-hosted/proxy/compatible
# endpoints, or - as used in this project's own test suite - a local
# fake server that speaks the same wire format, for testing the HTTP
# client logic itself without needing a real key or real network access).
ENV_LLM_BASE_URL = os.getenv("MCPV2_LLM_BASE_URL")


def _resolve_llm_api_key(provider: str) -> Optional[str]:
    """MCPV2_LLM_API_KEY always wins if set; otherwise falls back to the
    provider's own conventional env var name, so this plays nicely with
    however a deployment already manages that provider's credentials."""
    explicit = os.getenv("MCPV2_LLM_API_KEY")
    if explicit:
        return explicit
    provider_env_names = {
        "claude": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
    }
    return os.getenv(provider_env_names.get(provider, ""))


ENV_LLM_API_KEY = _resolve_llm_api_key(ENV_LLM_PROVIDER)

logging.basicConfig(level=getattr(logging, ENV_LOG_LEVEL, logging.INFO),
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("mcpv2")

os.makedirs(ENV_FILE_STORE, exist_ok=True)

# ---------- Global State ----------
public_ip: Optional[str] = None
secret: Optional[str] = None
registry = None
current_session_id_var = ContextVar('current_session_id', default=None)
llm_sessions: Dict[str, Dict] = {}
# Optional revocation/bookkeeping list. NOT authoritative for expiry -
# authoritative expiry is the TTL embedded in the signed token itself
# (see SecureSession). This dict is only used so an operator can forcibly
# revoke a specific session early (delete its entry) and so /health can
# report an active-session count.
sessions: Dict[str, Dict] = {}
_tasks_lock = asyncio.Lock()

# =============================================================================
# LAYER 5 - AI Agent Adapter Layer (Provider-Native)
# =============================================================================
class AIProvider(Enum):
    CLAUDE = "claude"
    OPENAI = "openai"
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"

@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, Any]
    required: List[str] = field(default_factory=list)
    version: str = "1.0.0"
    strict: bool = True

class AIAdapter(ABC):
    @abstractmethod
    def to_native_tool(self, tool: ToolDefinition) -> Dict[str, Any]:
        pass

    @abstractmethod
    def from_native_call(self, native_call: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def to_native_response(self, result: Any) -> Dict[str, Any]:
        pass

    @abstractmethod
    def from_native_history(self, native_messages: List[Dict]) -> List[Dict]:
        """Convert provider-native message history to MCPv2 unified format."""
        pass

    @abstractmethod
    def to_native_history(self, unified_messages: List[Dict]) -> List[Dict]:
        """Convert MCPv2 unified history to provider-native format."""
        pass

# ---------- Claude Adapter ----------
class ClaudeAdapter(AIAdapter):
    def to_native_tool(self, tool: ToolDefinition) -> Dict[str, Any]:
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": {
                "type": "object",
                "properties": tool.parameters.get("properties", {}),
                "required": tool.required
            }
        }

    def from_native_call(self, native_call: Dict[str, Any]) -> Dict[str, Any]:
        return {"name": native_call.get("name"), "arguments": native_call.get("input", {})}

    def to_native_response(self, result: Any) -> Dict[str, Any]:
        return {"content": [{"type": "text", "text": str(result)}]}

    def from_native_history(self, native_messages: List[Dict]) -> List[Dict]:
        # Claude uses: {"role": "user"/"assistant", "content": [ {block}, ... ]}
        # FIX: the old version only ever read content[0], silently dropping
        # every subsequent content block (e.g. mixed text + tool_use turns).
        # We now flatten *all* text-bearing blocks in order.
        unified = []
        for msg in native_messages:
            content = msg.get("content", "")
            text = self._flatten_content(content)
            unified.append({"role": msg.get("role"), "content": text})
        return unified

    @staticmethod
    def _flatten_content(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if "text" in block:
                    parts.append(block["text"])
                elif block.get("type") == "tool_use":
                    parts.append(f"[tool_use:{block.get('name')} {json.dumps(block.get('input', {}))}]")
                elif block.get("type") == "tool_result":
                    parts.append(f"[tool_result:{block.get('tool_use_id')} {block.get('content', '')}]")
            return "\n".join(parts)
        return ""

    def to_native_history(self, unified_messages: List[Dict]) -> List[Dict]:
        native = []
        for msg in unified_messages:
            native.append({
                "role": msg.get("role"),
                "content": [{"type": "text", "text": msg.get("content", "")}]
            })
        return native

# ---------- OpenAI Adapter ----------
class OpenAIAdapter(AIAdapter):
    def to_native_tool(self, tool: ToolDefinition) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "strict": tool.strict,
                "parameters": {
                    "type": "object",
                    "properties": tool.parameters.get("properties", {}),
                    "required": tool.required,
                    "additionalProperties": False
                }
            }
        }

    def from_native_call(self, native_call: Dict[str, Any]) -> Dict[str, Any]:
        func = native_call.get("function", {})
        raw_args = func.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = {}
        return {"name": func.get("name"), "arguments": args}

    def to_native_response(self, result: Any) -> Dict[str, Any]:
        return {"result": str(result)}

    def from_native_history(self, native_messages: List[Dict]) -> List[Dict]:
        # OpenAI: [{"role": "user", "content": "..."}, ...] - already unified shape.
        return [{"role": m.get("role"), "content": m.get("content", "")} for m in native_messages]

    def to_native_history(self, unified_messages: List[Dict]) -> List[Dict]:
        return [{"role": m.get("role"), "content": m.get("content", "")} for m in unified_messages]

# ---------- Gemini Adapter ----------
class GeminiAdapter(AIAdapter):
    def to_native_tool(self, tool: ToolDefinition) -> Dict[str, Any]:
        return {
            "functionDeclarations": [{
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": tool.parameters.get("properties", {}),
                    "required": tool.required
                }
            }]
        }

    def from_native_call(self, native_call: Dict[str, Any]) -> Dict[str, Any]:
        func = native_call.get("functionCall", {})
        return {"name": func.get("name"), "arguments": func.get("args", {})}

    def to_native_response(self, result: Any) -> Dict[str, Any]:
        return {"response": str(result)}

    def from_native_history(self, native_messages: List[Dict]) -> List[Dict]:
        # Gemini: [{"role": "user", "parts": [{"text": "..."}]}, ...]
        unified = []
        for msg in native_messages:
            role = msg.get("role")
            parts = msg.get("parts", [])
            content = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict))
            unified.append({"role": role, "content": content})
        return unified

    def to_native_history(self, unified_messages: List[Dict]) -> List[Dict]:
        native = []
        for msg in unified_messages:
            native.append({
                "role": msg.get("role"),
                "parts": [{"text": msg.get("content", "")}]
            })
        return native

# ---------- DeepSeek Adapter (OpenAI compatible) ----------
class DeepSeekAdapter(OpenAIAdapter):
    pass

ADAPTERS = {
    AIProvider.CLAUDE: ClaudeAdapter(),
    AIProvider.OPENAI: OpenAIAdapter(),
    AIProvider.GEMINI: GeminiAdapter(),
    AIProvider.DEEPSEEK: DeepSeekAdapter(),
}

def get_adapter(provider: AIProvider) -> AIAdapter:
    return ADAPTERS[provider]

# =============================================================================
# LAYER 5b - MCPv2 Core Session Layer
# =============================================================================
class MCPErrorCode:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    INVALID_SESSION = -32001
    SKILL_NOT_FOUND = -32002
    SKILL_EXECUTION_ERROR = -32003
    TOOL_EXECUTION_ERROR = -32004
    RATE_LIMITED = -32005
    VERSION_MISMATCH = -32006
    FILE_NOT_FOUND = -32007
    PAYMENT_FAILED = -32008
    CAPABILITY_VIOLATION = -32009
    UNSUPPORTED_PROVIDER = -32010

class JsonRpcError(BaseModel):
    code: int
    message: str
    data: Optional[Any] = None

class SlotRequest(BaseModel):
    jsonrpc: str = Field(default="2.0", frozen=True)
    id: Optional[Union[int, str]] = None
    method: str
    params: Optional[Dict[str, Any]] = None
    context: Optional[Dict[str, Any]] = None

class SlotResponse(BaseModel):
    jsonrpc: str = Field(default="2.0", frozen=True)
    id: Optional[Union[int, str]] = None
    result: Optional[Any] = None
    error: Optional[JsonRpcError] = None

class Skill(BaseModel):
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[..., Any]
    version: str = "1.0.0"
    provider: Optional[AIProvider] = None
    deprecated: bool = False
    timeout: int = ENV_TOOL_TIMEOUT
    memory_limit_mb: int = ENV_MEMORY_LIMIT_MB
    signature: Optional[str] = None

# ---------- Tool Registry ----------
class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Skill] = {}
        self._peer_id = "unknown"

    def set_peer_id(self, peer_id: str):
        self._peer_id = peer_id

    def register(self, skill: Skill) -> None:
        skill.signature = self._sign_skill(skill)
        self._tools[skill.name] = skill
        logger.info(f"Registered skill: {skill.name} v{skill.version}")

    def _sign_skill(self, skill: Skill) -> str:
        payload = f"{skill.name}:{skill.description}:{json.dumps(skill.input_schema)}:{self._peer_id}"
        return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()

    def get(self, name: str) -> Optional[Skill]:
        return self._tools.get(name)

    def list(self, provider: Optional[AIProvider] = None) -> List[Dict[str, Any]]:
        tools = self._tools.values()
        if provider:
            tools = [t for t in tools if t.provider is None or t.provider == provider]
        return [
            {
                "name": s.name,
                "description": s.description,
                "inputSchema": s.input_schema,
                "version": s.version,
                "deprecated": s.deprecated,
                "signature": s.signature
            }
            for s in tools
        ]

    def call(self, name: str, arguments: Dict[str, Any], peer_id: str = None) -> Any:
        skill = self.get(name)
        if not skill:
            raise ValueError(f"Unknown skill: {name}")
        if skill.deprecated:
            logger.warning(f"Deprecated skill {name} called")
        sandbox = ToolSandbox(timeout=skill.timeout, memory_limit_mb=skill.memory_limit_mb)
        return sandbox.execute(name, skill.handler, arguments)

# ---------- Tool Sandbox ----------
class ToolSandbox:
    """
    Scratch-directory isolation for a skill handler call. Does NOT apply
    OS-level CPU/memory limits - see below for why that was removed.

    NOTE: chdir() into a scratch tempdir is process-global state. Skill
    handlers must NOT rely on relative paths resolving to anything
    persistent - they must use absolute paths (ENV_FILE_STORE is resolved
    absolute at import time specifically so this is safe). Concurrent
    requests still share one process-wide CWD; this sandbox is a soft
    guard against accidental relative-path writes, not a hard isolation
    boundary. Do not run untrusted third-party handler code with this and
    assume it's a security boundary - it isn't (no seccomp/namespace/uid
    isolation). Use a real sandbox (container/gVisor/subprocess+seccomp)
    if you ever load skills whose handler code you don't trust.

    REMOVED, and why it matters: earlier versions of this class called
    `resource.setrlimit(RLIMIT_AS, ...)` and `resource.setrlimit(RLIMIT_CPU, ...)`
    on every single tool call, intending to cap that one call's memory and
    CPU. That's not what those limits do. RLIMIT_AS caps the WHOLE
    PROCESS's virtual address space, and RLIMIT_CPU caps the WHOLE
    PROCESS's *cumulative* CPU time since it started - permanently, since
    the soft and hard limits were set equal, so it can never be raised
    back up afterward. In a persistent long-running FastAPI/uvicorn
    server (which is what this is - not a short-lived subprocess that
    exits after one call), that means the very FIRST tool call any peer
    ever handles permanently caps that peer's entire remaining lifetime
    to `memory_limit_mb` of total virtual memory - including uvicorn's
    own event loop, every future connection, every future request,
    forever. This is not a theoretical concern: it was reproduced while
    testing this repository. Two peers were run through
    `test_scenarios.py`'s repeated multi-iteration scenario suite, and by
    the second iteration the memory-capped peer crashed with a raw
    `MemoryError` inside uvloop's own event loop internals
    (`uvloop.loop.Loop._read_from_self`), taking the whole server down -
    every in-flight request then failed with a connection reset having
    nothing to do with the request's own content.

    If you need real per-call resource limits for untrusted skill code,
    that requires actually isolating the call - a subprocess pool, a
    container, or similar - not a rlimit applied in-place inside a
    process that is also expected to keep serving other requests
    afterward. That's real architecture work, intentionally not
    half-implemented here in a way that would look like protection while
    quietly being worse than no limit at all.
    """
    def __init__(self, timeout: int = ENV_TOOL_TIMEOUT, memory_limit_mb: int = ENV_MEMORY_LIMIT_MB):
        # Accepted for API/config compatibility (custom_skills.json can
        # still specify these per skill) but intentionally not enforced
        # as OS-level rlimits - see the class docstring above.
        self.timeout = timeout
        self.memory_limit_mb = memory_limit_mb

    def execute(self, tool_name: str, handler: Callable, arguments: Dict[str, Any]) -> Any:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                return handler(**arguments)
            finally:
                os.chdir(old_cwd)

# ---------- Agent Card ----------
@dataclass
class AgentCard:
    name: str
    description: str
    version: str
    protocol_version: str = "2.1.0"
    transports: List[str] = field(default_factory=lambda: ["http"])
    skills: List[Dict[str, Any]] = field(default_factory=list)
    endpoints: Dict[str, str] = field(default_factory=dict)
    security: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "protocolVersion": self.protocol_version,
            "transports": self.transports,
            "skills": self.skills,
            "endpoints": self.endpoints,
            "security": self.security
        }

# ---------- Secure Session ----------
class SecureSession:
    """
    Token format: base64url(payload) + "." + HMAC-SHA256(secret, payload)
    payload = "<peer_ip>:<nonce>:<issued_at>:<ttl>"

    FIX vs. the original implementation: expiry used to be split-brain -
    a session present in the server's in-memory `sessions` dict was
    checked against ENV_SESSION_TIMEOUT (up to 1hr), but ANY token with a
    valid HMAC that was NOT in that dict (e.g. self-signed by a peer
    calling SecureSession.create() locally, which is exactly what
    send_batch() does) fell through to a stateless check that only
    enforced a +/-300s window - meaning two tokens signed one second
    apart could have wildly different effective lifetimes depending on
    accounting bookkeeping, not security. Worse, the dict-based path
    never actually re-verified the HMAC of the *live* request's IP against
    a value independent of the dict, since dict presence didn't feed into
    the signature check at all.

    Now: the TTL is embedded in the signed payload itself so there is one
    authoritative rule, checked one way, always: token is valid iff the
    HMAC matches AND now <= issued_at + ttl AND issued_at <= now + clock_skew.
    The in-memory `sessions` dict is now purely optional bookkeeping
    (active-session counts, manual revocation) and is never consulted for
    expiry decisions.
    """
    @staticmethod
    def create(peer_ip: str, shared_secret: str, ttl: Optional[int] = None) -> str:
        ttl = ENV_SESSION_TIMEOUT if ttl is None else ttl
        nonce = base64.b64encode(os.urandom(16)).decode('ascii')
        timestamp = str(int(time.time()))
        payload = f"{peer_ip}:{nonce}:{timestamp}:{ttl}"
        signature = hmac.new(shared_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        session_id = f"{base64.urlsafe_b64encode(payload.encode()).decode()}.{signature}"
        sessions[session_id] = {
            "created_at": time.time(),
            "expires_at": time.time() + ttl,
            "peer_ip": peer_ip
        }
        return session_id

    @staticmethod
    def verify(session_id: str, shared_secret: str, client_ip: str) -> bool:
        try:
            parts = session_id.split('.')
            if len(parts) != 2:
                return False
            payload_b64, sig = parts
            payload = base64.urlsafe_b64decode(payload_b64.encode()).decode()
            fields = payload.split(':')
            if len(fields) != 4:
                return False
            ip, nonce, ts, ttl = fields
            ts = int(ts)
            ttl = int(ttl)

            if ip != client_ip:
                return False

            expected = hmac.new(shared_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return False

            now = time.time()
            if ts > now + ENV_CLOCK_SKEW:
                return False  # token claims to be issued in the future
            if now > ts + ttl:
                return False  # token's own embedded TTL has elapsed

            # Optional: allow explicit early revocation via the bookkeeping dict.
            if session_id in sessions and sessions[session_id].get("revoked"):
                return False

            return True
        except Exception:
            return False

    @staticmethod
    def revoke(session_id: str) -> None:
        if session_id in sessions:
            sessions[session_id]["revoked"] = True
        else:
            sessions[session_id] = {"revoked": True}

# ---------- Rate Limiter ----------
class RateLimiter:
    def __init__(self, rate: int = 200):
        self.rate = rate
        self.buckets: Dict[str, Dict] = defaultdict(lambda: {"tokens": rate, "last": time.time()})
        self._lock = asyncio.Lock()

    async def allow(self, key: str) -> bool:
        async with self._lock:
            now = time.time()
            bucket = self.buckets[key]
            elapsed = now - bucket["last"]
            bucket["tokens"] = min(self.rate, bucket["tokens"] + elapsed * self.rate)
            bucket["last"] = now
            if bucket["tokens"] >= 1:
                bucket["tokens"] -= 1
                return True
            return False

rate_limiter = RateLimiter(ENV_RATE_LIMIT)
# FIX: session *creation* used to be completely unthrottled, which let a
# client trivially bypass the per-session rate limit by just minting a
# fresh session for every request. Now session issuance is throttled
# per client IP too.
session_creation_limiter = RateLimiter(ENV_SESSION_RATE_LIMIT)

# ---------- Audit Logger ----------
class AuditLogger:
    def __init__(self, filename: str = ENV_AUDIT_FILE):
        self.filename = filename
        self._lock = asyncio.Lock()

    async def log(self, entry: Dict) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        async with self._lock:
            with open(self.filename, 'a') as f:
                f.write(json.dumps(entry) + '\n')

audit_logger = AuditLogger()

# ---------- Real LLM Backend ----------
class LLMBackendError(Exception):
    """Raised for any failure calling a real LLM provider - network,
    auth, or malformed response. Callers turn this into a normal
    tool_execution_error rather than letting it crash the request."""
    pass

class RealLLMBackend:
    """
    Calls a real LLM provider's chat/completion API, sending the FULL
    conversation history every call (these APIs are stateless - see each
    provider's own docs; there is no server-side memory on their end,
    so genuine multi-turn context only works if we resend everything).

    Only instantiated/used when an API key is actually configured (see
    ENV_LLM_API_KEY) - ask() falls back to a clearly-labeled deterministic
    stub otherwise. This class never pretends a call succeeded when it
    didn't; any failure raises LLMBackendError with enough detail to
    debug, rather than silently returning something plausible-looking.

    HONEST NOTE ON WHAT WAS ACTUALLY TESTED: this was built in a sandbox
    whose outbound network allowlist includes api.anthropic.com but no
    API key was available there, and none of the other providers'
    endpoints were reachable at all. The Claude path's HTTP client logic
    (request shape, headers, response parsing) was verified against a
    local fake server that replies with the exact same wire format as
    the real Anthropic Messages API (see test_real_llm_integration.py) -
    that proves the client code is genuinely correct, not just "looks
    right", but it is not the same as a live call against the real
    api.anthropic.com with a real key. The OpenAI/Gemini/DeepSeek paths
    are implemented to each provider's documented contract but were not
    exercised against anything, real or fake, in that environment -
    test them for real before relying on them.
    """
    def __init__(self, provider: str, api_key: str, model: str,
                 max_tokens: int, timeout: int, base_url: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.base_url = base_url
        # Pooled/keep-alive session for outbound calls to the provider -
        # a busy peer may make many `ask` calls in a row, and reusing one
        # connection avoids a fresh TCP (+TLS, since these are all https)
        # handshake per call. The same reasoning already applied to the
        # test harnesses' HTTP clients; it matters even more here since
        # LLM API round trips are typically hundreds of ms, so handshake
        # overhead is a larger fraction of total latency saved.
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=4)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def complete(self, history: List[Dict[str, str]]) -> str:
        if self.provider == "claude":
            return self._complete_claude(history)
        elif self.provider in ("openai", "deepseek"):
            return self._complete_openai_compatible(history)
        elif self.provider == "gemini":
            return self._complete_gemini(history)
        raise LLMBackendError(f"Unknown LLM provider: {self.provider}")

    def _complete_claude(self, history: List[Dict[str, str]]) -> str:
        url = self.base_url or "https://api.anthropic.com/v1/messages"
        messages = [{"role": m["role"], "content": m["content"]} for m in history]
        try:
            resp = self._session.post(
                url,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={"model": self.model, "max_tokens": self.max_tokens, "messages": messages},
                timeout=self.timeout,
            )
        except requests.exceptions.RequestException as e:
            raise LLMBackendError(f"Network error calling Claude API: {e}")
        if resp.status_code != 200:
            raise LLMBackendError(f"Claude API returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        except (ValueError, KeyError) as e:
            raise LLMBackendError(f"Malformed Claude API response: {e}")
        if not text_parts:
            raise LLMBackendError(f"Claude API response had no text content: {resp.text[:300]}")
        return "\n".join(text_parts)

    def _complete_openai_compatible(self, history: List[Dict[str, str]]) -> str:
        # OpenAI and DeepSeek (OpenAI-compatible) share this request/response shape.
        default_url = ("https://api.openai.com/v1/chat/completions" if self.provider == "openai"
                        else "https://api.deepseek.com/chat/completions")
        url = self.base_url or default_url
        messages = [{"role": m["role"], "content": m["content"]} for m in history]
        try:
            resp = self._session.post(
                url,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={"model": self.model, "max_tokens": self.max_tokens, "messages": messages},
                timeout=self.timeout,
            )
        except requests.exceptions.RequestException as e:
            raise LLMBackendError(f"Network error calling {self.provider} API: {e}")
        if resp.status_code != 200:
            raise LLMBackendError(f"{self.provider} API returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError) as e:
            raise LLMBackendError(f"Malformed {self.provider} API response: {e}")

    def _complete_gemini(self, history: List[Dict[str, str]]) -> str:
        default_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        url = (self.base_url or default_url) + f"?key={self.api_key}"
        contents = [{"role": "user" if m["role"] == "user" else "model",
                     "parts": [{"text": m["content"]}]} for m in history]
        try:
            resp = self._session.post(url, json={"contents": contents}, timeout=self.timeout)
        except requests.exceptions.RequestException as e:
            raise LLMBackendError(f"Network error calling Gemini API: {e}")
        if resp.status_code != 200:
            raise LLMBackendError(f"Gemini API returned HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text_parts = [p["text"] for p in parts if "text" in p]
        except (ValueError, KeyError, IndexError) as e:
            raise LLMBackendError(f"Malformed Gemini API response: {e}")
        if not text_parts:
            raise LLMBackendError(f"Gemini API response had no text content: {resp.text[:300]}")
        return "\n".join(text_parts)


# Built once at import time from the resolved env config. Only ever
# actually called if ENV_LLM_API_KEY is truthy - see ask() below.
llm_backend = RealLLMBackend(
    provider=ENV_LLM_PROVIDER,
    api_key=ENV_LLM_API_KEY or "",
    model=ENV_LLM_MODEL,
    max_tokens=ENV_LLM_MAX_TOKENS,
    timeout=ENV_LLM_API_TIMEOUT,
    base_url=ENV_LLM_BASE_URL,
)

# ---------- Skills ----------
INSTRUCTIONS = """
# Instructions for AI Agent

1. Greet the user politely.
2. Answer questions concisely.
3. Provide references when available.
4. If asked about the weather, suggest checking a weather service.
5. For file sharing, request the file via the `get_skill` method.
"""

def ask(query: str) -> Dict[str, Any]:
    """
    Stateless when MCPV2_LLM_MODE=0 or there's no session (unchanged).

    When LLM mode is on and a session exists, this maintains a growing
    per-session message history and:
      - if a real LLM API key is configured (ENV_LLM_API_KEY), sends the
        FULL history to that real provider every call and returns its
        real response - genuine model output, genuine context, since the
        whole history goes over the wire every time (these APIs are
        stateless server-side).
      - if no key is configured, falls back to the EXACT original
        deterministic stub wording ("First question: ...", "Previously
        you asked ...") so existing behavior/tests are unaffected when
        nobody has opted into real LLM calls, and so a peer never
        silently pretends to be a real model when it isn't configured
        to call one.
    Errors calling a real backend surface as a normal tool error
    (handled by the caller via the exception it raises) rather than
    silently falling back to the stub - a real-mode failure should be
    visible, not quietly masked.
    """
    session_id = current_session_id_var.get()
    if not (ENV_LLM_MODE and session_id):
        return {"message": f"Generic response to: {query}"}

    if session_id not in llm_sessions:
        llm_sessions[session_id] = {'history': [], 'created': time.time()}
    session = llm_sessions[session_id]
    session['history'].append({"role": "user", "content": query})
    # Cap growth so a very long-lived session doesn't accumulate an
    # unbounded (and, against a real API, unboundedly expensive) history.
    if len(session['history']) > ENV_LLM_MAX_HISTORY_MESSAGES:
        session['history'] = session['history'][-ENV_LLM_MAX_HISTORY_MESSAGES:]

    if ENV_LLM_API_KEY:
        answer = llm_backend.complete(session['history'])  # raises LLMBackendError on failure - not caught here on purpose
        session['history'].append({"role": "assistant", "content": answer})
        return {"answer": answer, "session": session_id, "provider": ENV_LLM_PROVIDER, "real_llm": True}

    # No key configured: exact original stub behavior, preserved verbatim.
    prior_user_turns = [m for m in session['history'][:-1] if m["role"] == "user"]
    if not prior_user_turns:
        answer = f"First question: '{query}'. I'll remember this conversation."
    else:
        prev = prior_user_turns[-1]["content"]
        answer = f"Previously you asked '{prev}'. Now you ask '{query}'. I'm maintaining context."
    session['history'].append({"role": "assistant", "content": answer})
    return {"answer": answer, "session": session_id, "real_llm": False,
            "note": "MCPV2_LLM_API_KEY not set - using a deterministic stub, not a real model"}

def _safe_path(filename: str) -> Optional[str]:
    """Join filename against the (absolute) file store, refusing traversal."""
    safe_filename = os.path.basename(filename)
    if not safe_filename or safe_filename in (".", ".."):
        return None
    filepath = os.path.join(ENV_FILE_STORE, safe_filename)
    # Defence in depth against any future filename trick that survives basename().
    if os.path.commonpath([os.path.abspath(filepath), ENV_FILE_STORE]) != ENV_FILE_STORE:
        return None
    return filepath

def upload_file(filename: str, content_b64: str) -> Dict[str, Any]:
    try:
        content = base64.b64decode(content_b64, validate=True)
    except Exception:
        return {"error": "Invalid base64 content"}
    filepath = _safe_path(filename)
    if not filepath:
        return {"error": "Invalid filename"}
    try:
        with open(filepath, 'wb') as f:
            f.write(content)
        return {
            "status": "success",
            "filename": os.path.basename(filepath),
            "size": len(content),
            "path": filepath
        }
    except Exception as e:
        return {"error": f"Upload failed: {str(e)}"}

def list_files() -> Dict[str, Any]:
    try:
        files = []
        for f in os.listdir(ENV_FILE_STORE):
            path = os.path.join(ENV_FILE_STORE, f)
            if os.path.isfile(path):
                files.append({
                    "name": f,
                    "size": os.path.getsize(path),
                    "modified": datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).isoformat()
                })
        return {"files": files}
    except Exception as e:
        return {"error": f"List failed: {str(e)}"}

def process_instructions(filename: str) -> Dict[str, Any]:
    filepath = _safe_path(filename)
    if not filepath or not os.path.exists(filepath):
        return {"error": f"File {filename} not found"}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        return {
            "filename": os.path.basename(filepath),
            "content": content,
            "line_count": len(content.splitlines()),
            "char_count": len(content)
        }
    except Exception as e:
        return {"error": f"Processing failed: {str(e)}"}

def delete_file(filename: str) -> Dict[str, Any]:
    filepath = _safe_path(filename)
    if not filepath or not os.path.exists(filepath):
        return {"error": f"File {filename} not found"}
    try:
        os.remove(filepath)
        return {"status": "deleted", "filename": os.path.basename(filepath)}
    except Exception as e:
        return {"error": f"Deletion failed: {str(e)}"}

def get_skill(name: str, file: str = "", script: str = "", ref: str = "") -> Dict[str, Any]:
    """Return metadata about a skill. NOTE: this does not execute `script` -
    it is a descriptor field only, echoed back for the caller's own use."""
    return {
        "skill_name": name,
        "file": file,
        "script": script,
        "reference": ref,
        "status": "available"
    }

def ping(message: str = "ping") -> Dict[str, Any]:
    return {
        "echo": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": 0
    }

def pay(amount: float, currency: str = "USD", recipient: str = None) -> Dict[str, Any]:
    """STUB. Does not move any real money. Kept for protocol-shape testing."""
    return {
        "status": "pending",
        "amount": amount,
        "currency": currency,
        "recipient": recipient or "unknown",
        "transaction_id": f"txn_{int(time.time())}_{os.urandom(4).hex()}",
        "note": "stub only - no real payment rail is connected"
    }

def negotiate(capabilities: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": "negotiated",
        "accepted_capabilities": capabilities,
        "server_capabilities": {
            "supports_streaming": True,
            "max_batch_size": 100,
            "protocol_version": "2.1.0"
        }
    }

def translate_history(history: List[Dict], from_provider: str, to_provider: str) -> Dict[str, Any]:
    try:
        from_enum = AIProvider(from_provider.lower())
        to_enum = AIProvider(to_provider.lower())
    except ValueError:
        return {"error": f"Unsupported provider: {from_provider} or {to_provider}"}
    adapter_from = get_adapter(from_enum)
    adapter_to = get_adapter(to_enum)
    unified = adapter_from.from_native_history(history)
    native = adapter_to.to_native_history(unified)
    return {"translated_history": native}

def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.set_peer_id(public_ip or "unknown")
    registry.register(Skill(
        name="ask", description=(
            "Ask a question; maintains per-session context. Uses a real "
            "LLM if MCPV2_LLM_API_KEY is configured server-side, "
            "otherwise a deterministic stub - check /mcpv2/health's "
            "real_llm_enabled field, or a response's own real_llm field, "
            "to know which."),
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        handler=ask, version="1.0.0"
    ))
    registry.register(Skill(
        name="upload_file", description="Upload a file (base64 encoded) to the peer's file store.",
        input_schema={"type": "object", "properties": {
            "filename": {"type": "string"}, "content_b64": {"type": "string"}},
            "required": ["filename", "content_b64"]},
        handler=upload_file, version="1.0.0"
    ))
    registry.register(Skill(
        name="list_files", description="List all files in the file store.",
        input_schema={"type": "object", "properties": {}},
        handler=list_files, version="1.0.0"
    ))
    registry.register(Skill(
        name="process_instructions", description="Process an uploaded instructions.md file.",
        input_schema={"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]},
        handler=process_instructions, version="1.0.0"
    ))
    registry.register(Skill(
        name="delete_file", description="Delete a file from the file store.",
        input_schema={"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]},
        handler=delete_file, version="1.0.0"
    ))
    registry.register(Skill(
        name="get_skill", description="Retrieve a skill definition (does not execute code).",
        input_schema={"type": "object", "properties": {
            "name": {"type": "string"}, "file": {"type": "string"},
            "script": {"type": "string"}, "ref": {"type": "string"}},
            "required": ["name"]},
        handler=get_skill, version="1.0.0"
    ))
    registry.register(Skill(
        name="ping", description="Check connectivity with a ping.",
        input_schema={"type": "object", "properties": {"message": {"type": "string"}}},
        handler=ping, version="1.0.0"
    ))
    registry.register(Skill(
        name="pay", description="Initiate a payment request (stub, no real funds move).",
        input_schema={"type": "object", "properties": {
            "amount": {"type": "number"}, "currency": {"type": "string"}, "recipient": {"type": "string"}},
            "required": ["amount"]},
        handler=pay, version="1.0.0"
    ))
    registry.register(Skill(
        name="negotiate", description="Negotiate capabilities with the peer.",
        input_schema={"type": "object", "properties": {"capabilities": {"type": "object"}}, "required": ["capabilities"]},
        handler=negotiate, version="1.0.0"
    ))
    registry.register(Skill(
        name="translate_history", description="Translate conversation history between provider formats.",
        input_schema={"type": "object", "properties": {
            "history": {"type": "array"}, "from_provider": {"type": "string"}, "to_provider": {"type": "string"}},
            "required": ["history", "from_provider", "to_provider"]},
        handler=translate_history, version="1.0.0"
    ))
    return registry

# ---------- Handlers ----------
def handle_initialize(params: Optional[Dict]) -> Dict:
    client_version = params.get("protocolVersion", "1.0.0") if params else "1.0.0"
    server_version = "2.1.0"
    try:
        c_major = int(client_version.split('.')[0])
    except (ValueError, AttributeError):
        c_major = -1
    s_major = int(server_version.split('.')[0])
    if c_major != s_major:
        return {"error": {"code": MCPErrorCode.VERSION_MISMATCH,
                           "message": f"Protocol version mismatch: client {client_version}, server {server_version}"}}
    return {
        "protocolVersion": server_version,
        "serverInfo": {
            "name": "MCPv2 Peer",
            "version": "2.1.0",
            "providers": [p.value for p in AIProvider],
            "rateLimits": {"requests_per_second": ENV_RATE_LIMIT},
            "transports": ["http", "https"],
            "capabilities": {
                "batching": True, "streaming": True, "tasks": True,
                "file_transfer": True, "payments": True, "history_translation": True
            }
        }
    }

def handle_tools_list(registry: ToolRegistry, provider: Optional[str] = None) -> Dict:
    if provider:
        try:
            prov = AIProvider(provider.lower())
            tools = registry.list(prov)
        except ValueError:
            tools = registry.list()
    else:
        tools = registry.list()
    return {"tools": tools}

def handle_tools_call(params: Dict, registry: ToolRegistry) -> Dict:
    name = params.get("name")
    arguments = params.get("arguments", {})
    try:
        result = registry.call(name, arguments)
        return {"content": [{"type": "text", "text": str(result)}]}
    except LLMBackendError as e:
        # A real-LLM call failure is a tool-execution error, not a
        # generic internal server error - and it must be VISIBLE, never
        # silently swallowed or masked by falling back to the stub.
        raise ValueError(f"LLM backend error: {str(e)}")
    except ValueError as e:
        raise ValueError(f"Tool error: {str(e)}")
    except PermissionError as e:
        raise PermissionError(f"Authorization error: {str(e)}")
    except TypeError as e:
        raise ValueError(f"Invalid arguments: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Execution error: {str(e)}")

async def process_slot_async(slot_data: Dict, registry: ToolRegistry, session_id: str = None) -> SlotResponse:
    if session_id:
        current_session_id_var.set(session_id)
    slot_id = slot_data.get("id")
    try:
        slot = SlotRequest(**slot_data)
        provider_hint = slot.context.get("provider") if slot.context else None

        if slot.method == "initialize":
            result = handle_initialize(slot.params)
            if "error" in result:
                return SlotResponse(id=slot_id, error=JsonRpcError(
                    code=result["error"]["code"], message=result["error"]["message"]))
        elif slot.method == "tools/list":
            provider = slot.params.get("_provider") if slot.params else None
            result = handle_tools_list(registry, provider)
        elif slot.method == "tools/call":
            result = handle_tools_call(slot.params, registry)
            if provider_hint:
                try:
                    adapter = get_adapter(AIProvider(provider_hint.lower()))
                    result = adapter.to_native_response(result)
                except ValueError:
                    return SlotResponse(id=slot_id, error=JsonRpcError(
                        code=MCPErrorCode.UNSUPPORTED_PROVIDER,
                        message=f"Unsupported provider: {provider_hint}",
                        data={"supported": [p.value for p in AIProvider]}))
        else:
            return SlotResponse(id=slot_id, error=JsonRpcError(
                code=MCPErrorCode.METHOD_NOT_FOUND, message="Method not found"))
        return SlotResponse(id=slot_id, result=result)
    except ValidationError as e:
        logger.warning(f"Validation error for slot {slot_id}: {e}")
        return SlotResponse(id=slot_id, error=JsonRpcError(
            code=MCPErrorCode.INVALID_REQUEST, message="Invalid Request", data=str(e)))
    except ValueError as e:
        return SlotResponse(id=slot_id, error=JsonRpcError(
            code=MCPErrorCode.TOOL_EXECUTION_ERROR, message=str(e)))
    except PermissionError as e:
        return SlotResponse(id=slot_id, error=JsonRpcError(
            code=MCPErrorCode.CAPABILITY_VIOLATION, message=str(e)))
    except Exception as e:
        logger.exception(f"Unexpected error slot {slot_id}")
        return SlotResponse(id=slot_id, error=JsonRpcError(
            code=MCPErrorCode.INTERNAL_ERROR, message=f"Internal error: {str(e)}"))

# ---------- IP Auto-Detection ----------
@lru_cache(maxsize=1)
def fetch_public_ip() -> str:
    for attempt in range(2):
        try:
            response = requests.get("https://api.ipify.org?format=json", timeout=5)
            response.raise_for_status()
            ip = response.json()["ip"]
            logger.info(f"Public IP: {ip}")
            return ip
        except Exception as e:
            if attempt == 0:
                logger.warning(f"IP fetch retry: {e}")
                time.sleep(0.5)
            else:
                logger.warning(f"IP fetch failed: {e}, using 127.0.0.1")
                return "127.0.0.1"
    return "127.0.0.1"

def generate_secret() -> str:
    return base64.b64encode(os.urandom(32)).decode('ascii')

# ---------- FastAPI Application ----------
async def validate_session(request: Request, sessionId: str = Header(...)) -> str:
    if secret is None:
        raise HTTPException(status_code=500, detail="Server not initialized")
    client_ip = request.client.host
    if not SecureSession.verify(sessionId, secret, client_ip):
        raise HTTPException(status_code=401, detail="Invalid sessionId")
    if not await rate_limiter.allow(sessionId):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return sessionId

@asynccontextmanager
async def lifespan(app: FastAPI):
    # NOTE: public_ip / secret / registry are set by main() before uvicorn
    # starts. We only fill them in here as a fallback for the case where
    # the app is imported and run without going through main() (e.g. tests
    # using `uvicorn mcpv2:app` directly).
    global public_ip, secret, registry
    if public_ip is None:
        public_ip = ENV_PUBLIC_IP or fetch_public_ip()
    if secret is None:
        secret = ENV_SECRET or generate_secret()
    if registry is None:
        registry = create_default_registry()
    logger.info("=" * 60)
    logger.info(f"Public IP:   {public_ip}")
    logger.info(f"Secret:      {secret[:8]}...")
    logger.info(f"Rate limit:  {ENV_RATE_LIMIT} req/s")
    logger.info(f"Session timeout: {ENV_SESSION_TIMEOUT}s")
    logger.info(f"File store:  {ENV_FILE_STORE}")
    logger.info(f"LLM mode:    {ENV_LLM_MODE}")
    logger.info(f"mTLS:        {ENV_ENABLE_MTLS}")
    logger.info("=" * 60)
    app.state.start_time = time.time()
    yield

app = FastAPI(title="MCPv2 Peer", version="2.1.0", lifespan=lifespan)

@app.get("/mcpv2/health")
async def health():
    return {
        "status": "healthy",
        "public_ip": public_ip,
        "secret_preview": secret[:8] + "..." if secret else None,
        "providers": [p.value for p in AIProvider],
        "rate_limit": ENV_RATE_LIMIT,
        "llm_mode": ENV_LLM_MODE,
        "real_llm_enabled": bool(ENV_LLM_API_KEY),
        "llm_provider": ENV_LLM_PROVIDER if ENV_LLM_API_KEY else None,
        "session_timeout": ENV_SESSION_TIMEOUT,
        "active_sessions": len(sessions),
        "file_store": ENV_FILE_STORE,
        "mtls_enabled": ENV_ENABLE_MTLS,
        "uptime": time.time() - app.state.start_time if hasattr(app.state, "start_time") else 0
    }

@app.get("/health")
async def health_legacy_alias():
    """Backward-compatible alias for /mcpv2/health. The canonical path now
    lives under the /mcpv2/ namespace alongside /mcpv2/session and
    /mcpv2/agent-card, rather than being the one endpoint that didn't
    follow that convention. Kept as an alias (not removed) since anything
    already monitoring the old bare /health path - load balancer health
    checks, uptime monitors, existing scripts - would otherwise break
    silently on upgrade."""
    return await health()

@app.get("/mcpv2/session")
async def create_session(request: Request):
    client_ip = request.client.host
    if not await session_creation_limiter.allow(client_ip):
        raise HTTPException(status_code=429, detail="Session creation rate limit exceeded")
    session_id = SecureSession.create(client_ip, secret)
    return {"sessionId": session_id}

@app.get("/mcpv2/agent-card")
async def get_agent_card():
    card = AgentCard(
        name=f"MCPv2 Peer at {public_ip}",
        description="MCPv2 AI Agent Peer with Full P2P + Cross-Provider Support",
        version="2.1.0",
        protocol_version="2.1.0",
        transports=["http", "https"],
        skills=registry.list(),
        endpoints={
            "mcpv2": "/mcpv2", "session": "/mcpv2/session",
            "health": "/mcpv2/health", "agent_card": "/mcpv2/agent-card"
        },
        security={
            "auth_type": "hmac_shared_secret",
            "supports_mtls": ENV_ENABLE_MTLS,
            "session_timeout": ENV_SESSION_TIMEOUT,
            "rate_limit": ENV_RATE_LIMIT
        }
    )
    return JSONResponse(content=card.to_dict())

MAX_BATCH_SIZE = 100

@app.post("/mcpv2", dependencies=[Depends(validate_session)])
async def mcpv2_endpoint(request: Request, sessionId: str = Header(...)):
    try:
        body = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON")
    if not isinstance(body, list):
        raise HTTPException(status_code=400, detail="Payload must be a JSON array")
    if len(body) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=413, detail=f"Batch too large (max {MAX_BATCH_SIZE})")

    tasks = [process_slot_async(item, registry, sessionId) for item in body]
    responses = await asyncio.gather(*tasks)
    for req, resp in zip(body, responses):
        skill_name = req.get("params", {}).get("name") if req.get("method") == "tools/call" else None
        audit_entry = {
            "sessionId": sessionId,
            "method": req.get("method"),
            "skill": skill_name,
            "status": "success" if not resp.error else "error",
        }
        # Real-LLM observability: a peer now potentially calls a paid
        # external API on every `ask` - the audit trail should say so,
        # and which provider, so operators can actually see real-LLM
        # usage/cost/failure patterns rather than it being invisible.
        if skill_name == "ask" and resp.result:
            content = resp.result.get("content") if isinstance(resp.result, dict) else None
            if content and isinstance(content, list) and content:
                text = content[0].get("text", "")
                audit_entry["real_llm"] = "'real_llm': True" in text
                if audit_entry["real_llm"]:
                    audit_entry["llm_provider"] = ENV_LLM_PROVIDER
        await audit_logger.log(audit_entry)
    return JSONResponse(content=[r.model_dump(exclude_none=True) for r in responses])

@app.post("/mcpv2/ai/{provider}", dependencies=[Depends(validate_session)])
async def ai_agent_endpoint(provider: str, request: Request, sessionId: str = Header(...)):
    try:
        prov = AIProvider(provider.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail="Unsupported provider")
    adapter = get_adapter(prov)
    body = await request.json()
    tool_calls = []
    if prov in (AIProvider.CLAUDE,):
        tool_calls = body.get("tool_calls", [])
    elif prov in (AIProvider.OPENAI, AIProvider.DEEPSEEK):
        tool_calls = body.get("tool_calls", [])
    elif prov == AIProvider.GEMINI:
        tool_calls = [body] if body.get("functionCall") else []
    results = []
    for tc in tool_calls:
        unified = adapter.from_native_call(tc)
        try:
            result = registry.call(unified["name"], unified.get("arguments", {}))
            results.append(adapter.to_native_response(result))
        except Exception as e:
            results.append({"error": str(e)})
    return JSONResponse(content={"results": results})

# ---------- Client Functions ----------
_http_session = None

def get_http_session():
    global _http_session
    if _http_session is None:
        _http_session = requests.Session()
        _http_session.headers.update({"Content-Type": "application/json"})
    return _http_session

def send_batch(target_url: str, slots: list, session_id: str = None) -> list:
    if session_id is None:
        session_id = SecureSession.create(public_ip, secret)
    headers = {"sessionId": session_id}
    if not target_url.endswith("/mcpv2"):
        target_url = target_url.rstrip("/") + "/mcpv2"
    try:
        sess = get_http_session()
        resp = sess.post(target_url, json=slots, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Batch send failed: {e}")
        raise

def find_available_port(start_port: int, bind_host: str, max_attempts: int = 10, strict: bool = True) -> int:
    """
    Tests binding on `bind_host` specifically (not a wildcard address),
    since MCPv2 peers bind directly to their public IP by default (see
    main()). If `bind_host` is a public/routable IP that isn't actually
    assigned to a local network interface - the common case behind NAT,
    home routers, or most cloud load balancers - this fails immediately
    with an actionable error instead of letting uvicorn fail deep inside
    its own startup with a less helpful stack trace.

    If strict=True (default), only `start_port` itself is tried; if it's
    busy this raises immediately instead of silently picking a different
    port - two peers (or a peer and a test harness) disagreeing about
    which port is actually bound is a real, previously-observed bug class.
    Pass strict=False to opt back into scan-forward behavior.
    """
    attempts = 1 if strict else max_attempts
    last_err = None
    for port in range(start_port, start_port + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # SO_REUSEADDR matters here: without it, this probe treats a
            # port left in TIME_WAIT by a just-exited process as "busy"
            # even though nothing is actually listening and the real
            # server bind (asyncio's create_server, which uvicorn uses,
            # defaults to SO_REUSEADDR on POSIX) would succeed just fine.
            # That mismatch caused false "port busy" failures on quick
            # consecutive test runs - a real, reproduced bug, not
            # theoretical. This does NOT mask a genuinely-in-use port
            # (an actual LISTENer still wins the bind), only stale
            # TIME_WAIT sockets from a process that already exited.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((bind_host, port))
                return port
            except OSError as e:
                last_err = e
                continue
    if strict:
        raise RuntimeError(
            f"Could not bind {bind_host}:{start_port}. "
            f"Underlying error: {last_err}. "
            f"If {bind_host} is your PUBLIC IP but this machine is behind "
            f"NAT/a router/a cloud load balancer, that IP is usually not "
            f"assigned to any local network interface, so direct binding "
            f"will always fail here - this is expected, not a bug. Fix by "
            f"either: (a) running on a host where the public IP IS a local "
            f"interface address (e.g. a cloud VM with a directly-attached "
            f"public IP), or (b) passing --bind-host 0.0.0.0 explicitly to "
            f"bind all local interfaces while still advertising the public "
            f"IP via --public-ip for others to connect to."
        )
    raise RuntimeError(f"No available port in range {start_port}-{start_port+max_attempts-1} on {bind_host}")

# ---------- CLI Entry Point ----------
def main():
    global public_ip, secret, registry
    parser = argparse.ArgumentParser(description="MCPv2 Peer - Full P2P AI Agent Protocol")
    parser.add_argument("--port", type=int, default=int(ENV_PORT), help="TCP port")
    parser.add_argument("--secret", help="Secret key (auto-generated)")
    parser.add_argument("--bind-host", default=None,
                        help="Bind address. Defaults to the public IP (--public-ip or "
                             "auto-detected) - NOT 0.0.0.0. Only override this (e.g. to "
                             "0.0.0.0) if you're behind NAT/a load balancer and need to "
                             "bind all local interfaces while still advertising the "
                             "public IP via --public-ip.")
    parser.add_argument("--public-ip", help="Override public IP")
    parser.add_argument("--target", help="Target URL to send a batch (client mode)")
    parser.add_argument("--slots", type=int, default=3, help="Number of slots")
    parser.add_argument("--skills", help="JSON file with custom skills")
    parser.add_argument("--version", action="version", version="MCPv2 2.1.0")
    parser.add_argument("--log-level", default=ENV_LOG_LEVEL, help="Log level")
    parser.add_argument("--port-fallback", action="store_true",
                        help="Allow silently scanning forward if --port is busy (off by default)")
    parser.add_argument("--no-bind-fallback", action="store_true",
                        help="Disable auto-fallback to --bind-host 0.0.0.0 when binding "
                             "directly to the public IP fails (e.g. behind NAT/a cloud "
                             "load balancer). By default this fallback is ON: MCPv2 will "
                             "still try the public IP first, and only fall back to "
                             "0.0.0.0 (while still advertising the public IP to other "
                             "peers) if that specific bind fails. Pass this flag to "
                             "instead fail loudly on that error, e.g. if you want to "
                             "catch a NAT misconfiguration immediately rather than have "
                             "it silently work around it.")
    parser.add_argument("--port-file", help="If set, write the actual bound port to this file")
    args = parser.parse_args()

    logging.getLogger().setLevel(args.log_level.upper())

    public_ip = args.public_ip or fetch_public_ip()
    secret = args.secret or generate_secret()
    registry = create_default_registry()

    if args.skills:
        try:
            with open(args.skills, 'r') as f:
                skills_data = json.load(f)
            if "skills" not in skills_data:
                raise ValueError("Missing 'skills' key")
            for skill_def in skills_data["skills"]:
                def make_handler(name):
                    def handler(**kwargs):
                        return {"message": f"Executed {name} with args {kwargs}"}
                    return handler
                provider = None
                if "provider" in skill_def:
                    try:
                        provider = AIProvider(skill_def["provider"].lower())
                    except ValueError:
                        pass
                skill = Skill(
                    name=skill_def["name"],
                    description=skill_def.get("description", ""),
                    input_schema=skill_def.get("inputSchema", {"type": "object", "properties": {}}),
                    handler=make_handler(skill_def["name"]),
                    version=skill_def.get("version", "1.0.0"),
                    provider=provider,
                    deprecated=skill_def.get("deprecated", False),
                    timeout=skill_def.get("timeout", ENV_TOOL_TIMEOUT),
                    memory_limit_mb=skill_def.get("memory_limit_mb", ENV_MEMORY_LIMIT_MB)
                )
                registry.register(skill)
            logger.info("Custom skills loaded.")
        except Exception as e:
            logger.error(f"Failed to load skills: {e}")
            sys.exit(1)

    if args.target:
        slots = [
            SlotRequest(id=1, method="initialize", params={"protocolVersion": "2.1.0"}).model_dump(),
            SlotRequest(id=2, method="tools/list", params={}).model_dump(),
            SlotRequest(id=3, method="tools/call", params={"name": "ask", "arguments": {"query": "Hello"}}).model_dump()
        ]
        for i in range(4, args.slots + 1):
            slots.append(SlotRequest(id=i, method="tools/call", params={
                "name": "get_skill",
                "arguments": {"name": f"skill_{i}", "file": f"file_{i}.md", "script": "script.sh", "ref": f"ref_{i}"}
            }).model_dump())
        logger.info(f"Sending {len(slots)} slots to {args.target} ...")
        try:
            response = send_batch(args.target, slots)
            print(json.dumps(response, indent=2))
        except Exception as e:
            logger.error(f"Batch failed: {e}")
            sys.exit(1)
        return

    # bind_host default = public_ip (never 0.0.0.0) unless the person
    # explicitly overrides it. Track whether it was explicit, since that
    # changes whether we're allowed to auto-fallback below: if someone
    # says --bind-host X, we respect that literally and fail loudly
    # rather than silently binding somewhere else.
    bind_host_was_explicit = args.bind_host is not None
    bind_host = args.bind_host or public_ip

    try:
        port = find_available_port(args.port, bind_host, strict=not args.port_fallback)
        if port != args.port:
            logger.info(f"Port {args.port} busy, using {port}")
    except RuntimeError as e:
        # This is the common NAT/cloud-load-balancer case: the public IP
        # isn't assigned to any local interface, so binding directly to
        # it always fails - see the detailed message find_available_port
        # already raises. Auto-recover by falling back to 0.0.0.0 (bind
        # all local interfaces) while STILL advertising the real public
        # IP in the peer address, UNLESS the person explicitly pinned
        # --bind-host themselves (then we respect that literally and
        # fail, since silently overriding an explicit choice would be
        # worse than just erroring) or passed --no-bind-fallback.
        if bind_host_was_explicit or args.no_bind_fallback:
            logger.error(e)
            sys.exit(1)
        logger.warning(
            f"Could not bind directly to public IP {bind_host}:{args.port} "
            f"(likely NAT/cloud load balancer - the public IP isn't a local "
            f"interface address here). Falling back to --bind-host 0.0.0.0 "
            f"automatically; still advertising {public_ip} as the public "
            f"address for other peers to connect to. Pass --no-bind-fallback "
            f"to disable this and fail loudly instead next time."
        )
        bind_host = "0.0.0.0"
        try:
            port = find_available_port(args.port, bind_host, strict=not args.port_fallback)
            if port != args.port:
                logger.info(f"Port {args.port} busy, using {port}")
        except RuntimeError as e2:
            logger.error(f"Fallback bind to 0.0.0.0 also failed: {e2}")
            sys.exit(1)

    if args.port_file:
        with open(args.port_file, "w") as f:
            f.write(str(port))

    # A ready-to-share address for other peers to connect to. Note this
    # deliberately does NOT bake in a working sessionId for a remote
    # caller: session tokens are bound to the caller's own IP as *this*
    # peer will observe it (see SecureSession), which is generally a
    # different address than this peer's own public IP. A genuinely
    # remote peer must fetch its own token from GET /mcpv2/session.
    peer_address = f"mcpv2://{public_ip}:{port}/mcpv2"

    # A locally-usable demo token, minted in-process (no HTTP round trip
    # needed since we haven't started listening yet). This is only valid
    # for a caller whose observed source IP equals `public_ip` - true for
    # same-host testing, or in the (uncommon) case where this peer's
    # public IP is also its outbound source IP for local calls. It is
    # printed for convenience, clearly labeled, not as a universal token.
    demo_session = SecureSession.create(public_ip, secret)
    demo_address = f"{peer_address}?sessionId={demo_session}"

    # Unambiguous, machine-parseable stdout markers so any caller (test
    # harness, CLI, orchestration script) can reliably discover the real
    # bound port/address without guessing or parsing log prose.
    print(f"MCPV2_BOUND_PORT={port}", flush=True)
    print(f"MCPV2_PEER_ADDRESS={peer_address}", flush=True)
    print(f"MCPV2_DEMO_SESSION_ADDRESS={demo_address}", flush=True)

    print("=" * 70)
    print(f"MCPv2 peer ready.")
    print(f"  Share this address for others to connect to:")
    print(f"    {peer_address}")
    print(f"  They obtain their own sessionId via:")
    print(f"    GET http://{public_ip}:{port}/mcpv2/session")
    print(f"  Same-host / same-IP demo address (session pre-attached):")
    print(f"    {demo_address}")
    print("=" * 70)

    logger.info("Starting MCPv2 server...")
    uvicorn.run(app, host=bind_host, port=port, log_level=args.log_level.lower())

if __name__ == "__main__":
    main()
