"""
Local MCP Stdio Server: deepseek-worker
Exposes DeepSeek (or any OpenAI-compatible DeepSeek endpoint) as a parallel
second-opinion, diff-review, and async batch-audit worker for Antigravity.

Transport: JSON-RPC 2.0 over newline-delimited stdio (MCP 2024-11-05 / 2025-03-26).
Dependencies: Python 3.12+, httpx, python-dotenv (no heavy SDK required).
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

SERVER_INFO = {
    "name": "deepseek-worker",
    "version": "1.1.0",
}

MAX_CONTEXT_FILE_BYTES = 48_000
MAX_TOTAL_CONTEXT_BYTES = 160_000
MAX_BATCH_ITEMS = 20

BLOCKED_WRITE_PREFIXES = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata",
    r"c:\program files (x86)\common files",
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "deepseek_health",
        "description": (
            "Verify DeepSeek MCP server configuration (.env), masked API key presence, "
            "base URL, and live /models endpoint reachability without spending chat tokens."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe_models": {
                    "type": "boolean",
                    "description": "Query GET /models to verify live auth & network (default true).",
                    "default": True,
                }
            },
        },
    },
    {
        "name": "deepseek_second_opinion",
        "description": (
            "Ask DeepSeek for an independent architecture/plan/code second opinion or deep "
            "reasoning check. Supports deepseek-reasoner (deep) or deepseek-chat (fast) "
            "and can attach local context files directly from disk."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The question, plan, or problem statement for DeepSeek to critique or solve.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["reasoner", "chat"],
                    "description": "'reasoner' uses deep reasoning (effort=high), 'chat' uses fast mode (effort=low).",
                    "default": "reasoner",
                },
                "effort": {
                    "type": "string",
                    "enum": ["low", "high", "max"],
                    "description": "Optional explicit reasoning_effort override for DeepSeek-V4.1-Flash-1214.",
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of absolute file paths to include as read-only context.",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional custom system role prompt.",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Override max output tokens (capped at 8192).",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "deepseek_review_diff",
        "description": (
            "Independent code/diff audit by DeepSeek focusing on logic bugs, edge cases, "
            "race conditions, resource leaks, and security issues."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff_or_code": {
                    "type": "string",
                    "description": "Unified git diff or source code snippet to review.",
                },
                "goal": {
                    "type": "string",
                    "description": "Brief description of what the change is supposed to achieve.",
                },
                "focus": {
                    "type": "string",
                    "description": "Optional audit focus (e.g. 'concurrency, memory safety, edge cases').",
                    "default": "bugs, edge cases, security, performance",
                },
                "mode": {
                    "type": "string",
                    "enum": ["reasoner", "chat"],
                    "default": "reasoner",
                },
            },
            "required": ["diff_or_code"],
        },
    },
    {
        "name": "deepseek_batch_audit",
        "description": (
            "Run DeepSeek in parallel across multiple independent items/snippets/files "
            "using async fan-out (bounded concurrency). Ideal for bulk review or extraction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "instruction": {
                    "type": "string",
                    "description": "Shared audit/analysis instruction applied to every item.",
                },
                "items": {
                    "type": "array",
                    "description": "List of items (each has 'id' and either 'content' or 'file_path'). Max 20 items.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "content": {"type": "string"},
                            "file_path": {"type": "string"},
                        },
                        "required": ["id"],
                    },
                },
                "mode": {
                    "type": "string",
                    "enum": ["chat", "reasoner"],
                    "default": "chat",
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 1500,
                },
            },
            "required": ["instruction", "items"],
        },
    },
    {
        "name": "deepseek_offload",
        "description": (
            "Quota-saver delegation tool: offload heavy code generation, refactoring, "
            "long-file summarization, or boilerplate writing to FPT DeepSeek-V4.1-Flash-1214. "
            "Can read context_files directly from disk and optionally write the generated result "
            "directly to output_file (returning only a compact summary to save primary Antigravity quota)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear specification of what to generate, refactor, or summarize.",
                },
                "context_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional absolute paths of existing files for DeepSeek to read directly from disk.",
                },
                "output_file": {
                    "type": "string",
                    "description": (
                        "Optional absolute file path to write the generated output directly to disk "
                        "(creates .bak if overwriting). When set, returns only a compact receipt + preview "
                        "to minimize primary agent token usage."
                    ),
                },
                "strip_fences": {
                    "type": "boolean",
                    "description": "Strip outer ```lang ... ``` markdown fences before writing output_file (default true).",
                    "default": True,
                },
                "mode": {
                    "type": "string",
                    "enum": ["chat", "reasoner"],
                    "description": "'chat' (effort=low, fast/cheap) or 'reasoner' (effort=high, complex logic).",
                    "default": "chat",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Max output tokens (default 6144 for offload, max 8192).",
                    "default": 6144,
                },
            },
            "required": ["task"],
        },
    },
]


def load_cfg() -> dict[str, Any]:
    # Reload .env dynamically so keys can be added/rotated without restarting server
    load_dotenv(ENV_PATH, override=True)
    raw_pool = os.getenv("DEEPSEEK_API_KEYS", "").strip()
    single = os.getenv("DEEPSEEK_API_KEY", "").strip()
    keys: list[str] = []
    for part in raw_pool.split(","):
        k = part.strip()
        if k and k not in keys:
            keys.append(k)
    if single and single not in keys:
        keys.append(single)
    keys = [k for k in keys if is_key_configured(k)]
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://token-api.fpt.ai/v1").strip().rstrip("/")
    default_model = os.getenv("DEEPSEEK_DEFAULT_MODEL", "DeepSeek-V4.1-Flash-1214").strip()
    reasoner_model = os.getenv("DEEPSEEK_REASONER_MODEL", "DeepSeek-V4.1-Flash-1214").strip()
    timeout_s = float(os.getenv("DEEPSEEK_TIMEOUT_S", "180"))
    max_tokens = int(os.getenv("DEEPSEEK_MAX_TOKENS", "4096"))
    max_concurrency = max(1, min(8, int(os.getenv("DEEPSEEK_MAX_CONCURRENCY", "4"))))
    return {
        "api_keys": keys,
        "api_key": keys[0] if keys else "",
        "base_url": base_url,
        "default_model": default_model,
        "reasoner_model": reasoner_model,
        "timeout_s": timeout_s,
        "max_tokens": max_tokens,
        "max_concurrency": max_concurrency,
    }


_KEY_CURSOR = 0


def next_key_order(keys: list[str]) -> list[tuple[int, str]]:
    global _KEY_CURSOR
    if not keys:
        return []
    start = _KEY_CURSOR % len(keys)
    _KEY_CURSOR = (start + 1) % len(keys)
    return [((start + i) % len(keys), keys[(start + i) % len(keys)]) for i in range(len(keys))]


def is_key_configured(key: str) -> bool:
    return bool(key) and "PASTE_YOUR_KEY" not in key and len(key) >= 12


def mask_key(key: str) -> str:
    if not key:
        return "(empty)"
    if "PASTE_YOUR_KEY" in key:
        return "(placeholder — edit .env)"
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}...{key[-4:]}"


def strip_outer_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]) + "\n"
    return text


def is_safe_output_path(path_str: str) -> tuple[bool, str]:
    try:
        resolved = str(Path(path_str).resolve()).lower()
    except Exception as exc:
        return False, f"Invalid path: {exc}"
    for prefix in BLOCKED_WRITE_PREFIXES:
        if resolved.startswith(prefix):
            return False, f"Write blocked for protected path prefix: {prefix}"
    return True, resolved


def read_context_files(paths: list[str]) -> str:
    if not paths:
        return ""
    blocks: list[str] = []
    total_bytes = 0
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            blocks.append(f"--- FILE: {raw} (NOT FOUND) ---")
            continue
        data = p.read_bytes()
        truncated = False
        if len(data) > MAX_CONTEXT_FILE_BYTES:
            data = data[:MAX_CONTEXT_FILE_BYTES]
            truncated = True
        if total_bytes + len(data) > MAX_TOTAL_CONTEXT_BYTES:
            blocks.append(f"--- FILE: {raw} (SKIPPED: total context cap reached) ---")
            continue
        total_bytes += len(data)
        text = data.decode("utf-8", errors="replace")
        note = " [TRUNCATED]" if truncated else ""
        blocks.append(f"--- FILE: {p}{note} ---\n{text}")
    return "\n\n".join(blocks)


async def call_deepseek_chat(
    cfg: dict[str, Any],
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    keys = cfg.get("api_keys") or []
    if not keys:
        return {
            "ok": False,
            "error": (
                f"No valid DEEPSEEK_API_KEYS configured. Open {ENV_PATH} and set "
                "DEEPSEEK_API_KEYS=<key1>,<key2> (changes apply immediately without restart)."
            ),
        }

    url = f"{cfg['base_url']}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max(64, min(8192, max_tokens)),
        "stream": False,
    }
    if reasoning_effort and ("v4.1" in model.lower() or "fpt.ai" in cfg["base_url"].lower()):
        payload["reasoning_effort"] = reasoning_effort
    if temperature is not None and "reasoner" not in model.lower():
        payload["temperature"] = temperature

    attempts: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=cfg["timeout_s"]) as client:
        for k_idx, api_key in next_key_order(keys):
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    return {
                        "ok": True,
                        "key_slot": k_idx,
                        "key_masked": mask_key(api_key),
                        "model": data.get("model", model),
                        "elapsed_ms": elapsed_ms,
                        "finish_reason": choice.get("finish_reason"),
                        "reasoning_content": msg.get("reasoning_content") or "",
                        "content": msg.get("content") or "",
                        "usage": data.get("usage") or {},
                    }
                attempts.append({
                    "key_slot": k_idx,
                    "key_masked": mask_key(api_key),
                    "status": resp.status_code,
                    "elapsed_ms": elapsed_ms,
                    "error": resp.text[:400],
                })
                # Failover on auth/quota/rate-limit/transient upstream errors
                if resp.status_code in (401, 402, 403, 429, 500, 502, 503, 504):
                    continue
                break
            except Exception as exc:
                attempts.append({
                    "key_slot": k_idx,
                    "key_masked": mask_key(api_key),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue

    return {"ok": False, "attempts": attempts}


async def handle_tool_call(name: str, args: dict[str, Any]) -> str:
    cfg = load_cfg()

    if name == "deepseek_health":
        keys = cfg.get("api_keys") or []
        info: dict[str, Any] = {
            "server": SERVER_INFO,
            "env_file": str(ENV_PATH),
            "base_url": cfg["base_url"],
            "default_model": cfg["default_model"],
            "reasoner_model": cfg["reasoner_model"],
            "key_count": len(keys),
            "keys": [],
        }
        if args.get("probe_models", True) and keys:
            async with httpx.AsyncClient(timeout=15.0) as client:
                for idx, k in enumerate(keys):
                    entry: dict[str, Any] = {"slot": idx, "masked": mask_key(k)}
                    t0 = time.perf_counter()
                    try:
                        r = await client.get(
                            f"{cfg['base_url']}/models",
                            headers={"Authorization": f"Bearer {k}"},
                        )
                        entry["status"] = r.status_code
                        entry["ms"] = round((time.perf_counter() - t0) * 1000)
                        if r.status_code == 200:
                            entry["models"] = [m.get("id") for m in (r.json().get("data") or [])][:10]
                        else:
                            entry["error"] = r.text[:200]
                    except Exception as exc:
                        entry["error"] = f"{type(exc).__name__}: {exc}"
                    info["keys"].append(entry)
        else:
            info["keys"] = [{"slot": i, "masked": mask_key(k)} for i, k in enumerate(keys)]
        return json.dumps(info, ensure_ascii=False, indent=2)

    if name == "deepseek_second_opinion":
        prompt = str(args.get("prompt", "")).strip()
        if not prompt:
            return json.dumps({"ok": False, "error": "prompt is required"}, ensure_ascii=False)
        mode = args.get("mode", "reasoner")
        effort = args.get("effort") or ("high" if mode == "reasoner" else "low")
        model = cfg["reasoner_model"] if mode == "reasoner" else cfg["default_model"]
        # Floor reasoner max_tokens >= 4096 so reasoning_tokens never starve final content
        req_max = int(args.get("max_tokens") or cfg["max_tokens"])
        max_tokens = max(req_max, 4096) if mode == "reasoner" else req_max
        sys_prompt = str(
            args.get("system_prompt")
            or (
                "You are an independent principal systems & software engineer acting as a "
                "second-opinion reviewer. Be concise, direct, and adversarial against hidden "
                "bugs, flawed assumptions, and unnecessary complexity. Cite concrete failure modes."
            )
        )
        ctx = read_context_files(args.get("context_files") or [])
        user_msg = f"{prompt}\n\n{ctx}".strip() if ctx else prompt
        res = await call_deepseek_chat(
            cfg,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            model=model,
            max_tokens=max_tokens,
            temperature=0.2,
            reasoning_effort=effort,
        )
        return json.dumps(res, ensure_ascii=False, indent=2)

    if name == "deepseek_review_diff":
        diff_text = str(args.get("diff_or_code", "")).strip()
        if not diff_text:
            return json.dumps({"ok": False, "error": "diff_or_code is required"}, ensure_ascii=False)
        goal = str(args.get("goal", "")).strip()
        focus = str(args.get("focus", "bugs, edge cases, security, performance")).strip()
        mode = args.get("mode", "reasoner")
        effort = "high" if mode == "reasoner" else "low"
        model = cfg["reasoner_model"] if mode == "reasoner" else cfg["default_model"]

        sys_prompt = (
            "You are a strict independent code & diff auditor. Review ONLY real defects: "
            "logic errors, edge cases, concurrency/race conditions, resource leaks, security "
            "issues, and performance regressions. Group findings by [HIGH] / [MEDIUM] / [LOW] "
            "with exact symbol/line references and minimal fix suggestions. If clean, say PASS."
        )
        user_msg = (
            f"Goal: {goal or '(not specified)'}\n"
            f"Audit focus: {focus}\n\n"
            f"--- DIFF / CODE ---\n{diff_text[:120_000]}"
        )
        res = await call_deepseek_chat(
            cfg,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            model=model,
            max_tokens=cfg["max_tokens"],
            temperature=0.1,
            reasoning_effort=effort,
        )
        return json.dumps(res, ensure_ascii=False, indent=2)

    if name == "deepseek_batch_audit":
        instruction = str(args.get("instruction", "")).strip()
        items = args.get("items") or []
        if not instruction or not isinstance(items, list) or not items:
            return json.dumps({"ok": False, "error": "instruction and non-empty items are required"}, ensure_ascii=False)
        items = items[:MAX_BATCH_ITEMS]
        mode = args.get("mode", "chat")
        effort = "high" if mode == "reasoner" else "low"
        model = cfg["reasoner_model"] if mode == "reasoner" else cfg["default_model"]
        max_tokens = int(args.get("max_tokens") or 1500)
        sem = asyncio.Semaphore(cfg["max_concurrency"])

        async def run_one(item: dict[str, Any]) -> dict[str, Any]:
            item_id = str(item.get("id", "unknown"))
            body = str(item.get("content") or "")
            fp = item.get("file_path")
            if not body and fp:
                body = read_context_files([str(fp)])
            if not body:
                return {"id": item_id, "ok": False, "error": "no content or readable file_path"}
            async with sem:
                r = await call_deepseek_chat(
                    cfg,
                    [
                        {"role": "system", "content": "Be concise, structured, and factual."},
                        {"role": "user", "content": f"Instruction: {instruction}\n\nItem [{item_id}]:\n{body[:48_000]}"},
                    ],
                    model=model,
                    max_tokens=max_tokens,
                    temperature=0.1,
                    reasoning_effort=effort,
                )
            return {"id": item_id, **r}

        results = await asyncio.gather(*(run_one(it) for it in items))
        return json.dumps({"ok": True, "count": len(results), "results": results}, ensure_ascii=False, indent=2)

    if name == "deepseek_offload":
        task = str(args.get("task", "")).strip()
        if not task:
            return json.dumps({"ok": False, "error": "task is required"}, ensure_ascii=False)
        mode = args.get("mode", "chat")
        effort = "high" if mode == "reasoner" else "low"
        model = cfg["reasoner_model"] if mode == "reasoner" else cfg["default_model"]
        req_max = int(args.get("max_tokens") or 6144)
        max_tokens = max(req_max, 4096) if mode == "reasoner" else req_max
        output_file = str(args.get("output_file") or "").strip()
        strip_fences = bool(args.get("strip_fences", True))

        if output_file:
            ok_path, path_msg = is_safe_output_path(output_file)
            if not ok_path:
                return json.dumps({"ok": False, "error": path_msg}, ensure_ascii=False)
            sys_prompt = (
                "You are a senior software engineer producing a complete, production-ready file. "
                "Output ONLY the raw file contents with no surrounding explanation, no markdown "
                "prose, and no placeholders/TODOs."
            )
        else:
            sys_prompt = (
                "You are a senior software engineer acting as a concise delegation worker. "
                "Be direct, structured, and compact so the orchestrator consumes minimal tokens."
            )

        ctx = read_context_files(args.get("context_files") or [])
        user_msg = f"Task:\n{task}\n\n{ctx}".strip() if ctx else f"Task:\n{task}"
        res = await call_deepseek_chat(
            cfg,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
            model=model,
            max_tokens=max_tokens,
            temperature=0.15,
            reasoning_effort=effort,
        )
        if not res.get("ok"):
            return json.dumps(res, ensure_ascii=False, indent=2)

        content = res.get("content") or ""
        if output_file:
            if not content.strip():
                return json.dumps({
                    "ok": False,
                    "error": "Model returned empty content (increase max_tokens or use mode='chat').",
                    "finish_reason": res.get("finish_reason"),
                    "usage": res.get("usage"),
                }, ensure_ascii=False, indent=2)
            final_text = strip_outer_code_fences(content) if strip_fences else content
            out_p = Path(output_file)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            bak_made = None
            if out_p.exists():
                bak_p = out_p.with_suffix(out_p.suffix + ".bak")
                bak_p.write_bytes(out_p.read_bytes())
                bak_made = str(bak_p)
            out_p.write_text(final_text, encoding="utf-8")
            lines = final_text.splitlines()
            return json.dumps({
                "ok": True,
                "written_file": str(out_p),
                "backup_file": bak_made,
                "bytes": len(final_text.encode("utf-8")),
                "lines": len(lines),
                "preview_head": "\n".join(lines[:8]),
                "preview_tail": "\n".join(lines[-5:]) if len(lines) > 8 else "",
                "key_slot": res.get("key_slot"),
                "elapsed_ms": res.get("elapsed_ms"),
                "usage": res.get("usage"),
            }, ensure_ascii=False, indent=2)

        # Compact return without verbose reasoning trace when offloading text
        return json.dumps({
            "ok": True,
            "key_slot": res.get("key_slot"),
            "model": res.get("model"),
            "elapsed_ms": res.get("elapsed_ms"),
            "finish_reason": res.get("finish_reason"),
            "content": content,
            "usage": res.get("usage"),
        }, ensure_ascii=False, indent=2)

    return json.dumps({"ok": False, "error": f"Unknown tool: {name}"}, ensure_ascii=False)


_WRITE_LOCK = asyncio.Lock()


async def write_rpc(msg: dict[str, Any]) -> None:
    line = json.dumps(msg, ensure_ascii=False) + "\n"
    async with _WRITE_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


async def handle_rpc(req: dict[str, Any]) -> None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no id and expect no response
    if req_id is None:
        return

    if method == "initialize":
        proto = params.get("protocolVersion") or "2024-11-05"
        await write_rpc({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        })
        return

    if method == "ping":
        await write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {}})
        return

    if method == "tools/list":
        await write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        return

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            text = await handle_tool_call(tool_name, tool_args)
            is_err = False
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    is_err = True
            except Exception:
                pass
        except Exception as exc:
            text = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
            is_err = True
        await write_rpc({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": is_err,
            },
        })
        return

    await write_rpc({
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    })


async def main() -> None:
    loop = asyncio.get_running_loop()
    tasks: set[asyncio.Task[Any]] = set()
    # Read stdin lines in a worker thread for full Windows pipe compatibility
    while True:
        raw = await loop.run_in_executor(None, sys.stdin.readline)
        if not raw:
            break
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            await write_rpc({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            })
            continue
        # Dispatch tool calls concurrently so parallel MCP requests never block each other
        if req.get("method") == "tools/call":
            t = asyncio.create_task(handle_rpc(req))
            tasks.add(t)
            t.add_done_callback(tasks.discard)
        else:
            await handle_rpc(req)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
