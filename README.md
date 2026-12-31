# deepseek-mcp-worker

[![CI](https://github.com/sitrumxanh14git/deepseek-mcp-worker/actions/workflows/ci.yml/badge.svg)](https://github.com/sitrumxanh14git/deepseek-mcp-worker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight, dependency-minimal **Model Context Protocol (MCP)** stdio server written in Python that delegates heavy second-opinion architecture reviews, unified diff audits, and concurrent batch analysis to **DeepSeek** (or any OpenAI-compatible API gateway).

## Features

- **Zero heavy MCP SDK overhead:** Pure JSON-RPC 2.0 over newline-delimited `stdio` (`MCP 2024-11-05` / `2025-03-26`).
- **5 Built-in Tools:**
  - `deepseek_health` — Verifies `.env` configuration and `/models` reachability without spending chat tokens.
  - `deepseek_second_opinion` — Independent architecture/plan critique with optional local read-only file context.
  - `deepseek_review_diff` — Focused audit for concurrency bugs, edge cases, resource leaks, and security flaws.
  - `deepseek_batch_audit` — Bounded-concurrency async batch inspection across up to 20 files/tasks.
  - `deepseek_offload` — Offload boilerplate generation, log parsing, or long-text synthesis.
- **Safe Key Handling & Rotation:** Reads keys strictly from `.env` (never hardcoded), masks secrets in diagnostics, and blocks writes to protected system directories.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY
python server.py
```

## MCP Client Configuration Example

```json
{
  "mcpServers": {
    "deepseek-worker": {
      "command": "python",
      "args": ["/path/to/deepseek-mcp-worker/server.py"]
    }
  }
}
```

## Running Tests

```bash
pytest -v
```
