import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server


def test_tools_schema_valid():
    assert isinstance(server.TOOLS, list)
    names = [t["name"] for t in server.TOOLS]
    assert "deepseek_health" in names
    assert "deepseek_second_opinion" in names
    assert "deepseek_review_diff" in names
    assert "deepseek_batch_audit" in names
    for tool in server.TOOLS:
        assert "description" in tool
        assert tool["inputSchema"]["type"] == "object"


def test_server_metadata():
    assert server.SERVER_INFO["name"] == "deepseek-worker"
    assert server.MAX_BATCH_ITEMS >= 10
    assert server.MAX_CONTEXT_FILE_BYTES > 0


def test_blocked_write_prefixes_defined():
    prefixes = [p.lower() for p in server.BLOCKED_WRITE_PREFIXES]
    assert any("windows" in p for p in prefixes)
