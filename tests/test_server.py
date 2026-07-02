"""Tests for MCP DeepInfra server initialization and tool listing."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


def test_server_starts_and_lists_tools_without_key():
    """The server must start and answer tools/list even when no API key is configured.

    Regression test: the server previously raised at import time when the key was missing,
    which crashed startup and blocked tools/list entirely.
    """
    project_root = Path(__file__).parent.parent
    env = {k: v for k, v in os.environ.items()
           if k not in ("DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY")}
    env["PYTHONPATH"] = str(project_root / "src")

    proc = subprocess.Popen(
        [sys.executable, "-m", "mcp_deepinfra.server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=str(project_root), env=env,
    )
    try:
        # If the server crashed at import, it would have exited by now.
        time.sleep(0.5)
        assert proc.poll() is None, "server exited during startup without an API key"

        def rpc(method, params=None, req_id=None):
            msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
            if req_id is not None:
                msg["id"] = req_id
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()

        rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "1"}}, req_id=1)
        rpc("notifications/initialized")
        rpc("tools/list", req_id=2)

        deadline = time.monotonic() + 15
        tools_result = None
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if line == "":
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("id") == 2:
                tools_result = msg
                break

        assert tools_result is not None, "no tools/list response without a key"
        assert "result" in tools_result, tools_result
        names = {t["name"] for t in tools_result["result"]["tools"]}
        assert "generate_image" in names and "embeddings" in names
    finally:
        proc.terminate()
        proc.wait()


class TestServerInitialization:
    """Test server initialization and basic functionality."""

    def test_server_initialization(self, mcp_server):
        """Test that the server initializes correctly."""
        # Server is already initialized in the fixture
        # If we get here, initialization was successful
        assert mcp_server is not None

    def test_tools_list(self, mcp_server):
        """Test that the server provides the expected tools."""
        response = mcp_server.send_request("tools/list")

        assert "result" in response
        assert "tools" in response["result"]

        tools = response["result"]["tools"]
        assert isinstance(tools, list)
        assert len(tools) > 0

        # Check that all expected tools are present
        tool_names = {tool["name"] for tool in tools}
        expected_tools = {
            "generate_image",
            "text_generation",
            "embeddings",
            "speech_recognition",
            "zero_shot_image_classification",
            "object_detection",
            "image_classification",
            "text_classification",
            "token_classification",
            "fill_mask"
        }

        assert expected_tools.issubset(tool_names), f"Missing tools: {expected_tools - tool_names}"

        # Verify each tool has required fields
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert isinstance(tool["description"], str)
            assert len(tool["description"]) > 0