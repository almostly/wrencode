"""Exercise a packaged CLI against a local provider fixture and encrypted memory."""

from __future__ import annotations

import base64
import http.server
import json
import os
import pathlib
import queue
import sqlite3
import subprocess
import sys
import tempfile
import threading
from contextlib import closing


def check(executable: pathlib.Path) -> None:
    """Verify native tool results and encrypted persistence without real credentials."""
    executable = executable.resolve()
    token = "PACKAGED-FIXTURE-7391"
    errors: queue.Queue[Exception] = queue.Queue()
    seen: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        """Return the next tool only after checking the preceding tool's actual result."""

        def do_POST(self) -> None:
            """Validate wire requests and drive a write/read/respond round trip."""
            try:
                assert self.path == "/v1/chat/completions"
                assert self.headers["Authorization"] == "Bearer package-fixture"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["max_completion_tokens"] == 128
                assert "max_tokens" not in body
                assert {"memory_write", "memory_read", "respond"} <= {
                    t["function"]["name"] for t in body["tools"]
                }
                results = {
                    m["tool_call_id"]: m["content"]
                    for m in body["messages"]
                    if m["role"] == "tool"
                }
                count = len(results)
                assert count == len(seen) and count <= 2
                if count >= 1:
                    assert json.loads(results["call-0"])["revision"] == 1
                if count == 2:
                    assert json.loads(results["call-1"])["note"]["content"] == token
                name, arguments = [
                    ("memory_write", {"key": "fixture", "content": token}),
                    ("memory_read", {"key": "fixture"}),
                    ("respond", {"token": token}),
                ][count]
                seen.append(count)
                response = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call-{count}",
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
            except Exception as error:
                errors.put(error)
                self.send_error(500, "fixture validation failed")

        def log_message(self, *_: object) -> None:
            """Keep the deterministic fixture quiet."""

    with tempfile.TemporaryDirectory(prefix="wrencode-package-") as temporary:
        root = pathlib.Path(temporary)
        workspace = root / "workspace"
        config = root / "config"
        workspace.mkdir()
        config.mkdir()
        (config / "permissions.json").write_text(
            json.dumps(
                {
                    "allow": ["memory(packaging:*)"],
                    "deny": ["bash(*)", "write(*)", "edit(*)", "fetch(*)", "mcp(*)"],
                }
            )
        )
        key = root / "storage.key"
        key.write_bytes(base64.urlsafe_b64encode(os.urandom(32)))
        key.chmod(0o600)
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {
                "PATH",
                "HOME",
                "USERPROFILE",
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "TMPDIR",
                "LANG",
            }
        }
        env.update(
            BACKEND="tinker",
            MODEL="fixture",
            TINKER_API_KEY="package-fixture",
            TINKER_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
            WRENCODE_CONFIG_DIR=str(config),
            WRENCODE_WORKSPACE=str(workspace),
            WRENCODE_STORAGE_KEY_FILE=str(key),
            WRENCODE_MEMORY_DB=str(root / "notes.db"),
            WRENCODE_MEMORY_NAMESPACE="packaging",
            WRENCODE_STREAM="0",
            WRENCODE_WEB_SEARCH="0",
            MAX_TOKENS="128",
            WRENCODE_HTTP_RETRIES="0",
            WRENCODE_HTTP_TIMEOUT="10",
        )
        schema = {
            "type": "object",
            "properties": {"token": {"type": "string"}},
            "required": ["token"],
        }
        try:
            result = subprocess.run(
                [
                    str(executable),
                    "-p",
                    "Save and read the fixture note, then respond.",
                    "--max-turns",
                    "4",
                    "--output-format",
                    "json",
                    "--json-schema",
                    json.dumps(schema),
                ],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if not errors.empty():
                raise AssertionError(
                    "provider fixture rejected a request"
                ) from errors.get()
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout)["structured_output"] == {"token": token}
            assert seen == [0, 1, 2]
            with closing(sqlite3.connect(root / "notes.db")) as connection:
                value = connection.execute(
                    "SELECT content FROM wrencode_memory_entries"
                ).fetchone()[0]
            assert value.startswith("wrencode:encrypted:v1:")
            for path in root.glob("notes.db*"):
                assert token.encode() not in path.read_bytes(), path.name
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    print(
        "Packaged CLI passed: native tools, decrypted readback, token limit and encrypted storage."
    )


if __name__ == "__main__":
    check(pathlib.Path(sys.argv[1]))
