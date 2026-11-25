"""Sync adapter: runs MCP servers over stdio and exposes their tools as harness Tools.

The harness is synchronous and the MCP SDK is async, so the async client lives in a
background thread. One task owns every session from open to close.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from migratekit.harness.tools import Tool


def repo_server_params(
    repo_root, project_root=None, writable: list[str] | None = None
) -> list[StdioServerParameters]:
    """Launch parameters for the files and tests servers on one repo.

    writable limits which files the files server lets this client edit.
    """
    cwd = str(project_root or Path.cwd())
    extra = {"files_server": ["--writable", ",".join(writable)] if writable else []}
    return [
        StdioServerParameters(
            command=sys.executable,
            args=["-m", f"migratekit.mcp_servers.{name}", str(repo_root), *extra.get(name, [])],
            cwd=cwd,
            env=dict(os.environ),  # full environment so Docker and PATH are found
        )
        for name in ("files_server", "tests_server")
    ]


class MCPToolHost:
    def __init__(self, servers: list[StdioServerParameters], call_timeout_s: float = 240.0):
        self._servers = servers
        self._timeout = call_timeout_s
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._routes: dict[str, ClientSession] = {}
        self.tools: list[Tool] = []

    # ---- lifecycle ----
    def start(self) -> list[Tool]:
        self._thread = threading.Thread(
            target=lambda: asyncio.run(self._main()), daemon=True, name="mcp-host"
        )
        self._thread.start()
        if not self._ready.wait(timeout=60):
            raise TimeoutError("MCP servers did not start within 60 seconds.")
        if self._error:
            raise RuntimeError(f"Could not start MCP servers: {self._error!r}") from self._error
        return list(self.tools)

    def close(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=10)

    def __enter__(self) -> "MCPToolHost":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- background task ----
    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                for params in self._servers:
                    read, write = await stack.enter_async_context(stdio_client(params))
                    session = await stack.enter_async_context(ClientSession(read, write))
                    await session.initialize()
                    listed = await session.list_tools()
                    for t in listed.tools:
                        if t.name in self._routes:
                            raise ValueError(f"Duplicate tool name: {t.name}")
                        self._routes[t.name] = session
                        self.tools.append(
                            Tool(t.name, t.description or "", t.inputSchema, self._make_fn(t.name))
                        )
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # noqa: BLE001
            self._error = e
        finally:
            self._ready.set()

    # ---- calling a tool from the synchronous harness ----
    def _make_fn(self, name: str):
        def fn(**kwargs):
            return self._call(name, kwargs)
        return fn

    def _call(self, name: str, args: dict) -> str:
        session = self._routes[name]
        fut = asyncio.run_coroutine_threadsafe(session.call_tool(name, args), self._loop)
        result = fut.result(timeout=self._timeout)
        text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
        if result.isError:
            # ToolRegistry turns this into "Tool error: ..." for the model.
            raise RuntimeError(text or "MCP tool failed")
        return text
