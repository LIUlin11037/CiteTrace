"""Knowledge-base MCP server: offline retrieval over the local corpus.

Launch (stdio): python -m mcp_servers.kb_server

This is the **only** tool offline mode gives the Researcher. Three consequences
shaped the implementation:

1. every hit carries provenance (`source_path` + `anchor`) so the writer can cite
   "file + location", which the offline verifier resolves by reading the file —
   stronger than the online "URL returns 200" check;
2. when nothing matches, say so explicitly (`KB_EMPTY:`). Offline mode has no
   network fallback, so a silent empty result would make the Critic request
   follow-ups forever;
3. **stdout is the JSON-RPC channel** — never print to it. Diagnostics go to
   stderr via logging. (Measured 2026-10-24: a stray `print()` inside a tool made
   the client fail with "Invalid JSON" and the call never returned.)

The store is initialized before serving. Embeddings are loaded when searching.
"""

from __future__ import annotations

import asyncio
import logging
import os

from mcp.server.fastmcp import FastMCP

from deep_research.core.compat import use_compatible_event_loop
from deep_research.core.kb import get_kb_store
from deep_research.core.kb_tools import list_knowledge_base_documents, search_knowledge_base

# 必须在 FastMCP 启动自己的事件循环之前设置：psycopg 不能跑在
# Windows 默认的 ProactorEventLoop 上（子进程里同样如此）。
use_compatible_event_loop()

# 默认只输出警告：这个 server 的 INFO 日志（每次工具调用都会打）会淹没
# 调用方的正常输出。排查时用 DR_KB_LOG_LEVEL=INFO 打开。
logging.basicConfig(level=os.environ.get("DR_KB_LOG_LEVEL", "WARNING").upper())
logger = logging.getLogger("kb_server")

mcp = FastMCP("kb")


mcp.tool()(search_knowledge_base)
mcp.tool()(list_knowledge_base_documents)


async def _warm_up() -> None:
    """Load the embedding model and create tables before the first request."""
    await get_kb_store()
    logger.info("kb server warm-up done")


if __name__ == "__main__":
    asyncio.run(_warm_up())
    mcp.run(transport="stdio")
