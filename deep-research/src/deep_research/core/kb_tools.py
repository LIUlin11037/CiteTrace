"""Research tools shared by the Web executor and the standalone MCP server."""

from deep_research.core.kb import get_kb_store


async def search_knowledge_base(query: str, top_k: int = 8) -> str:
    """检索本地知识库，返回文件名、页码或章节和原文片段。"""
    store = await get_kb_store()
    hits = await store.search(query, top_k=max(1, min(top_k, 20)))
    if not hits:
        return "KB_EMPTY: 本地知识库没有检索到相关内容。"
    blocks: list[str] = []
    for i, hit in enumerate(hits, 1):
        excerpt = "\n".join(f"> {line}" for line in hit.text.splitlines())
        blocks.append(
            f"[{i}] 来源：{hit.source_path}\n位置：{hit.anchor}\n标题：{hit.title}\n片段：\n{excerpt}"
        )
    return "\n\n---\n\n".join(blocks)


async def list_knowledge_base_documents() -> str:
    """列出本地知识库的文档和入库片段数。"""
    documents = await (await get_kb_store()).list_documents()
    if not documents:
        return "KB_EMPTY: 知识库为空，请先入库文档。"
    return "\n".join(f"{doc['path']}（{doc['chunks']} 块）" for doc in documents)
