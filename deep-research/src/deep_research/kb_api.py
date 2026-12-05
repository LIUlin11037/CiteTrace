"""List and ingest documents in the configured CiteTrace knowledge base."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pypdf import PdfReader

from deep_research.core import kb
from deep_research.core.config import get_settings

router = APIRouter(prefix="/knowledge-base")
logger = logging.getLogger(__name__)
_MAX_BYTES = 20 * 1024 * 1024
_MAX_TEXT = 500_000
_MAX_PAGES = 250


async def knowledge_documents(limit: int, offset: int = 0) -> list[kb.KBDocument]:
    try:
        store = await kb.get_kb_store()
        return await store.list_documents(limit, offset)
    except Exception as exc:
        logger.warning("Knowledge base unavailable: %s", type(exc).__name__)
        raise HTTPException(503, "知识库暂不可用，请检查 PostgreSQL（pgvector）连接和知识库配置。") from exc


@router.get("/documents")
async def list_documents(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, list[kb.KBDocument] | bool]:
    documents = await knowledge_documents(limit + 1, offset)
    return {"documents": documents[:limit], "has_more": len(documents) > limit}


def _document_chunks(name: str, source: str, content: bytes) -> list[kb.Chunk]:
    title = Path(name).stem
    if source.endswith(".pdf"):
        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("请先解除 PDF 的密码保护。")
            if len(reader.pages) > _MAX_PAGES:
                raise ValueError(f"PDF 最多支持 {_MAX_PAGES} 页。")
            pages = []
            characters = 0
            for page in reader.pages:
                text = page.extract_text() or ""
                characters += len(text)
                if characters > _MAX_TEXT:
                    raise ValueError("文档提取后的内容超过 50 万字符，请拆分后上传。")
                pages.append(text)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("无法读取 PDF，请检查文件是否完整。") from exc
        chunks = kb.split_pdf_pages(pages, source, title)
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("请用 UTF-8 编码保存 Markdown 文件。") from exc
        if "\x00" in text:
            raise ValueError("Markdown 文件包含无法入库的字符。")
        if len(text) > _MAX_TEXT:
            raise ValueError("文档超过 50 万字符，请拆分后上传。")
        chunks = kb.split_document(text, source, title)
    if not chunks:
        raise ValueError("没有可入库的文本。扫描版 PDF 请先进行文字识别。")
    return chunks


def _store_file(source: str, content: bytes) -> None:
    root = Path(get_settings().kb_root).resolve()
    target = (root / source).resolve()
    if not target.is_relative_to(root):
        raise OSError("Upload path is outside the configured knowledge base")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(content)
        os.replace(temp_path, target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@router.post("/documents", status_code=201)
async def upload_document(
    request: Request,
    filename: Annotated[str, Query(min_length=1, max_length=180)],
) -> kb.KBDocument:
    if re.search(r"[/\\\x00-\x1f]", filename):
        raise HTTPException(422, "文件名不能包含路径或控制字符。")
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".md", ".markdown"}:
        raise HTTPException(415, "仅支持 PDF、Markdown 文件。")

    limit = request.headers.get("content-length")
    if limit and limit.isdecimal() and int(limit) > _MAX_BYTES:
        raise HTTPException(413, "单个文件最大为 20 MB。")
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > _MAX_BYTES:
            raise HTTPException(413, "单个文件最大为 20 MB。")
        data.extend(block)
    content = bytes(data)
    digest = hashlib.sha256(content).hexdigest()
    safe_name = re.sub(r"[^\w.-]", "_", Path(filename).stem)[:80]
    source = f"reports/kb_uploads/{digest}/document-{safe_name}{suffix}"
    try:
        chunks = await asyncio.to_thread(_document_chunks, filename, source, content)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        store = await kb.get_kb_store()
        await asyncio.to_thread(_store_file, source, content)
        written = await store.add_chunks(chunks)
    except httpx.HTTPStatusError as exc:
        try:
            payload = exc.response.json()
            code = payload.get("code") if isinstance(payload, dict) else None
        except ValueError:
            code = None
        if code == "Arrearage":
            raise HTTPException(503, "向量服务因欠费暂停，请恢复嵌入接口额度后重试。") from exc
        logger.warning("Knowledge base embedding failed: HTTP %s", exc.response.status_code)
        raise HTTPException(503, "向量服务拒绝了入库请求，请检查嵌入模型和凭据。") from exc
    except Exception as exc:
        logger.warning("Knowledge base upload failed: %s", type(exc).__name__)
        raise HTTPException(503, "入库失败，请检查 PostgreSQL 连接与嵌入模型配置后重试。") from exc
    return kb.KBDocument(path=source, title=chunks[0].title, chunks=written)
