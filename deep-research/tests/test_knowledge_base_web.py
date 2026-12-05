from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, NameObject,
)

from deep_research import api, kb_api
from deep_research.agents.nodes import route_after_planner
from deep_research.agents.state import ResearchPlan, SubQuestion
from deep_research.core import kb
from deep_research.core.config import Settings
from deep_research.tools import mcp_client


def test_each_mode_has_its_own_sources(monkeypatch):
    settings = Settings(mcp_servers='{"web":{"command":"python"},"kb":'
                                   '{"command":"python","network":false}}')
    monkeypatch.setattr(mcp_client, "get_settings", lambda: settings)
    assert set(mcp_client._server_params("online")) == {"web"}
    assert set(mcp_client._server_params("offline")) == {"kb"}
    plan = ResearchPlan(topic="测试", sub_questions=[SubQuestion.model_validate(
        {"id": "q1", "question": "测试问题", "rationale": ""},
    )])
    sends = route_after_planner({
        "topic": "测试", "plan": plan, "plan_approved": True, "source_mode": "offline",
    })
    assert sends[0].arg["source_mode"] == "offline"


@pytest.mark.asyncio
async def test_create_persists_selected_mode(monkeypatch):
    stored = {}

    async def update_state(_, values, **kwargs):
        stored.update(values)

    async def read_state(_):
        return SimpleNamespace(values=stored, tasks=(), next=())

    async def list_documents(*args):
        return [{"path": "docs/existing.md", "title": "现有资料", "chunks": 1}]

    async def store():
        return SimpleNamespace(list_documents=list_documents)

    monkeypatch.setattr(kb, "get_kb_store", store)
    monkeypatch.setattr(api, "_graph", SimpleNamespace(aupdate_state=update_state))
    monkeypatch.setattr(api, "_read_state", read_state)
    monkeypatch.setattr(api, "_start_run", lambda *args: None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                 base_url="http://test") as client:
        created = await client.post("/research", json={"topic": "测试", "source_mode": "offline"})
        assert created.status_code == 200
        assert stored["source_mode"] == "offline"
        path = "/research/" + created.json()["thread_id"]
        assert (await client.get(path)).json()["source_mode"] == "offline"


def _pdf() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 50 Td (Indexed PDF) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.asyncio
async def test_catalog_uploads_pdf_and_markdown(tmp_path: Path, monkeypatch):
    docs = {"docs/existing.md": {"path": "docs/existing.md", "title": "现有资料", "chunks": 2}}
    indexed = {}

    async def list_documents(*args):
        return list(docs.values())

    async def add_chunks(chunks):
        first = chunks[0]
        indexed[first.source_path] = chunks
        docs[first.source_path] = {"path": first.source_path, "title": first.title, "chunks": len(chunks)}
        return len(chunks)

    async def store():
        return SimpleNamespace(list_documents=list_documents, add_chunks=add_chunks)

    monkeypatch.setattr(kb, "get_kb_store", store)
    monkeypatch.setattr(kb_api, "get_settings", lambda: Settings(kb_root=str(tmp_path)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                 base_url="http://test") as client:
        assert (await client.get("/knowledge-base/documents")).json()["documents"] == list(docs.values())
        for filename, content, anchor in (
            ("说明.md", "# 上传测试\n\n一段可检索的说明。".encode(), None),
            ("notes.pdf", _pdf(), "p1"),
        ):
            kwargs = {"params": {"filename": filename}, "content": content}
            result = await client.post("/knowledge-base/documents", **kwargs)
            assert result.status_code == 201, result.text
            path = result.json()["path"]
            assert (tmp_path / path).read_bytes() == content
            if anchor:
                assert indexed[path][0].anchor == anchor
            assert (await client.post("/knowledge-base/documents", **kwargs)).json()["path"] == path

        assert len((await client.get("/knowledge-base/documents")).json()["documents"]) == 3
        for name, body in (("../unsafe.md", b"body"), ("binary.exe", b"x"), ("empty.md", b""),
                           ("broken.pdf", b"not a PDF")):
            response = await client.post("/knowledge-base/documents", params={"filename": name}, content=body)
            assert response.status_code >= 400
