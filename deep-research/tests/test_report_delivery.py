import json
from pathlib import Path
from typing import TypedDict

import aiosqlite
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from deep_research import api
from deep_research.agents.state import Evidence
from deep_research.core.persistence import _serde
from deep_research.core.report import reference_text

PREVIEW = "结论 [1]"
SOURCE_URL = "https://github.com/owner/project/blob/main/demo.py?mode=one&part=two#L2"
BODY = "结论 [^1][^2]。\n\n示例 `[^literal]`。\n\n~~~text\n[^literal]\n~~~"
REPORT = (
    BODY + "\n\n## 参考来源\n\n[^1]: 示例年报 — filings/example.pdf · p12（kb）"
    f"\n[^2]: 示例仓库 — {SOURCE_URL}（github）"
)
FIXED_REPORT = REPORT.replace(f"{SOURCE_URL}（github）", f"<{SOURCE_URL}>（github）")


class State(TypedDict, total=False):
    topic: str
    report: str
    evidences: list[Evidence]


async def planner(_: State) -> dict[str, str]:
    interrupt({"type": "approve_plan"})
    return {}


async def writer(_: State) -> State:
    model = FakeListChatModel(responses=[PREVIEW])
    async for _ in model.astream("report"):
        pass
    return {
        "report": REPORT,
        "evidences": [
            Evidence(
                sub_question_id="q1", source_type="kb", title="示例年报",
                url="filings/example.pdf · p12", key_points=["研发投入为 20 亿元"],
                raw_excerpt="2025 年研发投入为 20 亿元。",
            ),
            Evidence(
                sub_question_id="q1", source_type="github", title="示例仓库",
                url=SOURCE_URL, key_points=[],
            ),
            Evidence(
                sub_question_id="q2", source_type="web", title="未引用的来源",
                url="https://example.org/unused", key_points=[],
            ),
        ],
    }


@pytest.mark.asyncio
async def test_report_stream_read_and_download_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("writer", writer)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "writer")
    graph.add_edge("writer", END)
    checkpoint_path = str(tmp_path / "checkpoints.sqlite")
    monkeypatch.setattr(api, "_runs", api.OrderedDict())
    monkeypatch.setattr(api, "_config", lambda thread_id: {"configurable": {"thread_id": thread_id}})

    transport = httpx.ASGITransport(app=api.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with aiosqlite.connect(checkpoint_path) as connection:
            saver = AsyncSqliteSaver(connection, serde=_serde())
            monkeypatch.setattr(api, "_graph", graph.compile(checkpointer=saver))
            created = await client.post("/research", json={"topic": "测试主题"})
            assert created.status_code == 200
            thread_id = created.json()["thread_id"]
            path = f"/research/{thread_id}"
            planning = await client.get(f"{path}/events")
            assert '"event": "interrupt"' in planning.text
            assert '"event": "report"' not in planning.text

            pending = await client.get(f"{path}/report")
            assert pending.status_code == 409
            assert (await client.get(f"{path}/report/evidence")).status_code == 409
            assert (await client.get(f"{path}/report/clean")).status_code == 409
            resumed = await client.post(f"{path}/resume", json={"approved": True})
            assert resumed.status_code == 200
            finished = await client.get(f"{path}/events")
            assert '"token"' in finished.text
            assert finished.text.index('"event": "report"') < finished.text.index("event: done")
            frames = [
                json.loads(line[6:])
                for line in finished.text.splitlines()
                if line.startswith("data: ")
            ]
            assert "".join(frame["token"] for frame in frames if "token" in frame) == PREVIEW
            assert [frame["report"] for frame in frames if frame.get("event") == "report"] == [FIXED_REPORT]

        # A fresh graph and no in-memory event queue simulate a clean service restart.
        api._runs.clear()
        async with aiosqlite.connect(checkpoint_path) as connection:
            saver = AsyncSqliteSaver(connection, serde=_serde())
            monkeypatch.setattr(api, "_graph", graph.compile(checkpointer=saver))
            result = await client.get(f"{path}/report")
            assert result.status_code == 200
            assert result.json() == {
                "topic": "测试主题", "report": FIXED_REPORT,
                "sources": [{
                    "number": "1", "level": "kb", "label": "本地文档",
                    "locator": "filings/example.pdf · p12", "scope": "", "url": None,
                }, {
                    "number": "2", "level": "github", "label": "GitHub 索引",
                    "locator": "仓库 owner/project · 文件路径 main/demo.py · 链接锚点 L2",
                    "scope": "", "url": SOURCE_URL,
                }],
            }

            download = await client.get(f"{path}/report", params={"download": "true"})
            assert download.status_code == 200
            assert download.headers["content-type"].startswith("text/markdown")
            assert download.headers["content-disposition"].startswith("attachment;")
            assert download.text == FIXED_REPORT

            clean = await client.get(f"{path}/report/clean")
            assert clean.status_code == 200
            assert clean.headers["content-disposition"].startswith('attachment; filename="report-clean-')
            assert clean.text == BODY.replace(" [^1][^2]", "") + "\n"

            evidence = await client.get(f"{path}/report/evidence")
            assert evidence.status_code == 200
            assert evidence.headers["content-disposition"].startswith("attachment;")
            assert "## 脚注 1" in evidence.text
            assert "filings/example.pdf · p12" in evidence.text
            assert "2025 年研发投入为 20 亿元。" in evidence.text
            assert f"<{SOURCE_URL}>（github）" in evidence.text
            assert "https://example.org/unused" not in evidence.text

            unknown = await client.get("/research/0123456789abcdef0123456789abcdef/report")
            assert unknown.status_code == 404

            another = await client.post("/research", json={"topic": "另一会话"})
            other_path = f"/research/{another.json()['thread_id']}"
            await client.get(f"{other_path}/events")
            api._runs[thread_id] = api.Run()
            assert (await client.delete(path)).status_code == 409
            assert (await client.get(f"{path}/report")).status_code == 200
            api._runs[thread_id].done = True

            assert (await client.delete(path)).status_code == 204
            assert thread_id not in api._runs
            assert (await client.get(path)).status_code == 404
            assert (await client.get(f"{path}/events")).status_code == 404
            assert (await client.get(f"{path}/report")).status_code == 404
            assert (await client.get(other_path)).json()["status"] == "awaiting_approval"


def test_new_reference_uses_explicit_markdown_link() -> None:
    entry = Evidence(sub_question_id="q1", source_type="web", title="文章",
                     url="https://example.org/a(b)?t=1#part", published_at="2024", key_points=[])
    assert reference_text(entry) == "文章 — <https://example.org/a(b)?t=1#part>（web, 2024）"
