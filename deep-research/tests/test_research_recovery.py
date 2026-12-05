import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
import httpx
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from deep_research import api
from deep_research.agents import graph, nodes
from deep_research.agents.state import ResearchPlan, ResearchState, SubQuestion
from deep_research.core.persistence import _serde


@pytest.mark.asyncio
async def test_saved_approval_failed_branch_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    first_done = asyncio.Event()
    writer_started = asyncio.Event()
    writer_restarted = asyncio.Event()
    finish_writer = asyncio.Event()
    plan = ResearchPlan(topic="示例", sub_questions=[
        SubQuestion(id="a", question="已完成的子问题", rationale=""),
        SubQuestion(id="b", question="断网的子问题", rationale=""),
    ])

    async def draft(*args, **kwargs):
        calls.append("plan")
        return plan

    async def research(payload):
        question = payload["sub_question"]
        calls.append(question.id)
        if question.id == "a":
            first_done.set()
        elif calls.count("b") == 1:
            await first_done.wait()
            await asyncio.sleep(0.05)
            raise ConnectionError("测试断网")
        return {"evidences": []}

    async def critic(_):
        calls.append("critic")
        return {"critique_rounds": 1}

    async def writer(_):
        calls.append("writer")
        if calls.count("writer") == 1:
            writer_started.set()
            await asyncio.Event().wait()
        elif calls.count("writer") == 2:
            writer_restarted.set()
            await finish_writer.wait()
        return {"report": "恢复后的报告"}

    monkeypatch.setattr(api, "_runs", OrderedDict())
    monkeypatch.setattr(nodes, "structured_output", lambda *args: None)
    monkeypatch.setattr(nodes, "invoke_with_retry", draft)
    monkeypatch.setattr(
        nodes, "get_settings",
        lambda: type("Settings", (), {"enable_long_term_memory": False, "max_sub_questions": 2})(),
    )
    monkeypatch.setattr(graph, "researcher_node", research)
    monkeypatch.setattr(graph, "critic_node", critic)
    monkeypatch.setattr(graph, "writer_node", writer)
    monkeypatch.setattr(api, "_config", lambda thread_id: {"configurable": {"thread_id": thread_id}})

    @asynccontextmanager
    async def database():
        async with aiosqlite.connect(tmp_path / "checkpoints.sqlite") as connection:
            monkeypatch.setattr(api, "_graph", graph.build_graph(AsyncSqliteSaver(connection, serde=_serde())))
            yield

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        async with database():
            response = await client.post("/research", json={"topic": "示例"})
            path = "/research/" + response.json()["thread_id"]
            await client.get(path + "/events")
            paused = await client.get(path)
            assert paused.status_code == 200
            assert paused.json()["status"] == "awaiting_approval"
            assert paused.json()["interrupt"]["plan"] == plan.model_dump()

        api._runs.clear()
        async with database():
            approved = await client.post(path + "/resume", json={"approved": True})
            assert approved.status_code == 200
            failure = await client.get(path + "/events")
            assert "测试断网" in failure.text
            progress = (await client.get(path)).json()
            assert progress["status"] == "failed"
            assert progress["stage"] == "researcher"
            assert progress["completed_questions"][0]["question"] == "已完成的子问题"
            assert "断网的子问题" in progress["error"]
        assert calls.count("plan") == 1

        api._runs.clear()
        async with database():
            assert (await client.get(path)).json()["status"] == "failed"
            replies = await asyncio.gather(
                client.post(path + "/continue"), client.post(path + "/continue")
            )
            assert sorted(reply.status_code for reply in replies) == [200, 409]
            await asyncio.wait_for(writer_started.wait(), 3)
            assert (await client.get(path)).json()["stage"] == "writer"
            assert (await client.post(path + "/continue")).status_code == 409
            # Model an interrupted service with Writer in flight.
            run = api._runs[path.rsplit("/", 1)[1]]
            assert run.task is not None
            run.task.cancel()
            await asyncio.gather(run.task, return_exceptions=True)

        api._runs.clear()
        async with database():
            progress = (await client.get(path)).json()
            assert progress["status"] == "interrupted"
            assert progress["stage"] == "writer"
            assert {item["question"] for item in progress["completed_questions"]} == {
                "已完成的子问题", "断网的子问题",
            }
            assert (await client.post(path + "/continue")).status_code == 200
            viewers = asyncio.gather(
                client.get(path + "/events"), client.get(path + "/events")
            )
            await asyncio.wait_for(writer_restarted.wait(), 3)
            assert not viewers.done()
            finish_writer.set()
            first, second = await viewers
            assert first.text == second.text
            assert "恢复后的报告" in first.text
            assert (await client.get(path)).json()["status"] == "completed"
            assert calls.count("a") == 1
            assert calls.count("b") == 2
            assert calls.count("critic") == 1
            assert calls.count("writer") == 2

        async def legacy_planner(_: ResearchState) -> dict:
            interrupt({"type": "approve_plan", "plan": plan.model_dump()})
            return {}

        # Older checkpoints paused inside the planner before saving its draft.
        config = graph.new_thread_config()
        async with aiosqlite.connect(tmp_path / "checkpoints.sqlite") as connection:
            legacy = StateGraph(ResearchState)
            legacy.add_node("planner", legacy_planner)
            legacy.add_edge(START, "planner")
            legacy.add_edge("planner", END)
            compiled = legacy.compile(AsyncSqliteSaver(connection, serde=_serde()))
            await compiled.ainvoke(graph.initial_input("示例"), config)

        api._runs.clear()
        async with database():
            legacy_path = "/research/" + config["configurable"]["thread_id"]
            assert (await client.get(legacy_path)).json()["status"] == "awaiting_approval"
            assert (await client.post(legacy_path + "/resume", json={"approved": True})).status_code == 200
            await client.get(legacy_path + "/events")
            assert (await client.get(legacy_path)).json()["status"] == "completed"
            assert calls.count("plan") == 1
            assert calls.count("a") == 2

        async with database():
            with monkeypatch.context() as startup:
                startup.setattr(api, "_start_run", lambda *_: None)
                accepted = await client.post("/research", json={"topic": "服务启动前中断"})
            new_path = "/research/" + accepted.json()["thread_id"]
            saved = (await client.get(new_path)).json()
            assert (saved["status"], saved["stage"]) == ("interrupted", "planner")
            assert (await client.post(new_path + "/continue")).status_code == 200
            await client.get(new_path + "/events")

            decision = await client.post(new_path + "/resume", json={
                "approved": True,
                "edited_plan": {
                    "topic": "服务启动前中断",
                    "sub_questions": [{"id": "edited", "question": "编辑后的问题", "rationale": ""}],
                },
            })
            assert decision.status_code == 200
            await client.get(new_path + "/events")
            assert calls[-3:] == ["edited", "critic", "writer"]
