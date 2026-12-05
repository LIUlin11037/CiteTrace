import asyncio
from collections import OrderedDict
from types import SimpleNamespace
from typing import TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_openai.chat_models.base import OpenAIConnectionError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import PregelTask, StateSnapshot

from deep_research import api
from deep_research.agents import nodes
from deep_research.agents.state import EvidenceBundle, SubQuestion
from deep_research.core import llm


@pytest.mark.asyncio
@pytest.mark.parametrize("keeps_failing", [False, True])
async def test_web_task_automatically_resumes_after_model_disconnect(
    monkeypatch: pytest.MonkeyPatch, keeps_failing: bool,
) -> None:
    class State(TypedDict, total=False):
        topic: str
        report: str

    calls: list[str] = []

    async def planner(_: State) -> dict:
        calls.append("planner")
        return {}

    async def writer(_: State) -> dict:
        calls.append("writer")
        if keeps_failing or calls.count("writer") == 1:
            cause = OpenAIConnectionError(
                message="Connection error.",
                request=httpx.Request("POST", "https://example.org"),
            )
            raise RuntimeError("模型连接中断") from cause
        return {"report": "自动恢复后的报告"}

    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("writer", writer)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "writer")
    graph.add_edge("writer", END)
    monkeypatch.setattr(api, "_graph", graph.compile(InMemorySaver()))
    monkeypatch.setattr(api, "_runs", OrderedDict())
    monkeypatch.setattr(api, "_MODEL_RETRY_DELAYS", (0.5,))
    monkeypatch.setattr(api, "_config", lambda thread_id: {"configurable": {"thread_id": thread_id}})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        created = await client.post("/research", json={"topic": "测试"})
        path = "/research/" + created.json()["thread_id"]
        for _ in range(100):
            status = (await client.get(path)).json()
            if status["status"] != "running":
                break
            await asyncio.sleep(0.01)
        assert (status["status"], status["stage"]) == ("waiting_model", "writer")
        assert (await client.post(path + "/continue")).status_code == 409
        stream = (await client.get(path + "/events")).text
        assert '"event": "model_wait"' in stream
        assert '"event": "model_resume"' in stream
        final = (await client.get(path)).json()
        if keeps_failing:
            assert final["status"] == "failed"
            assert final["error"].startswith("模型服务仍未连通，任务进度已保存。")
        else:
            assert final["status"] == "completed"
            assert (await client.get(path + "/report")).json()["report"] == "自动恢复后的报告"
        assert calls == ["planner", "writer", "writer"]


@pytest.mark.asyncio
async def test_researcher_retries_wrapped_model_connection_error(monkeypatch) -> None:
    class Model:
        calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise OpenAIConnectionError(
                    message="Connection error.",
                    request=httpx.Request("POST", "https://example.org"),
                )
            return AIMessage(content="取证结束")

    async def no_wait(_):
        pass

    async def tools():
        return []

    async def extract(*_):
        return EvidenceBundle(confidence=0)

    model = Model()
    monkeypatch.setattr(llm.invoke_with_retry.retry, "sleep", no_wait)
    monkeypatch.setattr(nodes, "get_chat_model", lambda _: model)
    monkeypatch.setattr(nodes, "get_mcp_tools", tools)
    monkeypatch.setattr(nodes, "_extract_evidences", extract)
    monkeypatch.setattr(nodes, "get_settings", lambda: SimpleNamespace(
        source_mode="online", max_researcher_steps=1
    ))

    await nodes.researcher_node({
        "topic": "测试",
        "sub_question": SubQuestion(id="q1", question="测试问题", rationale=""),
    })
    assert model.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "errors,status,error",
    [
        (("CancelledError()", "RuntimeError('子问题 q4：模型连接超时')"), "failed",
         "RuntimeError('子问题 q4：模型连接超时')"),
        (("CancelledError()",), "interrupted", None),
    ],
)
async def test_research_status_distinguishes_sibling_cancellation(
    monkeypatch, errors, status, error
) -> None:
    async def saved_state(_):
        return StateSnapshot(
            values={"topic": "测试"}, next=("researcher",), config={}, metadata=None,
            created_at=None, parent_config=None,
            tasks=tuple(
                PregelTask(id=str(i), name="researcher", path=(), error=failure)
                for i, failure in enumerate(errors)
            ),
            interrupts=(),
        )

    monkeypatch.setattr(api, "_read_state", saved_state)
    result = await api.research_status("a" * 32)
    assert (result["status"], result["stage"], result["error"]) == (status, "researcher", error)
