"""Graph assembly and runtime helpers.

Wiring:
    START -> draft_plan -> planner --(Send x N)--> researcher --> critic --> writer -> END
                        ^                                    |
                        +--------(Send follow-ups)-----------+

HITL: planner_node calls interrupt(); the caller resumes with
Command(resume={"approved": ..., "edited_plan": ...}).

Checkpointing: caller injects a checkpointer (SqliteSaver in dev,
PostgresSaver from M3). Without a checkpointer, interrupts and resume
do NOT work — build_graph() refuses to compile without one on purpose.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from deep_research.agents.nodes import (
    critic_node,
    draft_plan_node,
    planner_node,
    researcher_node,
    route_after_critic,
    route_after_planner,
    writer_node,
)
from deep_research.agents.state import CompletedQuestion, ResearcherInput, ResearchState
from deep_research.core.config import SourceMode


async def _research_with_progress(payload: ResearcherInput) -> dict[str, Any]:
    question = payload["sub_question"]
    try:
        result = await researcher_node(payload)
    except Exception as exc:
        raise RuntimeError(f"子问题 {question.id}「{question.question}」：{exc}") from exc

    completed = CompletedQuestion(
        id=question.id,
        question=question.question,
        round=payload.get("round", 0),
        evidence_count=len(result.get("evidences", [])),
    )
    return {**result, "completed_questions": [completed]}


def build_graph(checkpointer: BaseCheckpointSaver[Any]) -> Any:
    """Compile the research graph. A checkpointer is mandatory."""
    builder = StateGraph(ResearchState)
    builder.add_node("draft_plan", draft_plan_node)

    builder.add_node("planner", planner_node)
    # researcher 的输入是 Send 载荷（ResearcherInput），不是整份 state；
    # LangGraph 的节点签名标注表达不了这一点，运行时由 Send 决定。
    builder.add_node("researcher", _research_with_progress)  # type: ignore[arg-type]
    builder.add_node("critic", critic_node)
    builder.add_node("writer", writer_node)

    builder.add_edge(START, "draft_plan")
    builder.add_edge("draft_plan", "planner")
    builder.add_conditional_edges("planner", route_after_planner, ["researcher", END])
    builder.add_edge("researcher", "critic")
    builder.add_conditional_edges("critic", route_after_critic, ["researcher", "writer"])
    builder.add_edge("writer", END)

    return builder.compile(checkpointer=checkpointer)


def new_thread_config() -> dict[str, Any]:
    """One research run = one thread_id; resume reuses the same id."""
    return {"configurable": {"thread_id": uuid.uuid4().hex}}


def initial_input(topic: str, source_mode: SourceMode | None = None) -> ResearchState:
    state: ResearchState = {"topic": topic, "evidences": [], "critique_rounds": 0}
    if source_mode is not None:
        state["source_mode"] = source_mode
    return state
