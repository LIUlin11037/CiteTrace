"""Application settings, loaded from environment / .env.

Design notes:
- Per-role model config: cheap fast model for high-volume Researcher calls,
  stronger model for Critic/Writer. All roles default to the same provider
  but can be overridden independently via env vars.
- MCP servers are declared as JSON in env (MCP_SERVERS), keeping core
  agnostic to how servers are launched (stdio command or remote SSE).
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RoleName = Literal["planner", "researcher", "critic", "writer"]
SourceMode = Literal["online", "offline"]


class ModelConfig(BaseModel):
    """OpenAI-compatible endpoint config for one role."""

    model: str
    base_url: str
    api_key: str
    temperature: float = 0.3
    max_tokens: int = 4096
    request_timeout: float = 120.0


class MCPServerConfig(BaseModel):
    """One MCP server entry.

    transport="stdio": launched locally via command/args.
    transport="sse":   remote server reachable at url.
    """

    transport: Literal["stdio", "sse"] = "stdio"
    # network=False 的 server 只读本地资源（如 kb），离线模式仍会装载。
    # 默认 True：不显式声明就按"需要联网"处理（宁严不宽）。
    network: bool = True
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- default provider (OpenAI-compatible: DeepSeek / Qwen / OpenAI) ----
    default_base_url: str = "https://api.deepseek.com/v1"
    default_api_key: str = ""
    default_model: str = "deepseek-chat"

    # ---- per-role overrides (fall back to default_*) ----
    planner_model: str | None = None
    researcher_model: str | None = None
    critic_model: str | None = None
    writer_model: str | None = None

    # Per-role endpoint overrides — this is what makes per-role routing
    # cross-vendor: e.g. run the token-heavy researcher on a cheap model while
    # the critic sits on a stronger model from another provider. Every endpoint
    # must speak the OpenAI chat-completions protocol.
    planner_base_url: str = ""
    planner_api_key: str = ""
    researcher_base_url: str = ""
    researcher_api_key: str = ""
    critic_base_url: str = ""
    critic_api_key: str = ""
    writer_base_url: str = ""
    writer_api_key: str = ""

    researcher_temperature: float = 0.2
    planner_temperature: float = 0.5
    critic_temperature: float = 0.0
    writer_temperature: float = 0.5

    # ---- research behaviour ----
    max_sub_questions: int = 6
    max_critique_rounds: int = 2
    max_researcher_steps: int = 8
    # chars kept per fetched document (tool result truncation).
    # 4000 cut long papers before their results tables: measured 2026-10-15 on
    # gq-distillation, the R1 paper WAS fetched but its benchmark table never
    # entered context, so the writer honestly reported "no quantitative
    # support" (coverage 50%). At 12000 the same question scores 100% coverage
    # for +60% input tokens. Tune down if token cost matters more than depth.
    evidence_content_limit: int = 12000

    # ---- MCP servers: JSON object, e.g.
    # DR_MCP_SERVERS={"arxiv": {"transport": "stdio", "command": "python",
    #                          "args": ["-m", "deep_research_mcp.arxiv"]}}
    mcp_servers: str = "{}"

    # ---- 信源模式 ----
    # online ：联网取证（arxiv/github/web），现状
    # offline：只读本地知识库（kb_chunks），可断网运行、用于内网/保密场景
    # 模式只决定"装载哪些 MCP server"，编排/审校/引用核验完全共用。
    source_mode: SourceMode = "online"

    # 知识库文件根目录：kb 里存的是相对路径（可移植），解析时拼到这里。
    # 宿主机与容器用不同的绝对路径也能工作（容器挂载 reports 到 /app/reports）。
    kb_root: str = "."
    # 知识库表名：不同 embedding 维度必须分表（zh=512 / en=384 / m3=1024），
    # A/B 对比模型时靠它切换，不改代码。
    kb_table: str = "kb_chunks"
    # 查询扩展：把问题改写成 2-3 条术语查询再融合检索。
    # 实测（FinanceBench 21 题）把召回@50 从 76% 提到 90%——失败主因是"问题用自然语言、
    # 页面上只有科目名"，没有共同词向量也匹配不上。代价：每次检索多 1 次 LLM 调用（约 +1-2s）。
    query_expansion: bool = False
    query_expansion_n: int = 3

    # ---- persistence ----
    checkpoint_db_path: str = "checkpoints.sqlite3"  # 仅当 backend=sqlite 时使用
    # 统一走 PostgreSQL：检查点与 pgvector 长期记忆同库（见 docker-compose.yml）。
    # sqlite 只在显式设置 DR_CHECKPOINT_BACKEND=sqlite 时启用，属零依赖后备选项。
    checkpoint_backend: Literal["sqlite", "postgres"] = "postgres"
    database_url: str = (
        "postgresql://deepresearch:deepresearch@localhost:5432/deepresearch"
    )

    # ---- long-term memory (requires postgres + pgvector) ----
    # Off by default: everything runs without PG. Flip on once PG is up.
    enable_long_term_memory: bool = False
    memory_namespace: str = "research"
    # embedding 走本地还是 API：与信源模式**正交**（offline 只约束信源，
    # 不约束算力）。本地小模型在英文财报上明显不足，API 可用 Qwen3-Embedding 系。
    embedding_provider: Literal["local", "api"] = "local"
    embedding_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_api_key: str = ""
    embedding_api_model: str = "text-embedding-v4"
    embedding_api_dim: int = 1024
    embedding_api_batch: int = 10  # DashScope 单次上限 10 条

    # ---- rerank（可选）----
    # 检索失败常常不是"没找到"，而是"正确的页排在 30 位"。rerank 直接治这个。
    # 默认关闭：没有 rerank 服务时检索行为完全不变。
    rerank_provider: Literal["none", "api"] = "none"
    rerank_api_base: str = ""
    rerank_api_key: str = ""
    rerank_api_model: str = ""
    rerank_candidates: int = 50  # 先取多少条候选送去精排
    memory_embedding_model: str = "BAAI/bge-small-zh-v1.5"  # fastembed, 512d
    memory_embedding_dim: int = 512
    memory_recall_limit: int = 5
    memory_min_score: float = 0.35  # cosine similarity floor for recall

    # ---- observability (Langfuse) ----
    # Auto-detected: tracing turns on as soon as a public+secret key pair is
    # configured. Set langfuse_enabled=False to force-off, True to require it.
    langfuse_enabled: bool | None = None
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def tracing_active(self) -> bool:
        if self.langfuse_enabled is False:
            return False
        configured = bool(self.langfuse_public_key and self.langfuse_secret_key)
        if self.langfuse_enabled is True and not configured:
            raise RuntimeError(
                "DR_LANGFUSE_ENABLED=true but DR_LANGFUSE_PUBLIC_KEY / DR_LANGFUSE_SECRET_KEY missing"
            )
        return configured

    def model_config_for(self, role: RoleName) -> ModelConfig:
        override = getattr(self, f"{role}_model")
        return ModelConfig(
            model=override or self.default_model,
            base_url=getattr(self, f"{role}_base_url") or self.default_base_url,
            api_key=getattr(self, f"{role}_api_key") or self.default_api_key,
            temperature=getattr(self, f"{role}_temperature"),
        )

    def parse_mcp_servers(self) -> dict[str, MCPServerConfig]:
        raw: dict[str, Any] = json.loads(self.mcp_servers)
        return {name: MCPServerConfig(**cfg) for name, cfg in raw.items()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
