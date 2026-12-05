from deep_research.agents.state import Evidence
from deep_research.core.guard import wrap_tool_output
from deep_research.core.report import REFERENCES_HEADING, reference_text, report_sources
from deep_research.core.sources import SourceReads


def test_local_evidence_uses_only_indexed_excerpt_and_page() -> None:
    reads = SourceReads()
    reads.record("search_knowledge_base", {}, wrap_tool_output(
        "search_knowledge_base",
        "[1] 来源：annual.pdf\n位置：p7\n标题：年报\n片段：\n> 研发投入 20 亿元。",
    ))
    verified = reads.verify_local([
        evidence("annual.pdf · p7", kind="kb", excerpt="研发投入 20 亿元。"),
        evidence("annual.pdf · p8", kind="kb"),
        evidence("other.pdf · p7", kind="kb"),
    ])
    assert len(verified) == 1
    assert verified[0].url == "annual.pdf · p7"
    assert verified[0].raw_excerpt == "研发投入 20 亿元。"


def evidence(url: str, kind: str = "web", excerpt: str = "原文 片段") -> Evidence:
    return Evidence.model_validate({
        "sub_question_id": "q1", "source_type": kind, "title": "来源",
        "url": url, "key_points": ["事实"], "raw_excerpt": excerpt,
    })


def test_web_source_requires_read_and_uses_resolved_url() -> None:
    reads = SourceReads()
    requested = "https://example.org/redirect"
    resolved = "https://blog.csdn.net/test/article/details/123"
    reads.record("web_search", {}, f"url: {resolved}")
    reads.record("fetch_page", {"url": requested}, "Skipped non-text content")
    assert reads.verify([evidence(resolved)]) == []

    reads.record(
        "fetch_page", {"url": requested},
        wrap_tool_output("fetch_page", f"Content of {resolved}:\n\n原文\n片段"),
    )
    valid, fabricated_excerpt = reads.verify([
        evidence(requested), evidence(resolved, excerpt="找不到的句子"),
        evidence("https://example.org/unread"),
    ])
    assert valid.url == resolved
    assert valid.read_scope == "page"
    assert valid.raw_excerpt == "原文 片段"
    assert fabricated_excerpt.raw_excerpt == ""
    report = "结论 [^1]" + REFERENCES_HEADING + f"[^1]: {reference_text(valid)}"
    assert report_sources(report, [valid])[0]["level"] == "web"


def test_paper_and_repository_index_preserve_real_read_scope() -> None:
    reads = SourceReads()
    reads.record(
        "get_paper", {"arxiv_id": "2401.12345"},
        "title\nurl: https://arxiv.org/abs/2401.12345v2\n\nAbstract:\n论文摘要",
    )
    reads.record(
        "get_repo_detail", {"repo": "owner/project"},
        "url: https://github.com/owner/project\n\nREADME excerpt:\n仓库说明",
    )
    reads.record(
        "fetch_page", {"url": "https://github.com/owner/project/blob/abc1234/main.py#L10-L20"},
        "Content of https://github.com/owner/project/blob/abc1234/main.py#L10-L20:\n\n源代码",
    )
    paper, repo, file = reads.verify([
        evidence("https://arxiv.org/pdf/2401.12345", excerpt="论文摘要"),
        evidence("https://api.github.com/repos/owner/project", excerpt="仓库说明"),
        evidence("https://github.com/owner/project/blob/abc1234/main.py#L999", excerpt="源代码"),
        evidence("https://arxiv.org/abs/2401.12345v3"),
    ])
    assert paper.url == "https://arxiv.org/abs/2401.12345v2"
    assert paper.read_scope == "abstract"
    assert repo.url == "https://github.com/owner/project"
    assert repo.read_scope == "repository"
    assert file.url.endswith("#L10-L20")
    report = "结论 [^1][^2][^3]" + REFERENCES_HEADING + "\n".join(
        f"[^{index}]: {reference_text(item)}" for index, item in enumerate([paper, repo, file], 1)
    )
    sources = report_sources(report, [paper, repo, file])
    assert [source["level"] for source in sources] == ["arxiv", "github", "github"]
    assert "2401.12345v2" in sources[0]["locator"]
    assert "owner/project" in sources[1]["locator"]
    assert "L10-L20" in sources[2]["locator"]
