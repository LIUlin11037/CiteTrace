"""Format report references and export the source material saved with a report."""

import re
from collections.abc import Iterator
from typing import TypedDict
from urllib.parse import urlsplit

from deep_research.agents.state import Evidence, dedup_evidences
from deep_research.core.sources import github_path, page_key, paper_id

REFERENCES_HEADING = "\n\n## 参考来源\n\n"
_REFERENCE_LINE = re.compile(r"^\[\^(\d+)\]:[ \t]*(.+)$", re.MULTILINE)
_LEGACY_REFERENCE_URL = re.compile(
    r"(.* — )(https?://[^\s<>]+?)(（(?:arxiv|github|web)(?:, [^）\r\n]+)?）)$",
    re.IGNORECASE,
)
_CLEAN_FOOTNOTES = re.compile(
    r"(?P<code>^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?"
    r"(?:^ {0,3}(?P=fence)[ `~\t]*$|\Z)|(?P<span>`+)[^\n]*?(?P=span)(?!`))"
    r"|^ {0,3}\[\^[^\s\]]+\]:[^\n]*(?:\n(?: {4}|\t)[^\n]*)*\n?"
    r"|[ \t]*(?<!\\)\[\^[^\s\]]+\]",
    re.MULTILINE,
)


def _link_reference(source: str) -> str:
    if (match := _LEGACY_REFERENCE_URL.fullmatch(source)) and page_key(match[2]):
        return f"{match[1]}<{match[2]}>{match[3]}"
    return source


def reference_text(evidence: Evidence) -> str:
    date = f", {evidence.published_at}" if evidence.published_at else ""
    return _link_reference(f"{evidence.title} — {evidence.url}（{evidence.source_type}{date}）")


def normalize_report_links(report: str) -> str:
    """Repair legacy autolinks in the generated reference list on read."""
    body, heading, references = report.rpartition(REFERENCES_HEADING)
    if not heading:
        return report
    return body + heading + _REFERENCE_LINE.sub(
        lambda match: f"[^{match[1]}]: {_link_reference(match[2])}", references
    )


def render_clean_report(report: str) -> str:
    body, heading, references = report.rpartition(REFERENCES_HEADING)
    if not heading or (references.strip() and not _REFERENCE_LINE.search(references)):
        body = report
    return _CLEAN_FOOTNOTES.sub(lambda match: match["code"] or "", body).rstrip() + "\n"


class ReportSource(TypedDict):
    number: str
    level: str
    label: str
    locator: str
    scope: str
    url: str | None


def _references(report: str, evidences: list[Evidence]) -> Iterator[tuple[str, str, Evidence | None]]:
    _, _, references = report.rpartition(REFERENCES_HEADING)
    sources = dedup_evidences(evidences)
    for match in _REFERENCE_LINE.finditer(references):
        number, source = match.groups()
        source = _link_reference(source)
        index = int(number) - 1
        evidence = sources[index] if 0 <= index < len(sources) else None
        yield number, source, evidence if evidence and reference_text(evidence) == source else None


def _source_index(number: str, evidence: Evidence) -> ReportSource:
    url = evidence.url if page_key(evidence.url) else None
    scope = {
        "page": "网页取证",
        "abstract": "取证范围为论文摘要",
        "repository": "取证范围为仓库详情及可读到的 README 摘录",
    }.get(getattr(evidence, "read_scope", None) or "", "")
    if evidence.source_type == "kb":
        return ReportSource(
            number=number, level="kb", label="本地文档", locator=evidence.url, scope="", url=None,
        )
    anchor = urlsplit(url).fragment if url else ""
    if url and (paper := paper_id(url)):
        locator = f"论文编号 {paper}"
        if anchor:
            locator += f" · 链接锚点 {anchor}"
        return ReportSource(
            number=number, level="arxiv", label="arXiv 索引", locator=locator, scope=scope, url=url,
        )
    if url and (parts := github_path(url)):
        locator = f"仓库 {'/'.join(parts[:2])}"
        if len(parts) > 4 and parts[2] == "blob":
            locator += f" · 文件路径 {'/'.join(parts[3:])}"
        elif len(parts) > 3 and parts[2] == "commit":
            locator += f" · 提交 {parts[3]}"
        elif len(parts) > 2:
            locator += f" · {'/'.join(parts[2:])}"
        if anchor:
            locator += f" · 链接锚点 {anchor}"
        return ReportSource(
            number=number, level="github", label="GitHub 索引",
            locator=locator, scope=scope, url=url,
        )
    return ReportSource(
        number=number, level="web", label="网页来源", locator="页面级", scope="", url=url,
    )


def report_sources(report: str, evidences: list[Evidence]) -> list[ReportSource]:
    return [
        _source_index(number, evidence)
        for number, _, evidence in _references(report, evidences)
        if evidence is not None
    ]


def render_evidence_notes(topic: str, report: str, evidences: list[Evidence]) -> str:
    """Keep the report's footnote numbers and only attach matching saved excerpts."""
    lines = [
        "# 引用核查材料",
        "",
        f"研究课题：{topic}",
        "",
        "编号与报告的脚注对应。请对照原始来源核查结论，摘录为本次研究保存的片段。",
    ]
    references = list(_references(report, evidences))
    if not references:
        lines.extend(["", "这份报告没有可导出的参考来源。"])
    for number, source, evidence in references:
        lines.extend(["", f"## 脚注 {number}", "", source])
        if evidence:
            index = _source_index(number, evidence)
            lines.extend(["", f"{index['label']} · {index['locator']}"])
            if index["scope"]:
                lines.append(index["scope"])
        if evidence and evidence.raw_excerpt.strip():
            lines.extend(["", "保存的摘录", ""])
            lines.extend(f"> {line}" for line in evidence.raw_excerpt.splitlines())
        else:
            lines.extend(["", "此脚注没有可匹配的摘录，请查阅上方来源。"])
    return "\n".join(lines) + "\n"
