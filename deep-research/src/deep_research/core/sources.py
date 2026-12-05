"""Keep track of sources returned by reader tools, separately from search hits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from deep_research.agents.state import Evidence, ReadScope

_PAPER_PATH = re.compile(
    r"/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[a-z][a-z.-]+/\d{7})(?:v\d+)?)(?:\.pdf)?/?$",
    re.IGNORECASE,
)
_PAPER_HOSTS = {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}
_KB_HEADER = re.compile(r"^\[\d+\] 来源：(.+)\n位置：([^\n]+)\n标题：[^\n]*\n片段：\n")


def paper_id(url: str) -> str | None:
    parsed = urlsplit(url)
    if parsed.hostname in _PAPER_HOSTS and (match := _PAPER_PATH.fullmatch(parsed.path)):
        return match[1]
    return None


def github_path(url: str) -> list[str]:
    parsed = urlsplit(url)
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname == "api.github.com" and parts[0] == "repos":
        parts = parts[1:]
    elif parsed.hostname not in {"github.com", "www.github.com"}:
        return []
    if len(parts) < 2 or not all(re.fullmatch(r"[\w.-]+", part, re.ASCII) for part in parts[:2]):
        return []
    return [parts[0], parts[1].removesuffix(".git"), *parts[2:]]


def page_key(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
        if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.username is None:
            return parsed._replace(
                netloc=parsed.netloc.lower(), path=parsed.path or "/", fragment=""
            ).geturl()
    except ValueError:
        pass
    return None


def _url_keys(url: str) -> list[str]:
    if not (page := page_key(url)):
        return []
    if paper := paper_id(page):
        # The URL stays as observed. Only equivalent paper representations share an index.
        return [page, f"arxiv:{paper}"]
    if len(repo := github_path(page)) == 2:
        return [page, f"github:{'/'.join(repo).lower()}"]
    return [page]


@dataclass(frozen=True)
class ReadSource:
    url: str
    scope: ReadScope
    text: str


class SourceReads:
    def __init__(self) -> None:
        self._sources: dict[str, ReadSource] = {}
        self._local: dict[tuple[str, str], str] = {}

    def record(self, tool: str, args: dict[str, object], result: str) -> None:
        text = result.removeprefix(f"<external_data tool={tool}>\n").removesuffix("\n</external_data>")
        if tool == "search_knowledge_base":
            for section in text.split("\n\n---\n\n"):
                if match := _KB_HEADER.match(section):
                    path, anchor = match.groups()
                    excerpt = "\n".join(line.removeprefix("> ") for line in section[match.end():].splitlines())
                    if excerpt.strip():
                        local_key = (path.strip(), anchor.strip())
                        self._local[local_key] = self._local.get(local_key, "") + "\n" + excerpt
            return
        header, separator, body = text.partition("\n\n")
        if not separator or not body.strip():
            return

        urls = []
        if tool == "fetch_page" and header.startswith("Content of ") and header.endswith(":"):
            url = header.removeprefix("Content of ")[:-1].strip()
            scope: ReadScope = "page"
            content = body
            requested = args.get("url")
            if isinstance(requested, str):
                urls.append(requested)
        elif tool in {"get_paper", "get_repo_detail"}:
            if not (match := re.search(r"^url: (\S+)$", header, re.MULTILINE)):
                return
            url = match[1]
            if tool == "get_paper":
                scope = "abstract"
                content = body.removeprefix("Abstract:\n")
            else:
                scope = "repository"
                content = text
        else:
            return
        if not page_key(url) or not content.strip():
            return

        source = ReadSource(url, scope, content)
        for alias in [url, *urls]:
            for key in _url_keys(alias):
                previous = self._sources.get(key)
                # A later abstract must not replace already fetched paper text.
                if previous is None or previous.scope != "page" or scope == "page":
                    self._sources[key] = source
        if (paper := paper_id(url)) and (base := re.sub(r"v\d+$", "", paper)) != paper:
            self._sources.setdefault(f"arxiv:{base}", source)

    def verify(self, evidences: list[Evidence]) -> list[Evidence]:
        kept = []
        for evidence in evidences:
            source = next(
                (self._sources[key] for key in _url_keys(evidence.url) if key in self._sources),
                None,
            )
            if source is None:
                continue
            evidence.url = source.url
            evidence.read_scope = source.scope
            if paper_id(source.url):
                evidence.source_type = "arxiv"
            elif github_path(source.url):
                evidence.source_type = "github"
            else:
                evidence.source_type = "web"
            excerpt = " ".join(evidence.raw_excerpt.split())
            evidence.raw_excerpt = (
                excerpt if excerpt and excerpt in " ".join(source.text.split()) else ""
            )
            kept.append(evidence)
        return kept

    def verify_local(self, evidences: list[Evidence]) -> list[Evidence]:
        """Use only the document and location returned by the knowledge-base search."""
        kept = []
        for evidence in evidences:
            path, _, anchor = evidence.url.partition(" · ")
            candidates = [
                (key, text) for key, text in self._local.items()
                if key[0].replace("\\", "/") == path.strip().replace("\\", "/")
                and (not anchor or key[1] == anchor.strip())
            ]
            excerpt = " ".join(evidence.raw_excerpt.split())
            if not anchor and excerpt and len(candidates) > 1:
                candidates = [(key, text) for key, text in candidates if excerpt in " ".join(text.split())]
            if len(candidates) != 1:
                continue
            (stored_path, stored_anchor), text = candidates[0]
            evidence.url = f"{stored_path} · {stored_anchor}"
            evidence.source_type = "kb"
            evidence.read_scope = None
            evidence.raw_excerpt = excerpt if excerpt in " ".join(text.split()) else ""
            kept.append(evidence)
        return kept
