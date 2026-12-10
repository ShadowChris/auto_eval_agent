"""Collect per-item evidence without making any scoring decisions."""
from __future__ import annotations

import re
from collections.abc import Callable
from threading import Lock
from urllib.parse import urlsplit

from .. import tools
from .schema import FactCheckEvidence, FactCheckSearchCall


def _evidence_url(value: str) -> str | None:
    try:
        parts = urlsplit(value)
        if (parts.scheme in {"https", "http"} and parts.hostname and parts.username is None
                and parts.port != 0 and len(value) <= 2048
                and not any(c.isspace() or ord(c) < 32 or c == "\\" for c in value)):
            return value
    except ValueError:
        pass
    return None


class FactEvidenceRecorder:
    def __init__(self, search: Callable[[str], list[tools.SearchHit]]) -> None:
        self._search = search
        self._lock = Lock()
        self._evidence: dict[str, FactCheckEvidence] = {}
        self._keys: dict[tuple, str] = {}
        self._search_urls: dict[str, tools.SearchHit] = {}
        self._visible_ids: set[str] = set()
        self.search_calls: list[FactCheckSearchCall] = []

    def _record(self, **fields) -> str:
        key = (fields["kind"], fields.get("url"), fields["title"], fields["excerpt"])
        with self._lock:
            if key not in self._keys:
                evidence_id = f"E{len(self._evidence) + 1}"
                self._keys[key] = evidence_id
                self._evidence[evidence_id] = FactCheckEvidence(id=evidence_id, **fields)
            return self._keys[key]

    def context(self, content: str) -> str:
        evidence_id = self._record(kind="context", title="输入上下文", excerpt=content)
        self._visible_ids.add(evidence_id)
        return evidence_id

    def observe_tool_result(self, name: str, args: dict | None, result: str) -> None:
        # The judge loop reports only results actually delivered; timed-out threads
        # may still finish and register evidence that was never seen by the judge.
        ids = [] if result.startswith("(") else re.findall(r"^\[(E[1-9][0-9]*)\] ", result, re.MULTILINE)
        with self._lock:
            self._visible_ids.update(ids)
            hits = [self._evidence[key] for key in ids if key in self._evidence and self._evidence[key].kind == "search"]
        if name != "web_search":
            return
        query = (args or {}).get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            self.search_calls.append(FactCheckSearchCall(query="", status="invalid_query", hits=[]))
        else:
            status = "timeout" if result.startswith("(工具超时") else (
                "error" if result.startswith("(工具出错") else "ok" if hits else "empty"
            )
            self.search_calls.append(FactCheckSearchCall(query=query.strip(), status=status, hits=hits))

    def search(self, query: str) -> list[str]:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            return []
        found = []
        for hit in self._search(query.strip()):
            url = _evidence_url(hit["url"])
            if not url:
                # Some adapters return an aggregate without a verifiable source URL.
                continue
            title = " ".join(hit["title"].split())[:300]
            excerpt = " ".join(hit["snippet"].split())[:1200]
            if not (title or excerpt):
                continue
            with self._lock:
                self._search_urls.setdefault(url, hit)
            evidence_id = self._record(kind="search", title=title, excerpt=excerpt, url=url, provider=hit["provider"])
            found.append(f"[{evidence_id}] {title}\nURL: {url}\n摘要: {excerpt}")
        return found

    def fetch(self, url: str) -> str:
        if not isinstance(url, str):
            return "(抓取失败: 无效网址)"
        with self._lock:
            hit = self._search_urls.get(url)
        if hit is None:
            return "(抓取失败: 只允许打开本题检索返回的 URL)"
        text = tools.fetch_page(url, max_chars=2400, public_only=True)
        if not text or text.startswith("(抓取失败"):
            return text or "(抓取失败: 网页正文为空)"
        evidence_id = self._record(kind="page", title=hit["title"][:300], excerpt=text, url=url, provider=hit["provider"])
        return f"[{evidence_id}] {text}"

    def calculate(self, expression: str) -> str:
        if (not isinstance(expression, str) or "**" in expression
                or not re.fullmatch(r"[0-9+*/%().\s-]{1,128}", expression)):
            return "(仅支持基本四则运算)"
        expression = " ".join(expression.split())
        value = tools.calculate(expression)
        if value.startswith("("):
            return value
        excerpt = f"{expression} = {value}"
        evidence_id = self._record(kind="calculation", title="算式复核", excerpt=excerpt)
        return f"[{evidence_id}] {excerpt}"

    def snapshot(self) -> dict[str, FactCheckEvidence]:
        with self._lock:
            return {key: record for key, record in self._evidence.items() if key in self._visible_ids}
