"""裁判可用的工具：web_search / fetch_page / calculate / python_run。

- web_search：Tavily/SerpAPI/Bing 三选一联网搜索，外加内部搜索代理
  google（HMAC-SHA256 认证）和 search_plan_internal（搜索规划引擎）；
- fetch_page：抓取网页正文，深挖核实；
- calculate：安全求值算术表达式（AST 白名单），核查计算题；
- python_run：受限执行 Python（子进程+超时），核查编程/逻辑题（默认关，注意安全）。
"""
from __future__ import annotations

import ast
import json
import operator
import os
import subprocess
import sys
import time
from functools import partial
from urllib.parse import quote
from os import urandom
import hashlib, hmac, uuid

import httpx
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable
import requests
from pydantic import SecretStr

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "联网搜索以核实事实或查找权威答案。事实/时新信息核查首选。",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "搜索查询词"}},
            "required": ["query"],
        },
    },
}

FETCH_PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_page",
        "description": "抓取指定网页正文，深入核实搜索结果中的具体细节。输入完整 URL。",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "要抓取的网页 URL"}},
            "required": ["url"],
        },
    },
}

CALCULATE_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "安全求值算术表达式（仅支持数字与 + - * / ** % // 和括号），用于核查计算题答案。",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "算术表达式，如 17*24"}},
            "required": ["expression"],
        },
    },
}

PYTHON_RUN_TOOL = {
    "type": "function",
    "function": {
        "name": "python_run",
        "description": "执行一段 Python 代码并返回 stdout，用于核查编程题/逻辑（如运行样例代码看输出）。仅必要时使用。",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "要执行的 Python 代码"}},
            "required": ["code"],
        },
    },
}

_KEY_ENV = {"tavily": "TAVILY_API_KEY", "serpapi": "SERPAPI_API_KEY", "bing": "BING_API_KEY", "jina": "JINA_API_KEY",
            "google": "GOOGLE_INTERNAL_API_KEY", "search_plan_internal": "SEARCH_PLAN_INTERNAL_API_KEY"}

def _search_tavily(query: str, topk: int, key: str) -> list[dict]:
    r = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": key, "query": query, "max_results": topk},
        timeout=20.0,
        verify=False,  # 企业代理可能导致证书问题
    )
    r.raise_for_status()
    data = r.json()
    return [
        {"url": x.get("url", ""), "title": x.get("title", ""), "snippet": x.get("content", "")}
        for x in data.get("results", [])
    ][:topk]


def managed_tavily_request(query: str, topk: int, key: str, *, timeout: float = 5.0) -> list[dict]:
    """Call Tavily with verified TLS and distinguish an empty search from a malformed response."""
    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": topk},
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not all(isinstance(item, dict) for item in results):
        raise ValueError("Invalid Tavily results")
    return [
        {"url": item.get("url", ""), "title": item.get("title", ""), "snippet": item.get("content", "")}
        for item in results[:topk]
    ]


def _search_serpapi(query: str, topk: int, key: str) -> list[dict]:
    r = httpx.get(
        "https://serpapi.com/search",
        params={"engine": "google", "q": query, "api_key": key},
        timeout=20.0,
    )
    r.raise_for_status()
    data = r.json()
    out: list[dict] = []
    box = data.get("answer_box") or {}
    if box.get("answer"):
        out.append({"url": "", "title": "答案盒", "snippet": box["answer"]})
    if box.get("snippet"):
        out.append({"url": "", "title": "摘要", "snippet": box["snippet"]})
    for x in (data.get("organic_results") or [])[:topk]:
        out.append({"url": x.get("link", ""), "title": x.get("title", ""), "snippet": x.get("snippet", "")})
    return out[:topk]


def _search_bing(query: str, topk: int, key: str) -> list[dict]:
    r = httpx.get(
        "https://api.bing.microsoft.com/v7.0/search",
        headers={"Ocp-Apim-Subscription-Key": key},
        params={"q": query, "count": topk},
        timeout=20.0,
    )
    r.raise_for_status()
    data = r.json()
    webs = (data.get("webPages") or {}).get("value", [])
    return [
        {"url": x.get("url", ""), "title": x.get("name", ""), "snippet": x.get("snippet", "")}
        for x in webs
    ][:topk]


def _search_jina(query: str, topk: int, key: str) -> list[dict]:
    """Jina s.jina.ai 聚合搜索：无需 key 也能用（匿名有共享限速；有 key 提速）。
    返回单条聚合结果（markdown，内部已聚合 google/bing 等多源），截断防爆 token。"""
    headers = {"X-Retain-Images": "none"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    r = httpx.get(f"https://s.jina.ai/{quote(query)}", headers=headers, timeout=25.0)
    r.raise_for_status()
    text = (r.text or "").strip()
    if not text:
        return []
    return [{"url": "", "title": "Jina聚合搜索", "snippet": text[:1500]}]


def _search_google(query: str, topk: int, key: str) -> list[dict]:
    """内部 Google 搜索代理（HMAC-SHA256 认证）。

    使用 requests 而非 httpx：该 API 的 body header 包含非 ASCII 内容，
    httpx 的 header 编码校验严格导致 504，而 requests 兼容良好。
    """

    _GOOGLE_INTERNAL_HOST = "http://10.31.22.115:51516/Opendata_Platform/test/v1/query/get_google_result"
    _GOOGLE_INTERNAL_CP_ID = "56EFB6A2012FD215"

    body = {
        "country": "cn", "dev": "pc", "engine": "google", "lang": "zh",
        "page": 20, "query": query, "tbm": "all",
        "hasContent": "true", "requestTime": 6, "cacheTime": 1,
    }

    body_json = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
    random = urandom(32).hex().upper()
    timestamp = str(int(time.time() * 1000))
    msg = timestamp + random + body_json

    hmac_digest = hmac.new(key.encode("utf-8"), msg.encode("utf-8"), digestmod=hashlib.sha256).digest()
    auth_code = hmac_digest.hex().upper()

    body_encoded = body_json.encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "timestamp": timestamp, "authCode": auth_code, "random": random,
        "cpId": _GOOGLE_INTERNAL_CP_ID,
        "body": body_encoded.decode("latin-1"),  # requests 兼容 latin-1 编码的非 ASCII header
    }

    r = requests.post(_GOOGLE_INTERNAL_HOST, headers=headers, data=body_encoded, timeout=20, verify=False)
    r.raise_for_status()
    data = (r.json()).get("data", [])
    if not data:
        return []
    results: list[dict] = []
    for item in data:
        content = item.get("content", "")
        if content is None:
            continue
        results.append({
            "url": item.get("url", item.get("link", "")),
            "title": item.get("title", ""),
            "snippet": content,
        })
    return results[:topk]


def _search_search_plan_internal(query: str, topk: int, key: str) -> list[dict]:
    """内部搜索规划引擎（HMAC-SHA256 认证），从 webreader_candidates 提取结果。"""

    _SEARCH_PLAN_HOST = "http://10.97.130.186:3399/search-gpt"
    _SEARCH_PLAN_SOURCE = "CC002600"

    sn = f"auto_eval_agent_{uuid.uuid4().hex[:8]}_{int(time.time() * 1000)}"
    req_body = {
        "query": query, "sn": "document_" + sn, "from": _SEARCH_PLAN_SOURCE,
        "sregion": "cn",
        "need_box_ids": [
            "108", "1801", "1311", "109", "200", "9003", "9007", "2601", "2602",
            "11004", "1200", "1221", "1260", "1430", "1002", "1000", "1001",
            "1112", "1113", "1114", "105", "1301", "1448", "1449", "1012",
            "1014", "1013", "1011", "2100", "2102", "2103", "1211", "1230",
            "1310", "1250", "8620", "8621", "8622", "8628", "1051", "4451",
            "1053", "8400", "8401", "8402", "8410", "8411", "1900044",
            "1900045", "1900046", "1900015", "1900011", "1900071", "1900006",
            "1900070", "1900013", "1900040", "1900023", "9995", "7720", "7721",
            "7722", "7723", "7724", "1900043", "2602", "9010",
        ],
    }

    payload = json.dumps(req_body)
    timestamp2 = str(int(time.time() * 1000))
    value = f"timestamp={timestamp2}&url=/search-gpt&body={payload.replace(chr(10), '')}"
    hmac_obj = hmac.new(key.encode("utf-8"), value.encode("utf-8"), hashlib.sha256)
    headers = {
        "Authorization": hmac_obj.hexdigest(),
        "timestamp": timestamp2,
        "Content-Type": "application/json",
        "x-traffic-identity": "total_harmony",
    }

    try:
        r = requests.post(_SEARCH_PLAN_HOST, headers=headers, data=payload.encode(), timeout=20)
        r.raise_for_status()
        data = (r.json()).get("results", {}).get("webreader_candidates", [])
        results: list[dict] = []
        for item in data:
            if item.get("content"):
                results.append({
                    "url": item.get("url", item.get("link", "")),
                    "title": item.get("title", ""),
                    "snippet": item.get("content", ""),
                })
        return results[:topk]
    except Exception:
        return []

_SEARCH_FUNCS = {"tavily": _search_tavily, "serpapi": _search_serpapi, "bing": _search_bing, "jina": _search_jina,
                 "google": _search_google, "search_plan_internal": _search_search_plan_internal}

_SEARCH_CACHE: dict[str, tuple[float, list[str]]] = {}
_SEARCH_TTL = 3600  # 秒，相同 query 在 TTL 内复用结果（去重，省 API 调用）


def _safe_search(fn, query: str, topk: int, key: str) -> list[dict]:
    """单源搜索，失败返回空（容错：某源挂掉/超时不影响其他源）。"""
    try:
        return fn(query, topk, key)
    except Exception:
        return []


def _dedupe_key(item: dict) -> str:
    """去重 key：优先 url；无 url 用 标题+正文前60字 归一化。"""
    url = (item.get("url") or "").strip()
    if url:
        return url
    return ((item.get("title") or "").strip() + (item.get("snippet") or "").strip())[:60].lower()


def _format_search_result(provider: str, item: dict) -> str:
    title = (item.get("title") or "").strip()
    snippet = (item.get("snippet") or "").strip()
    return f"[{provider}] {title}：{snippet}" if title else f"[{provider}] {snippet}"


def managed_tavily_search(
    query: str, *, sources: tuple[tuple[str, SecretStr], ...], topk: int,
) -> list[str]:
    """Try enabled credentials in priority order; retry failures, not empty successful responses."""
    revisions = tuple(revision for revision, _ in sources)
    cache_key = f"managed-tavily:{revisions}:{query}:{topk}"
    now = time.monotonic()
    cached = _SEARCH_CACHE.get(cache_key)
    if cached and now - cached[0] < _SEARCH_TTL:
        return cached[1]
    # Leave time for failover inside the judge's outer tool timeout (12s by default).
    deadline = now + max(0.1, float(os.getenv("AUTO_EVAL_TOOL_TIMEOUT", "12")) - 0.5)
    for index, (_, key) in enumerate(sources):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            items = managed_tavily_request(
                query, topk, key.get_secret_value(),
                timeout=min(5.0, remaining / (len(sources) - index)),
            )
            results = [_format_search_result("tavily", item) for item in items]
        except Exception:
            continue
        _SEARCH_CACHE[cache_key] = (now, results)
        return results
    # Do not cache a service failure (e.g. temporary rate limiting).
    return []


def web_search(query: str, providers=None, topk: int = 3) -> list[str]:
    """多源聚合搜索：并行调所有 providers，按 url 去重 + 交错排序（保多样性）+ 来源标注 + 截断。

    providers: str | list[str]（tavily/serpapi/bing）；配几个用几个，缺 key 的源自动跳过。
    """
    if isinstance(providers, str):
        providers = [providers]
    providers = [p for p in (providers or []) if p]
    if not providers:
        return []
    ck = f"{','.join(sorted(providers))}:{query}:{topk}"
    now = time.monotonic()
    if ck in _SEARCH_CACHE and now - _SEARCH_CACHE[ck][0] < _SEARCH_TTL:
        return _SEARCH_CACHE[ck][1]
    # 并行调各源（线程池），每源各自容错；缺 key / 不支持的源自动跳过
    per_provider: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(providers))) as ex:
        fut_to_p = {}
        for p in providers:
            key = os.environ.get(_KEY_ENV.get(p, ""))
            fn = _SEARCH_FUNCS.get(p)
            if not key or not fn:  # 所有源都需要 key（jina 现也已强制鉴权）
                continue
            fut_to_p[ex.submit(_safe_search, fn, query, topk, key)] = p
        for fut in as_completed(fut_to_p):
            per_provider[fut_to_p[fut]] = fut.result()
    # 交错轮询 + 去重：保证前几条来自不同源，多样性最好；避免某源霸榜
    seen: set[str] = set()
    merged: list[tuple[str, dict]] = []
    ordered = [p for p in providers if p in per_provider]
    max_len = max((len(per_provider[p]) for p in ordered), default=0)
    limit = topk * 2
    for i in range(max_len):
        for p in ordered:
            items = per_provider.get(p, [])
            if i >= len(items):
                continue
            dk = _dedupe_key(items[i])
            if dk in seen:
                continue
            seen.add(dk)
            merged.append((p, items[i]))
            if len(merged) >= limit:
                break
        if len(merged) >= limit:
            break
    # 格式化为字符串（带来源标注 [tavily]/[bing]，便于裁判判断出处权威性）
    out = [_format_search_result(p, item) for p, item in merged]
    _SEARCH_CACHE[ck] = (now, out)
    return out


def fetch_page(url: str, max_chars: int = 2000) -> str:
    try:
        r = httpx.get(
            url, timeout=15.0, follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (auto-eval-agent)"},
        )
        r.raise_for_status()
        text = r.text
        import re
        text = re.sub(r"<script.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as e:
        return f"(抓取失败: {e})"


_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def calculate(expression: str) -> str:
    """安全求值算术表达式（AST 白名单，无名字/属性/调用），核查计算题。"""
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError as e:
        return f"(表达式语法错误: {e})"

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](ev(n.operand))
        raise ValueError("不支持的表达式元素")

    try:
        return str(ev(node))
    except Exception as e:
        return f"(求值失败: {e})"


def python_run(code: str, timeout: int = 5) -> str:
    """受限执行 Python（独立子进程 + 超时 + 输出截断），核查编程/逻辑题。

    安全说明：在隔离子进程里跑裁判决定要跑的代码；仅用于可信评测环境，
    生产环境应进一步沙箱化（容器/无文件系统等）。
    """
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=timeout,
        )
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if r.returncode != 0:
            return f"(退出码 {r.returncode}) {err[:300]}"
        return out[:500] or "(无输出)"
    except subprocess.TimeoutExpired:
        return "(执行超时)"
    except Exception as e:
        return f"(执行失败: {e})"


def answer_lookup(query: str) -> str:
    """可扩展钩子：接入自有知识库/权威源。默认无实现。"""
    return ""


def build_tools(
    web_search_enabled: bool,
    search_providers,
    search_topk: int,
    fetch_enabled: bool,
    calculate_enabled: bool = True,
    python_enabled: bool = False,
    search_override: Callable[[str], list[str]] | None = None,
):
    """返回 (工具定义列表, 名→可调用函数映射)。web_search 已绑定 providers/topk（多源聚合）。"""
    defs, fmap = [], {}
    if web_search_enabled:
        defs.append(WEB_SEARCH_TOOL)
        fmap["web_search"] = search_override or partial(web_search, providers=search_providers, topk=search_topk)
    if fetch_enabled:
        defs.append(FETCH_PAGE_TOOL)
        fmap["fetch_page"] = fetch_page
    if calculate_enabled:
        defs.append(CALCULATE_TOOL)
        fmap["calculate"] = calculate
    if python_enabled:
        defs.append(PYTHON_RUN_TOOL)
        fmap["python_run"] = python_run
    return defs, fmap
