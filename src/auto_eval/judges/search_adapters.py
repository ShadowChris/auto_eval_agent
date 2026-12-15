"""JSON body templates and signed search adapters."""
from __future__ import annotations

import hmac
import json
import os
import re
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from ..paths import resolve_project_path

SearchKind = Literal["tavily", "search_internal", "google"]
InternalKind = Literal["search_internal", "google"]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")]
MAX_BODY_TEMPLATE_BYTES = 64 * 1024


class SearchParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchEndpoint(SearchParams):
    kind: InternalKind
    url: str

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username is not None or parts.password is not None
                or not parts.path or parts.query or parts.fragment
                or any(char.isspace() or ord(char) < 32 or char == "\\" for char in value)
                or parts.port == 0):
            raise ValueError("地址必须是无凭据、查询串和片段的完整 HTTP(S) 接口")
        # Sign the exact HTTP path, with no implicit quoting or normalization.
        if requests.Request("POST", value).prepare().path_url != parts.path:
            raise ValueError("接口路径必须已经是规范的 HTTP 路径")
        return value


class LegacySearchProfile(SearchParams):
    endpoint_id: Identifier
    params: dict


class SearchDeployment(SearchParams):
    endpoints: dict[Identifier, SearchEndpoint] = Field(default_factory=dict)
    legacy: dict[InternalKind, LegacySearchProfile] = Field(default_factory=dict)


def load_search_deployment() -> SearchDeployment:
    path = os.environ.get("AUTO_EVAL_SEARCH_CONFIG", "").strip()
    if not path:
        return SearchDeployment()
    try:
        return SearchDeployment.model_validate_json(resolve_project_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, requests.RequestException):
        raise ValueError("服务端检索配置无效，请检查 AUTO_EVAL_SEARCH_CONFIG") from None


def canonical_search_kind(kind: str) -> str:
    return "search_internal" if kind == "search_plan_internal" else kind


def normalize_search_body(kind: SearchKind, params: dict, auth_id: str = "") -> tuple[dict, str]:
    if kind == "tavily":
        if params or auth_id:
            raise ValueError("Tavily 不接受自定义请求体或签名标识")
        return {}, ""
    body = dict(params)
    header_field = "cpId" if kind == "google" else "traffic_identity"
    # Older Web and CLI profiles stored the signature identifier among the body fields.
    legacy_auth_id = body.pop(header_field, None)
    if legacy_auth_id is not None and auth_id and legacy_auth_id != auth_id:
        raise ValueError(f"签名标识与 JSON 中的 {header_field} 不一致，请只填写签名标识")
    auth_id = auth_id or legacy_auth_id
    if not isinstance(auth_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", auth_id):
        raise ValueError(f"请填写有效的 {header_field} 签名标识")
    body.pop("query", None)
    if kind == "search_internal":
        body.pop("sn", None)
    try:
        encoded = json.dumps(body, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("请求体模板必须是有效的 JSON 对象") from None
    if len(encoded) > MAX_BODY_TEMPLATE_BYTES:
        raise ValueError("请求体 JSON 模板不能超过 64 KiB")
    return body, auth_id


@dataclass(frozen=True)
class InternalSearchTarget:
    kind: InternalKind
    url: str
    params: Mapping
    auth_id: str


def direct_search_target(kind: InternalKind, url: str, params: dict, auth_id: str) -> InternalSearchTarget:
    try:
        endpoint = SearchEndpoint(kind=kind, url=url)
    except (ValueError, requests.RequestException):
        raise ValueError("请填写有效的完整 HTTP(S) 接口 URL（包含路径，不含凭据、查询串或片段）") from None
    return InternalSearchTarget(kind, endpoint.url, params, auth_id)


def bind_search_target(
    deployment: SearchDeployment, kind: InternalKind, endpoint_id: str, params: dict, auth_id: str = "",
) -> InternalSearchTarget:
    endpoint = deployment.endpoints.get(endpoint_id)
    if endpoint is None or endpoint.kind != kind:
        raise ValueError("所选检索地址不在该类型的服务端允许列表中")
    body, auth_id = normalize_search_body(kind, params, auth_id)
    return InternalSearchTarget(kind, endpoint.url, body, auth_id)


def legacy_search_target(kind: InternalKind, deployment: SearchDeployment) -> InternalSearchTarget | None:
    profile = deployment.legacy.get(kind)
    if profile is None:
        return None
    return bind_search_target(deployment, kind, profile.endpoint_id, profile.params)


def content_results(rows: list[dict], topk: int) -> list[dict]:
    """Count only usable excerpts against the source's quota."""
    results = []
    for row in rows:
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        url = row.get("url") or row.get("link")
        title = row.get("title")
        results.append({
            "url": url if isinstance(url, str) else "",
            "title": title if isinstance(title, str) else "",
            "snippet": content.strip(),
        })
        if len(results) >= topk:
            break
    return results


def request_internal_search(
    target: InternalSearchTarget, query: str, topk: int, key: str, *, timeout: float,
) -> list[dict]:
    body = {**target.params, "query": query}
    timestamp = str(int(time.time() * 1000))
    if target.kind == "google":
        payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        nonce = os.urandom(32).hex().upper()
        signature = hmac.digest(key.encode("utf-8"), timestamp.encode() + nonce.encode() + payload, "sha256")
        headers = {
            "timestamp": timestamp, "authCode": signature.hex().upper(), "random": nonce,
            "cpId": target.auth_id, "body": payload.decode("latin-1"),
        }
    else:
        body["sn"] = f"document_auto_eval_agent_{uuid.uuid4().hex[:8]}_{timestamp}"
        payload = json.dumps(body).encode("utf-8")
        path = urlsplit(target.url).path
        signed = f"timestamp={timestamp}&url={path}&body=".encode() + payload
        headers = {
            "timestamp": timestamp, "x-traffic-identity": target.auth_id,
            "Authorization": hmac.digest(key.encode("utf-8"), signed, "sha256").hex(),
        }
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            target.url, headers={"Content-Type": "application/json", **headers},
            data=payload, timeout=timeout, allow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            raise requests.HTTPError("搜索服务拒绝请求", response=response)
        body = response.json()
    rows = body.get("data") if isinstance(body, dict) else None
    if target.kind == "search_internal":
        wrapper = body.get("results") if isinstance(body, dict) else None
        rows = wrapper.get("webreader_candidates") if isinstance(wrapper, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("搜索服务返回了无法识别的结果")
    return content_results(rows, topk)
