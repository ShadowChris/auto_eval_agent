"""Managed search providers for the text QA workspace."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4
from weakref import WeakValueDictionary

import httpx
import requests
from cryptography.fernet import InvalidToken
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.concurrency import run_in_threadpool

from ..judges import tools
from ..judges.search_adapters import (
    InternalSearchTarget,
    SearchDeployment,
    SearchKind,
    bind_search_target,
    direct_search_target,
    load_search_deployment,
    normalize_search_body,
)
from .provider_storage import STORE_LOCK, atomic_json_write, provider_fernet
from .search_concurrency import SearchConcurrencyGate, SearchQueueTimeout

DEFAULT_SEARCH_CONCURRENCY = 8
MAX_SEARCH_CONCURRENCY = 64
_SEARCH_GATES: WeakValueDictionary[str, SearchConcurrencyGate] = WeakValueDictionary()


def _max_concurrency(record: dict) -> int:
    return record.get("max_concurrency", DEFAULT_SEARCH_CONCURRENCY)


def _search_gate(record: dict) -> SearchConcurrencyGate:
    # Called under STORE_LOCK so all revisions of the same provider share its in-flight count.
    provider_id = record["id"]
    limit = _max_concurrency(record)
    gate = _SEARCH_GATES.get(provider_id)
    if gate is None:
        gate = _SEARCH_GATES[provider_id] = SearchConcurrencyGate(limit)
    else:
        gate.set_limit(limit)
    return gate


class SearchCredentialPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr | None = None

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr | None) -> SecretStr | None:
        key = value.get_secret_value().strip() if value else ""
        if len(key) > 512:
            raise ValueError("API Key 太长")
        return SecretStr(key) if key else None


class SearchProviderPayload(SearchCredentialPayload):
    name: str = Field(min_length=1, max_length=80)
    kind: SearchKind = "tavily"
    base_url: str = Field(default="", max_length=2048)
    endpoint_id: str = Field(default="", max_length=128)
    auth_id: str = Field(default="", max_length=128)
    params: dict = Field(default_factory=dict)
    priority: int | None = Field(default=None, ge=1, le=9999)
    max_concurrency: int | None = Field(default=None, strict=True, ge=1, le=MAX_SEARCH_CONCURRENCY)
    enabled: bool = True

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class SearchProviderTestPayload(SearchCredentialPayload):
    provider_id: str = Field(default="", max_length=64)
    kind: SearchKind | None = None
    base_url: str | None = Field(default=None, max_length=2048)
    endpoint_id: str | None = Field(default=None, max_length=128)
    auth_id: str | None = Field(default=None, max_length=128)
    params: dict | None = None
    query: str = Field(default="", max_length=500)


class SearchProviderMovePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    direction: Literal["up", "down"]


@dataclass(frozen=True)
class ResolvedSearchProvider:
    id: str
    revision: str
    name: str
    api_key: SecretStr
    target: InternalSearchTarget | None = None
    gate: SearchConcurrencyGate | None = None

    @property
    def kind(self) -> SearchKind:
        return self.target.kind if self.target else "tavily"

    @property
    def cache_revision(self) -> str:
        if not self.target:
            return self.revision
        return self.revision + ":" + sha256(self.target.url.encode()).hexdigest()[:16]

    def request(self, query: str, topk: int, timeout: float) -> list[dict]:
        key = self.api_key.get_secret_value()
        deadline = time.monotonic() + timeout
        with self.gate.slot(deadline) if self.gate else nullcontext():
            remaining = max(0.001, deadline - time.monotonic())
            if self.target:
                return tools.request_internal_search(self.target, query, topk, key, timeout=remaining)
            return tools.managed_tavily_request(query, topk, key, timeout=min(remaining, 5.0))

    def public_snapshot(self) -> dict:
        return {"id": self.id, "revision": self.revision, "name": self.name, "kind": self.kind}


def _target(
    kind: SearchKind, base_url: str, endpoint_id: str, params: dict, auth_id: str,
    deployment: SearchDeployment | None = None,
) -> InternalSearchTarget | None:
    if kind == "tavily":
        if base_url or endpoint_id:
            raise ValueError("Tavily 不接受自定义地址")
        normalize_search_body(kind, params, auth_id)
        return None
    if base_url:
        body, auth_id = normalize_search_body(kind, params, auth_id)
        return direct_search_target(kind, base_url, body, auth_id)
    if not endpoint_id:
        raise ValueError("请填写完整接口 URL")
    return bind_search_target(deployment or load_search_deployment(), kind, endpoint_id, params, auth_id)


def _is_local_config_request(request: Request) -> bool:
    # There is no admin login in this service. Only accept new network targets
    # through local access (including a local SSH tunnel), not a shared ingress.
    def is_loopback(host: str) -> bool:
        try:
            return ip_address(host).is_loopback
        except ValueError:
            return False

    if not request.client or not is_loopback(request.client.host):
        return False
    if request.url.hostname != "localhost" and not is_loopback(request.url.hostname or ""):
        return False
    if any(name in request.headers for name in ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto")):
        return False
    origin = request.headers.get("origin")
    return request.headers.get("sec-fetch-site") != "cross-site" and (
        origin is None or origin == f"{request.url.scheme}://{request.url.netloc}"
    )


class SearchProviderStore:
    def __init__(self, settings_dir: Path):
        self.path = settings_dir / "search_providers.json"
        self.key_path = settings_dir / ".llm_provider_key"

    def _load(self) -> list[dict]:
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            raise ValueError("无法读取搜索服务配置") from exc
        fields = {"id", "revision", "name", "kind", "priority", "enabled", "key_encrypted"}
        if not isinstance(records, list) or not all(
            isinstance(record, dict)
            and fields <= record.keys()
            and isinstance(record["priority"], int)
            and type(_max_concurrency(record)) is int
            and 1 <= _max_concurrency(record) <= MAX_SEARCH_CONCURRENCY
            and isinstance(record["key_encrypted"], str)
            and record["kind"] in ("tavily", "search_internal", "google")
            for record in records
        ):
            raise ValueError("搜索服务配置格式无效")
        return sorted(records, key=lambda record: record["priority"])

    @staticmethod
    def _public(record: dict) -> dict:
        params = dict(record.get("params", {}))
        auth_id = record.get("auth_id", "")
        if record["kind"] != "tavily":
            legacy_auth_id = params.pop("cpId" if record["kind"] == "google" else "traffic_identity", "")
            auth_id = auth_id or legacy_auth_id
        return {
            **{key: record[key] for key in ("id", "revision", "name", "kind", "priority", "enabled")},
            "is_default": bool(record["enabled"] and record.get("is_default")),
            "max_concurrency": _max_concurrency(record),
            "endpoint_id": record.get("endpoint_id", ""),
            "base_url": record.get("base_url", ""),
            "auth_id": auth_id,
            "params": params,
            "has_api_key": bool(record.get("key_encrypted")),
        }

    def list_public(self) -> list[dict]:
        return [self._public(record) for record in self._load()]

    def save(self, payload: SearchProviderPayload, provider_id: str | None = None) -> dict:
        with STORE_LOCK:
            records = self._load()
            previous = next((item for item in records if item["id"] == provider_id), None)
            if provider_id and previous is None:
                raise KeyError(provider_id)
            base_url = payload.base_url.strip()
            endpoint_id = "" if base_url else payload.endpoint_id
            same_connection = previous is not None and (payload.kind, base_url, endpoint_id) == (
                previous["kind"], previous.get("base_url", ""), previous.get("endpoint_id", ""),
            )
            if previous and not same_connection and not payload.api_key:
                raise ValueError("变更检索类型或地址时，请重新填写 API Key")
            params, auth_id = normalize_search_body(payload.kind, payload.params, payload.auth_id.strip())
            # Permit disabling a saved entry even if its allowlisted address has been revoked.
            if payload.enabled or not same_connection:
                _target(payload.kind, base_url, endpoint_id, params, auth_id)
            encrypted = previous.get("key_encrypted") if previous else None
            if payload.api_key:
                encrypted = provider_fernet(self.key_path).encrypt(
                    payload.api_key.get_secret_value().encode("utf-8")
                ).decode("ascii")
            if not encrypted:
                raise ValueError("新增搜索服务必须填写 API Key")
            priority = payload.priority
            if priority is None:
                priority = previous["priority"] if previous else (records[-1]["priority"] + 1 if records else 100)
            record = payload.model_dump(exclude={"api_key"})
            record.update(
                id=provider_id or uuid4().hex, revision=uuid4().hex,
                key_encrypted=encrypted, params=params, base_url=base_url, endpoint_id=endpoint_id, auth_id=auth_id,
                priority=priority, is_default=bool(payload.enabled and previous and previous.get("is_default")),
                max_concurrency=payload.max_concurrency or _max_concurrency(previous or {}),
            )
            if previous is None:
                records.append(record)
            else:
                records[records.index(previous)] = record
            atomic_json_write(self.path, records)
            _search_gate(record)
            return self._public(record)

    def set_default(self, provider_id: str) -> list[dict]:
        with STORE_LOCK:
            records = self._load()
            selected = next((record for record in records if record["id"] == provider_id), None)
            if selected is None:
                raise KeyError(provider_id)
            if not selected["enabled"]:
                raise ValueError("请先启用搜索服务，再设为默认")
            for record in records:
                record["is_default"] = record is selected
            atomic_json_write(self.path, records)
            return [self._public(record) for record in records]

    def move(self, provider_id: str, direction: Literal["up", "down"]) -> list[dict]:
        with STORE_LOCK:
            records = self._load()
            index = next((i for i, record in enumerate(records) if record["id"] == provider_id), None)
            if index is None:
                raise KeyError(provider_id)
            neighbor = index - 1 if direction == "up" else index + 1
            if 0 <= neighbor < len(records):
                records[index], records[neighbor] = records[neighbor], records[index]
                for priority, record in enumerate(records, start=1):
                    record["priority"] = priority
                atomic_json_write(self.path, records)
            return [self._public(record) for record in records]

    def delete(self, provider_id: str) -> None:
        with STORE_LOCK:
            records = self._load()
            retained = [record for record in records if record["id"] != provider_id]
            if len(retained) == len(records):
                raise KeyError(provider_id)
            atomic_json_write(self.path, retained)

    def _resolve(
        self, provider_id: str, *, for_test: bool,
    ) -> tuple[tuple[ResolvedSearchProvider, ...], bool]:
        with STORE_LOCK:
            records = self._load()
            if provider_id:
                record = next((item for item in records if item["id"] == provider_id), None)
                if record is None:
                    raise KeyError(provider_id)
                if not for_test and not record["enabled"]:
                    raise ValueError("所选搜索服务已停用")
                records = [record]
            else:
                if records and not any(record["enabled"] for record in records):
                    return (), True
                records = [record for record in records if record["enabled"]]
                # Stable sort: try the default first, preserving list order for its backups.
                records.sort(key=lambda record: not record.get("is_default", False))
            if not records:
                return (), False
            deployment = load_search_deployment() if any(
                record["kind"] != "tavily" and not record.get("base_url") for record in records
            ) else None
            targets = [
                _target(record["kind"], record.get("base_url", ""), record.get("endpoint_id", ""),
                        record.get("params", {}), record.get("auth_id", ""), deployment)
                for record in records
            ]
            try:
                fernet = provider_fernet(self.key_path)
                return tuple(
                    ResolvedSearchProvider(
                        id=record["id"], revision=record["revision"], name=record["name"],
                        api_key=SecretStr(fernet.decrypt(record["key_encrypted"].encode("ascii")).decode("utf-8")),
                        target=target, gate=_search_gate(record),
                    )
                    for record, target in zip(records, targets)
                ), True
            except (InvalidToken, ValueError, OSError) as exc:
                raise ValueError("无法解密搜索 API Key，请检查服务端凭据配置") from exc

    def resolve(self, provider_id: str = "", *, for_test: bool = False) -> tuple[ResolvedSearchProvider, ...]:
        return self._resolve(provider_id, for_test=for_test)[0]

    def resolve_selection(self, provider_id: str = "") -> tuple[tuple[ResolvedSearchProvider, ...], bool]:
        """Return resolved sources plus whether a saved search configuration exists."""
        return self._resolve(provider_id, for_test=False)

    def draft(self, payload: SearchProviderTestPayload, *, allow_direct: bool) -> ResolvedSearchProvider:
        with STORE_LOCK:
            previous = None
            if payload.provider_id:
                previous = next((row for row in self._load() if row["id"] == payload.provider_id), None)
                if previous is None:
                    raise KeyError(payload.provider_id)
            existing = self._public(previous) if previous else {}
            kind = payload.kind or existing.get("kind", "tavily")
            base_url = payload.base_url.strip() if payload.base_url is not None else existing.get("base_url", "")
            if base_url and not allow_direct:
                raise PermissionError("自定义接口 URL 请通过服务本机或 SSH 隧道配置和试搜")
            endpoint_id = "" if base_url else (
                payload.endpoint_id if payload.endpoint_id is not None else existing.get("endpoint_id", "")
            )
            auth_id = payload.auth_id.strip() if payload.auth_id is not None else existing.get("auth_id", "")
            params = payload.params if payload.params is not None else existing.get("params", {})
            target = _target(kind, base_url, endpoint_id, params, auth_id)
            key = payload.api_key
            if key is None and previous:
                if (kind, base_url, endpoint_id) != (
                    previous["kind"], previous.get("base_url", ""), previous.get("endpoint_id", ""),
                ):
                    raise ValueError("变更检索类型或地址时，请重新填写 API Key")
                try:
                    key = SecretStr(provider_fernet(self.key_path).decrypt(previous["key_encrypted"].encode()).decode())
                except (InvalidToken, ValueError, OSError):
                    raise ValueError("无法解密搜索 API Key，请检查服务端凭据配置") from None
            if key is None:
                raise ValueError("请先填写搜索 API Key")
            return ResolvedSearchProvider("", "", "", key, target, _search_gate(previous) if previous else None)


def create_search_provider_router(get_store: Callable[[], SearchProviderStore]) -> APIRouter:
    router = APIRouter(prefix="/api/search-providers")

    async def read_payload(request: Request) -> SearchProviderPayload:
        try:
            return SearchProviderPayload.model_validate(await request.json())
        except ValueError:
            # Do not expose Pydantic's raw input in a credential endpoint.
            raise HTTPException(422, "搜索服务配置无效，请检查类型、名称、API Key 和最大并发数（1–64）") from None

    @router.get("")
    def list_providers() -> dict:
        try:
            items = get_store().list_public()
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc
        try:
            endpoints = load_search_deployment().endpoints
        except ValueError as exc:
            return {"items": items, "endpoints": [], "deployment_error": str(exc)}
        return {"items": items, "endpoints": [{"id": key, "kind": item.kind} for key, item in endpoints.items()]}

    async def save_provider(request: Request, provider_id: str | None = None) -> dict:
        payload = await read_payload(request)
        if payload.base_url.strip() and not _is_local_config_request(request):
            raise HTTPException(403, "自定义接口 URL 请通过服务本机或 SSH 隧道配置和试搜")
        try:
            return {"provider": await run_in_threadpool(get_store().save, payload, provider_id)}
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, "无法保存搜索服务配置") from exc

    @router.post("", status_code=201)
    async def create(request: Request) -> dict:
        return await save_provider(request)

    @router.put("/{provider_id}")
    async def update(provider_id: str, request: Request) -> dict:
        return await save_provider(request, provider_id)

    @router.post("/{provider_id}/default")
    def set_default(provider_id: str) -> dict:
        try:
            return {"items": get_store().set_default(provider_id)}
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, "无法保存默认搜索服务") from exc

    @router.post("/{provider_id}/move")
    def move(provider_id: str, payload: SearchProviderMovePayload) -> dict:
        try:
            return {"items": get_store().move(provider_id, payload.direction)}
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(500, "无法保存搜索服务顺序") from exc

    @router.delete("/{provider_id}")
    def delete(provider_id: str) -> dict:
        try:
            get_store().delete(provider_id)
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(500, "无法删除搜索服务配置") from exc
        return {"ok": True}

    def saved_for_test(provider_id: str) -> ResolvedSearchProvider:
        try:
            (provider,) = get_store().resolve(provider_id, for_test=True)
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return provider

    def probe(provider: ResolvedSearchProvider, query: str = "") -> dict:
        started = time.monotonic()
        label = {"tavily": "Tavily", "search_internal": "内部检索", "google": "Google 检索"}[provider.kind]
        query = query.strip() or ("Tavily search" if provider.kind == "tavily" else "搜索接口连通性测试")
        try:
            results = provider.request(query, 1, 10.0 if provider.target else 5.0)
        except (httpx.HTTPStatusError, requests.HTTPError) as exc:
            status = exc.response.status_code
            if status in (401, 403):
                detail = f"{label} 鉴权失败，请检查 API Key 和账号权限。"
            elif status == 429:
                detail = f"{label} 请求受限，请检查调用频率或账号额度。"
            else:
                detail = f"{label} 请求失败（HTTP {status}）。"
            raise HTTPException(502, detail) from None
        except SearchQueueTimeout:
            raise HTTPException(504, f"{label} 已达到最大并发，等待超时，请稍后重试。") from None
        except (httpx.TimeoutException, requests.Timeout):
            raise HTTPException(504, f"连接 {label} 超时，请检查服务端网络。") from None
        except ValueError:
            raise HTTPException(502, f"{label} 返回了无法识别的搜索结果。") from None
        except Exception:
            raise HTTPException(502, f"{label} 请求失败，请检查 API Key、额度或服务端网络") from None
        return {"ok": True, "count": len(results), "elapsed_ms": round((time.monotonic() - started) * 1000)}

    @router.post("/test")
    async def test_draft(request: Request) -> dict:
        try:
            payload = SearchProviderTestPayload.model_validate(await request.json())
        except ValueError:
            raise HTTPException(422, "无效的检索测试配置，请检查 API Key 和请求体 JSON。") from None
        try:
            provider = await run_in_threadpool(get_store().draft, payload, allow_direct=_is_local_config_request(request))
        except KeyError:
            raise HTTPException(404, "搜索服务不存在") from None
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return await run_in_threadpool(probe, provider, payload.query)

    @router.post("/{provider_id}/test")
    def test_connection(provider_id: str) -> dict:
        return probe(saved_for_test(provider_id))

    return router
