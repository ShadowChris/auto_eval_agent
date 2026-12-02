"""Managed Tavily credentials for the text QA workspace."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4

import httpx
from cryptography.fernet import InvalidToken
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.concurrency import run_in_threadpool

from ..judges.tools import managed_tavily_request
from .provider_storage import STORE_LOCK, atomic_json_write, provider_fernet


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
    kind: Literal["tavily"] = "tavily"
    priority: int = Field(default=100, ge=1, le=9999)
    enabled: bool = True

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class SearchProviderTestPayload(SearchCredentialPayload):
    provider_id: str = Field(default="", max_length=64)


@dataclass(frozen=True)
class ResolvedSearchProvider:
    id: str
    revision: str
    name: str
    api_key: SecretStr

    def public_snapshot(self) -> dict:
        return {"id": self.id, "revision": self.revision, "name": self.name, "kind": "tavily"}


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
            and isinstance(record["key_encrypted"], str)
            for record in records
        ):
            raise ValueError("搜索服务配置格式无效")
        return sorted(records, key=lambda record: record["priority"])

    @staticmethod
    def _public(record: dict) -> dict:
        return {
            **{key: record[key] for key in ("id", "revision", "name", "kind", "priority", "enabled")},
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
            encrypted = previous.get("key_encrypted") if previous else None
            if payload.api_key:
                encrypted = provider_fernet(self.key_path).encrypt(
                    payload.api_key.get_secret_value().encode("utf-8")
                ).decode("ascii")
            if not encrypted:
                raise ValueError("新增搜索服务必须填写 API Key")
            record = payload.model_dump(exclude={"api_key"})
            record.update(
                id=provider_id or uuid4().hex, revision=uuid4().hex,
                key_encrypted=encrypted,
            )
            if previous is None:
                records.append(record)
            else:
                records[records.index(previous)] = record
            atomic_json_write(self.path, records)
            return self._public(record)

    def delete(self, provider_id: str) -> None:
        with STORE_LOCK:
            records = self._load()
            retained = [record for record in records if record["id"] != provider_id]
            if len(retained) == len(records):
                raise KeyError(provider_id)
            atomic_json_write(self.path, retained)

    def resolve(self, provider_id: str = "", *, for_test: bool = False) -> tuple[ResolvedSearchProvider, ...]:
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
                records = [record for record in records if record["enabled"]]
            if not records:
                return ()
            try:
                fernet = provider_fernet(self.key_path)
                return tuple(
                    ResolvedSearchProvider(
                        id=record["id"], revision=record["revision"], name=record["name"],
                        api_key=SecretStr(fernet.decrypt(record["key_encrypted"].encode("ascii")).decode("utf-8")),
                    )
                    for record in records
                )
            except (InvalidToken, ValueError, OSError) as exc:
                raise ValueError("无法解密搜索 API Key，请检查服务端凭据配置") from exc


def create_search_provider_router(get_store: Callable[[], SearchProviderStore]) -> APIRouter:
    router = APIRouter(prefix="/api/search-providers")

    async def read_payload(request: Request) -> SearchProviderPayload:
        try:
            return SearchProviderPayload.model_validate(await request.json())
        except ValueError:
            # Do not expose Pydantic's raw input in a credential endpoint.
            raise HTTPException(422, "搜索服务配置无效，请检查名称、Tavily Key 和优先级（1–9999）") from None

    @router.get("")
    def list_providers() -> dict:
        try:
            return {"items": get_store().list_public()}
        except ValueError as exc:
            raise HTTPException(500, str(exc)) from exc

    async def save_provider(request: Request, provider_id: str | None = None) -> dict:
        payload = await read_payload(request)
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

    @router.delete("/{provider_id}")
    def delete(provider_id: str) -> dict:
        try:
            get_store().delete(provider_id)
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(500, "无法删除搜索服务配置") from exc
        return {"ok": True}

    def get_saved_key(provider_id: str) -> SecretStr:
        try:
            (provider,) = get_store().resolve(provider_id, for_test=True)
        except KeyError as exc:
            raise HTTPException(404, "搜索服务不存在") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return provider.api_key

    def probe_tavily(api_key: SecretStr) -> dict:
        started = time.monotonic()
        try:
            results = managed_tavily_request("Tavily search", 1, api_key.get_secret_value())
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                detail = "Tavily 鉴权失败，请检查 API Key 和账号权限。"
            elif status == 429:
                detail = "Tavily 请求受限，请检查调用频率或账号额度。"
            else:
                detail = f"Tavily 请求失败（HTTP {status}）。"
            raise HTTPException(502, detail) from None
        except httpx.TimeoutException:
            raise HTTPException(504, "连接 Tavily 超时，请检查服务端网络。") from None
        except ValueError:
            raise HTTPException(502, "Tavily 返回了无法识别的搜索结果。") from None
        except Exception:
            raise HTTPException(502, "Tavily 请求失败，请检查 API Key、额度或服务端网络") from None
        return {"ok": True, "count": len(results), "elapsed_ms": round((time.monotonic() - started) * 1000)}

    @router.post("/test")
    async def test_draft(request: Request) -> dict:
        try:
            payload = SearchProviderTestPayload.model_validate(await request.json())
        except ValueError:
            raise HTTPException(422, "无效的 Tavily 测试配置，请检查 API Key。") from None
        if payload.api_key:
            return await run_in_threadpool(probe_tavily, payload.api_key)
        if payload.provider_id:
            return await run_in_threadpool(lambda: probe_tavily(get_saved_key(payload.provider_id)))
        raise HTTPException(422, "请先填写 Tavily API Key。")

    @router.post("/{provider_id}/test")
    def test_connection(provider_id: str) -> dict:
        return probe_tavily(get_saved_key(provider_id))

    return router
