"""任务类新批次的服务端默认值；运行中的任务使用各自的参数快照。"""
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .provider_storage import atomic_json_write
from .tasks import DEFAULT_OPERATION_CONCURRENCY


class RequestRate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_requests: int = Field(ge=1, le=10_000)
    window_seconds: float = Field(ge=0.1, le=3600)
    strategy: Literal["smooth"] = "smooth"


class BatchDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    concurrency: int = Field(ge=1, le=64)
    eval_timeout_s: int = Field(ge=30, le=3600)
    request_rate_limit: RequestRate


BUILTIN = BatchDefaults(
    concurrency=DEFAULT_OPERATION_CONCURRENCY, eval_timeout_s=300,
    request_rate_limit=RequestRate(max_requests=9, window_seconds=1),
)


def read_defaults(root: Path) -> BatchDefaults | None:
    path = root / "web_settings" / "operation_batch.json"
    try:
        return BatchDefaults.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("批跑默认参数无法读取，使用内置值：%s", path)
        return None


def save_defaults(root: Path, defaults: BatchDefaults) -> None:
    atomic_json_write(root / "web_settings" / "operation_batch.json", defaults.model_dump())


def apply_defaults(options: dict, defaults: BatchDefaults) -> dict:
    values = defaults.model_dump()
    if "eval_timeout" in options:
        values.pop("eval_timeout_s")
    rate = options.get("request_rate_limit")
    if isinstance(rate, dict):
        options = {**options, "request_rate_limit": {**values["request_rate_limit"], **rate}}
    return {**values, **options}
