from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest
import yaml

from auto_eval import media, operation_keyframes
from auto_eval.config import load_config
from auto_eval.paths import PROJECT_ROOT
from auto_eval.web import operation_versions, server
from auto_eval.web.operation_media import _operation_timing, prepare_cached_operation_item
from auto_eval.web.operation_runs import evaluation_snapshot, frame_algorithm_version
from auto_eval.web.operation_versions import (
    DEFAULT_KEYFRAME_VERSION,
    DEFAULT_STANDARD_VERSION,
    LEGACY_KEYFRAME_VERSION,
    get_keyframe_version,
    pin_operation_versions,
    standard_snapshot,
)


@pytest.fixture(autouse=True)
def isolated_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(operation_versions, "DEFAULTS_PATH", tmp_path / "settings" / "versions.json")


@pytest.fixture
def bundles(tmp_path, monkeypatch):
    root = tmp_path / "bundles"
    shutil.copytree(operation_versions.BUNDLE_ROOT, root)
    monkeypatch.setattr(operation_versions, "BUNDLE_ROOT", root)
    operation_versions._manifests.cache_clear()
    operation_versions._keyframe_version.cache_clear()
    yield root / "keyframes"
    operation_versions._manifests.cache_clear()
    operation_versions._keyframe_version.cache_clear()


def test_baseline_preserves_original_prompt_policy_and_weight_snapshot():
    expected = evaluation_snapshot(load_config(PROJECT_ROOT / "config"))
    assert standard_snapshot(DEFAULT_STANDARD_VERSION) == expected
    snapshot = standard_snapshot(DEFAULT_STANDARD_VERSION)
    snapshot["templates"].clear()
    assert standard_snapshot(DEFAULT_STANDARD_VERSION) == expected


def test_web_catalog_has_both_real_extractors_and_structured_standard():
    client = TestClient(server.app)
    catalog = client.get("/api/operation/versions").json()
    assert catalog["defaults"] == {
        "keyframe_version": DEFAULT_KEYFRAME_VERSION, "standard_version": DEFAULT_STANDARD_VERSION,
    }
    assert {entry["id"]: entry["updated_at"] for entry in catalog["keyframes"]} == {
        DEFAULT_KEYFRAME_VERSION: "2026-11-19",
        LEGACY_KEYFRAME_VERSION: "2026-09-29",
    }
    assert {entry["id"]: entry["updated_at"] for entry in catalog["standards"]} == {
        DEFAULT_STANDARD_VERSION: "2026-12-25",
        "operation-v1.0": "2026-11-25",
    }
    assert {entry["id"]: entry["name"] for entry in catalog["keyframes"]} == {
        "keyframe-v1.1": "v1.1", "keyframe-v1.0": "v1.0",
    }
    assert {entry["id"]: entry["aliases"] for entry in catalog["keyframes"]} == {
        "keyframe-v1.1": ["hybrid-state-v4.13"], "keyframe-v1.0": ["hybrid-state-v3.2.0"],
    }
    assert catalog["standards"][0]["name"] == "v1.1"
    assert get_keyframe_version(LEGACY_KEYFRAME_VERSION).extract.__module__ == "auto_eval.media"
    assert get_keyframe_version(DEFAULT_KEYFRAME_VERSION).extract.__module__ == "auto_eval.operation_keyframes"
    response = client.get(f"/api/operation/versions/standards/{DEFAULT_STANDARD_VERSION}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["updated_at"] == "2026-12-25"
    assert detail["policy"]["expected_result_rules"]
    assert detail["personalization_labels"] == {"1": "nok", "3": "pok", "5": "ok"}
    dimensions = detail["policy"]["personalization_dimensions"]
    assert set(dimensions) == {"satisfaction", "privacy", "local_source_citation"}
    assert all(set(dim["score_anchors"]) == {"1", "3", "5"} for dim in dimensions.values())
    assert set(detail["policy"]["correctness"]) == {"ok", "nok", "no_support", "others"}
    assert detail["policy"]["issue_types"] and detail["rubrics"] and detail["expert_knowledge"]
    assert detail["policy_hash"] == standard_snapshot(DEFAULT_STANDARD_VERSION)["policy_hash"]


def test_pinned_version_info_overrides_client_and_survives_catalog_change(bundles):
    options = pin_operation_versions({"version_info": {"forged": {}}})
    info = options["version_info"]
    assert set(info) == {DEFAULT_STANDARD_VERSION, DEFAULT_KEYFRAME_VERSION}
    assert info[DEFAULT_STANDARD_VERSION]["policy_hash"] == options["evaluation_snapshot"]["policy_hash"]
    assert info[DEFAULT_KEYFRAME_VERSION]["params_hash"]
    for kind in ("standards", "keyframes"):
        path = operation_versions.BUNDLE_ROOT / kind / "v1.1" / "manifest.yaml"
        data = yaml.safe_load(path.read_text())
        data.update(name="changed", updated_at="2030-01-01")
        path.write_text(yaml.safe_dump(data))
    operation_versions._manifests.cache_clear()
    assert pin_operation_versions({})["version_info"][DEFAULT_STANDARD_VERSION]["updated_at"] == "2030-01-01"
    restored = operation_versions.history_version_info(options, [DEFAULT_KEYFRAME_VERSION], DEFAULT_STANDARD_VERSION)
    for entry in restored.values():
        assert entry["name"] == "v1.1"
        assert entry["updated_at"] != "2030-01-01"
    assert restored == info


def test_defaults_are_persisted_and_dont_change_existing_task_options():
    client = TestClient(server.app)
    first = pin_operation_versions({"execution_mode": "full", "evaluation_snapshot": {"fake": True}})
    payload = {"keyframe_version": LEGACY_KEYFRAME_VERSION, "standard_version": DEFAULT_STANDARD_VERSION}
    response = client.put("/api/operation/versions/defaults", json=payload)
    assert response.status_code == 200
    assert client.get("/api/operation/versions").json()["defaults"] == payload
    assert operation_versions.DEFAULTS_PATH.is_file()
    assert first["keyframe_version"] == DEFAULT_KEYFRAME_VERSION
    assert "fake" not in first["evaluation_snapshot"]
    assert pin_operation_versions({})["keyframe_version"] == LEGACY_KEYFRAME_VERSION
    assert pin_operation_versions({"keyframe_version": DEFAULT_KEYFRAME_VERSION})["keyframe_version"] == DEFAULT_KEYFRAME_VERSION
    assert client.put("/api/operation/versions/defaults", json={**payload, "standard_version": "missing"}).status_code == 422
    assert client.get("/api/operation/versions").json()["defaults"] == payload


@pytest.mark.parametrize("historical,canonical", [
    ("hybrid-state-v3.2.0", "keyframe-v1.0"),
    ("hybrid-state-v4.13", "keyframe-v1.1"),
])
def test_saved_legacy_default_and_legacy_requests_are_normalized(historical, canonical):
    path = operation_versions.DEFAULTS_PATH
    path.parent.mkdir(parents=True)
    payload = {"keyframe_version": historical, "standard_version": DEFAULT_STANDARD_VERSION}
    original = json.dumps(payload)
    path.write_text(original)

    client = TestClient(server.app)
    expected = {**payload, "keyframe_version": canonical}
    assert client.get("/api/operation/versions").json()["defaults"] == expected
    assert path.read_text() == original
    assert pin_operation_versions({})["keyframe_version"] == canonical
    assert pin_operation_versions({"keyframe_version": historical})["keyframe_version"] == canonical
    assert get_keyframe_version(historical) is get_keyframe_version(canonical)

    response = client.put("/api/operation/versions/defaults", json=payload)
    assert response.status_code == 200
    assert response.json()["defaults"] == json.loads(path.read_text()) == expected


def test_stage_modes_pin_only_versions_they_use():
    prepare = pin_operation_versions({"execution_mode": "extract_only", "standard_version": DEFAULT_STANDARD_VERSION})
    assert set(prepare["version_info"]) == {DEFAULT_KEYFRAME_VERSION}
    assert prepare["keyframe_version"] == DEFAULT_KEYFRAME_VERSION
    assert "standard_version" not in prepare and "evaluation_snapshot" not in prepare
    evaluate = pin_operation_versions({"execution_mode": "evaluate_only"})
    assert set(evaluate["version_info"]) == {DEFAULT_STANDARD_VERSION}
    assert "keyframe_version" not in evaluate and evaluate["standard_version"] == DEFAULT_STANDARD_VERSION
    with pytest.raises(ValueError, match="沿用实际归档帧"):
        pin_operation_versions({"execution_mode": "evaluate_only", "keyframe_version": DEFAULT_KEYFRAME_VERSION})
    with pytest.raises(ValueError, match="未知抽帧版本"):
        pin_operation_versions({"keyframe_version": "../arbitrary"})


@pytest.mark.asyncio
async def test_algorithm_versions_use_separate_caches(tmp_path):
    video = tmp_path / "source.mp4"
    video.touch()
    seen = []

    def extract(_video, directory, **kwargs):
        seen.append((directory, kwargs))
        path = directory / "kf_001.jpg"
        path.touch()
        return [path]

    item = {"query": "q", "video_path": str(video), "task_start_time": 0}
    async def prepare(version: str) -> dict:
        return await prepare_cached_operation_item(
            item, base_dir=tmp_path, runs_dir=tmp_path / "runs",
            keyframe_version=version, probe_fn=lambda _: 2, extract_fn=extract,
        )

    legacy = await prepare(LEGACY_KEYFRAME_VERSION)
    current = await prepare(DEFAULT_KEYFRAME_VERSION)
    assert legacy["frames"] == (await prepare(LEGACY_KEYFRAME_VERSION))["frames"]
    assert legacy["frames"] != current["frames"]
    assert len(seen) == 2
    assert frame_algorithm_version(legacy, tmp_path / "runs") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("historical,canonical,config_type", [
    ("hybrid-state-v3.2.0", "keyframe-v1.0", media.KeyframeConfig),
    ("hybrid-state-v4.13", "keyframe-v1.1", operation_keyframes.KeyframeConfig),
])
async def test_preupgrade_cache_is_reused_without_rewriting_artifacts(tmp_path, historical, canonical, config_type):
    video = tmp_path / "source.mp4"
    video.touch()
    runs = tmp_path / "runs"
    config = config_type(task_start_time=0.0, task_end_time=2.0)
    old_key = json.dumps({
        "algorithm_version": historical,
        "task_start_time": config.task_start_time,
        "task_end_time": config.task_end_time,
        "config": asdict(config),
    }, sort_keys=True, separators=(",", ":"))
    stat = video.stat()
    digest = hashlib.sha256(f"{video}:{stat.st_size}:{stat.st_mtime_ns}:{old_key}".encode()).hexdigest()[:20]
    directory = runs / "videos" / "imported" / f"{digest}_frames"
    directory.mkdir(parents=True)
    frame = directory / "kf_001.jpg"
    frame.write_bytes(b"existing frame")
    marker = json.dumps({"cache_key": old_key, "frame_count": 1})
    metadata = json.dumps({"algorithm_version": historical, "selected": [{"index": 1, "time": 1.0}]})
    (directory / ".complete").write_text(marker)
    (directory / "keyframes.json").write_text(metadata)

    def unexpected_extraction(*args, **kwargs):
        pytest.fail("版本改名不应触发重新抽帧")

    prepared = await prepare_cached_operation_item(
        {"query": "q", "video_path": str(video), "task_start_time": 0, "task_end_time": 2},
        base_dir=tmp_path, runs_dir=runs, keyframe_version=canonical,
        probe_fn=lambda _: 3, extract_fn=unexpected_extraction,
    )
    assert prepared["frames"] == [str(frame)]
    assert frame_algorithm_version(prepared, runs) == canonical
    assert (directory / ".complete").read_text() == marker
    assert (directory / "keyframes.json").read_text() == metadata


def test_previous_and_current_cache_encode_actual_default_config():
    current = get_keyframe_version(DEFAULT_KEYFRAME_VERSION)
    legacy = get_keyframe_version(LEGACY_KEYFRAME_VERSION)
    assert current.config().sample_fps == 3 and current.config().max_frames == 15
    assert legacy.config().sample_fps == 1 and legacy.config().max_frames == 20
    assert legacy.config() == media.KeyframeConfig()
    assert current.config() == operation_keyframes.KeyframeConfig()
    assert _operation_timing({}, 20, legacy)[1] != _operation_timing({}, 20, current)[1]


@pytest.mark.parametrize("change,message", [("edit", "参数校验失败"), ("delete", "保存全部")])
def test_released_params_cannot_silently_drift_or_fall_back_to_python_defaults(bundles, change, message):
    path = bundles / "v1.1" / "params.yaml"
    params = yaml.safe_load(path.read_text())
    if change == "edit":
        params["sample_fps"] = 2.0
    else:
        params.pop("sample_fps")
    path.write_text(yaml.safe_dump(params))
    with pytest.raises(ValueError, match=message):
        get_keyframe_version(DEFAULT_KEYFRAME_VERSION)


@pytest.mark.asyncio
async def test_new_params_only_version_reuses_engine_and_drives_cache_and_upload(bundles, tmp_path, monkeypatch):
    version = "tuned-test"
    folder = bundles / version
    folder.mkdir()
    params = yaml.safe_load((bundles / "v1.1" / "params.yaml").read_text())
    params.update(sample_fps=1.5, max_frames=8)
    (folder / "params.yaml").write_text(yaml.safe_dump(params))
    (folder / "manifest.yaml").write_text(yaml.safe_dump({
        "id": version, "name": "Tuned", "engine": operation_keyframes.KEYFRAME_ALGORITHM_VERSION,
        "previous": DEFAULT_KEYFRAME_VERSION, "changes": ["lower sampling"],
        "updated_at": "2026-11-26",
        "params_hash": operation_versions._content_digest(params),
    }))

    observed = []
    def extract(_video, directory, *, config, algorithm_version):
        observed.append((algorithm_version, config))
        directory.mkdir(parents=True, exist_ok=True)
        frame = directory / "kf_001.jpg"
        frame.touch()
        return [frame]

    monkeypatch.setitem(operation_versions.KEYFRAME_ENGINES, operation_keyframes.KEYFRAME_ALGORITHM_VERSION,
                        (extract, operation_keyframes.KeyframeConfig))
    runs = tmp_path / "runs"
    video = tmp_path / "source.mp4"
    video.touch()
    row = await prepare_cached_operation_item(
        {"query": "q", "video_path": str(video), "task_start_time": 0, "task_end_time": 2.0},
        base_dir=tmp_path, runs_dir=runs, keyframe_version=version, probe_fn=lambda _: 5,
    )
    assert observed[0][0] == version
    effective = observed[0][1]
    assert (effective.sample_fps, effective.max_frames, effective.task_start_time, effective.task_end_time) == (1.5, 8, 0, 2)
    marker = Path(row["frames"][0]).parent / ".complete"
    cache = json.loads(json.loads(marker.read_text())["cache_key"])
    assert cache["config"] == json.loads(json.dumps(asdict(effective)))

    monkeypatch.setattr(server, "RUNS_DIR", runs)
    monkeypatch.setattr(server, "probe_duration", lambda _: 10)
    response = TestClient(server.app).post(
        "/api/upload/video", params={"mode": "operation", "keyframe_version": version},
        files={"file": ("video.mp4", b"mock video", "video/mp4")},
    )
    assert response.status_code == 200
    assert observed[1] == (version, get_keyframe_version(version).config())
