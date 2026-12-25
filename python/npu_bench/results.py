# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The result schema, the manifest and the content hash (spec Section 15).

Ported in shape from v2's ``python/npu_frontend/results.py`` at e1a94d3
(ADR 0039): one JSON file per cell, written atomically through a ``.tmp``
rename, a schema version that a reader refuses to guess past, explicit
nulls with a reason beside them instead of absent keys, a content hash for
staleness, and readers that refuse to turn a null into a zero. The fields
are this project's, for a real NPU: nothing of v2's simulator is here.

## Kinds

``kind`` says what a file measured, and decides the keys of ``metrics``:

- ``latency``: one npu-run process per cell, warmup then N back to back
  runs: device time from the global timestamps, host latency, host
  overhead, every sample, and the per layer profile of a second, profiled
  npu-run process.
- ``throughput``: K requests in flight through OpenVINO's asynchronous
  API (ADR 0040), completions counted over fixed windows.
- ``compile``: the pinned compile's time, cold (the first compile in a fresh
  process) and warm, with the cache state.
- ``variance``: the variance study of one member: every session's samples,
  within session and session to session spread (ADR 0041).

## Explicit nulls, never absent keys

Every key of a kind is present in every file. A field that could not be
measured is ``null`` with a sibling ``<field>_null_reason``; a missing key,
a null without a reason, and a value with a reason are all refused.

## The manifest (spec Section 15, law 3)

The git sha and dirty state, the content hash, the NPU driver version, the
NPU compiler version and type, the OpenVINO version, the device
architecture, the power source (AC is required for every performance cell),
the Windows power scheme and power mode, the vendor's performance profile,
the background CPU load at the start, and a thermal reading.

## The content hash

A sha256 over the inputs to a number: this project's C++ and Python
sources, the suite manifest and the lock file. Not the git sha: a result is
committed after the code it measures, so a staleness rule keyed on the sha
would fire on every result. ``git_sha`` stays as provenance.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final

from . import environment, stats

REPO: Final[Path] = Path(__file__).resolve().parents[2]
RESULTS_DIR: Final[Path] = REPO / "experiments" / "results"

SCHEMA: Final[str] = "npu-result"

#: Bumped whenever the recorded shape changes; a reader refuses any other.
#: 1 at P5, the first.
SCHEMA_VERSION: Final[int] = 1

KINDS: Final[tuple[str, ...]] = ("latency", "throughput", "compile", "variance")

#: What the content hash reads: the sources of every number, and the pins.
CONTENT_HASH_SOURCES: Final[tuple[str, ...]] = (
    "include",
    "lib",
    "tools",
    "python/npu_frontend",
    "python/npu_compile",
    "python/npu_bench",
    "python/npu_suite",
)
CONTENT_HASH_FILES: Final[tuple[str, ...]] = (
    "models/suite.json",
    "requirements-lock.txt",
    "scripts/run_benchmarks.py",
)
CONTENT_HASH_SUFFIXES: Final[tuple[str, ...]] = (
    ".cpp",
    ".h",
    ".td",
    ".py",
    ".inc",
    ".txt",
)

TOP_LEVEL_KEYS: Final[tuple[str, ...]] = (
    "schema",
    "schema_version",
    "kind",
    "cell",
    "content_hash",
    "manifest",
    "metrics",
    "energy",
    "prediction_id",
    "prediction_sha",
)

CELL_KEYS: Final[tuple[str, ...]] = (
    "member",
    "group",
    "opt_level",
    "precision",
    "mode",
    "name",
)

MANIFEST_KEYS: Final[tuple[str, ...]] = (
    "git_sha",
    "git_dirty",
    "timestamp_utc",
    "driver_version",
    "compiler_type",
    "compiler_version",
    "openvino_version",
    "device_architecture",
    "device_name",
    "power_source",
    "power_mode",
    "vendor_profile",
    "cpu_load_at_start",
    "thermal_at_start",
    "os",
    "python",
    "cpu_model",
    "tools",
    "blob",
    "pins",
    "session",
    "run_order_position",
    "cooldown_s",
)

#: The conditions a session can be measured under (ADR 0041): ``cold``,
#: after at least 30 minutes with no NPU work and no heavy CPU work from
#: this project's processes; ``warm``, directly after at least 10 minutes
#: of sustained CPU load. A manifest names one in its optional
#: ``condition`` field, with what made it; results from before the field
#: existed have none.
CONDITIONS: Final[tuple[str, ...]] = ("cold", "warm")

#: The optional ``sweep_model`` field of a manifest: the cost model's
#: generated single op model a cell measured (``npu_cost.sweep``, ADR 0045),
#: named by its parameters and identified by its bytes' sha256, which must
#: be the model hash the blob record names. Suite cells have none.
SWEEP_MODEL_KEYS: Final[tuple[str, ...]] = (
    "generator",
    "generator_version",
    "name",
    "op",
    "precision",
    "params",
    "model_sha256",
)

ENERGY_KEYS: Final[tuple[str, ...]] = (
    "npu_energy_mj_per_inference",
    "package_energy_mj_per_inference",
)

METRIC_KEYS: Final[dict[str, tuple[str, ...]]] = {
    "latency": (
        "warmup",
        "warmup_ms",
        "warmup_done",
        "runs",
        "device_us",
        "host_us",
        "host_overhead_us",
        "samples_device_ns",
        "samples_host_ns",
        "device_time_source",
        "host_latency_what",
        "output_sha256",
        "profile",
    ),
    "throughput": (
        "route",
        "in_flight",
        "window_s",
        "windows",
        "inferences_per_s",
        "optimal_number_of_infer_requests",
    ),
    "compile": (
        "processes",
        "warm_per_process",
        "cold_ms",
        "warm_ms",
        "samples_cold_ms",
        "samples_warm_ms",
        "cache_state",
        "blob_equals_pinned",
    ),
    "variance": (
        "sessions",
        "within_session",
        "across_sessions",
        "bimodality",
        "runs_per_cell",
    ),
}

#: Summaries that must be present (or null with a reason) per kind.
SUMMARY_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    "latency": ("device_us", "host_us", "host_overhead_us"),
    "compile": ("cold_ms", "warm_ms"),
}

#: Fields whose null is the answer and needs no reason: a cell that no
#: prediction covers, a field of a kind where it does not apply.
NULL_WITHOUT_REASON: Final[frozenset[str]] = frozenset(
    {"prediction_id", "prediction_sha", "run_order_position", "session"}
)

#: The reasons a field is null, written once so two cells never explain the
#: same null two ways.
NULL_REASONS: Final[dict[str, str]] = {
    "npu_energy_mj_per_inference": (
        "no NPU power or energy source is exposed on Windows 11 Home without "
        "an install; the package's RAPL counters include the CPU cores, the "
        "graphics and the uncore, so an NPU share would be an estimate, and "
        "this project never estimates (ADR 0042, "
        "experiments/p5/energy_sources.json)"
    ),
    "package_energy_mj_per_inference": (
        "the package RAPL energy counter (Energy Meter, RAPL_Package0_PKG) "
        "is readable, but a per inference figure needs the idle package draw "
        "subtracted, and that draw moves by more than an inference's share "
        "on this machine (ADR 0042, experiments/p5/energy_sources.json); "
        "recorded as not trustworthy rather than estimated"
    ),
    "device_us": (
        "npu-run reported no device time: the device's global timestamps "
        "were not usable (its device_time_note says why)"
    ),
    "host_overhead_us": "follows device_us",
    "profile": (
        "the profiled npu-run process did not run for this cell (--no-profile)"
    ),
    "optimal_number_of_infer_requests": (
        "the compiled model did not report OPTIMAL_NUMBER_OF_INFER_REQUESTS"
    ),
}


class ResultSchemaError(Exception):
    """A result file is not one this project can read."""


def null(field: str, reason: str | None = None) -> dict[str, Any]:
    """``{field: None, field_null_reason: reason}``, the reason from
    `NULL_REASONS` unless given."""
    text = reason if reason is not None else NULL_REASONS.get(field)
    if not text:
        raise ResultSchemaError(
            f"{field!r} has no recorded reason for being null; add one to "
            "NULL_REASONS or pass it"
        )
    return {field: None, f"{field}_null_reason": text}


def energy_block() -> dict[str, Any]:
    block: dict[str, Any] = {}
    for field in ENERGY_KEYS:
        block.update(null(field))
    return block


# =============================================================================
# The content hash and the git state.
# =============================================================================


def content_hash(root: Path = REPO) -> str:
    """sha256 over every source file of `CONTENT_HASH_SOURCES` (by suffix)
    and `CONTENT_HASH_FILES`, each contributing its relative path and bytes,
    in sorted order. Line endings are normalised to LF, so a checkout with
    CRLF hashes the same."""
    digest = hashlib.sha256()
    paths: list[Path] = []
    for relative in CONTENT_HASH_SOURCES:
        base = root / relative
        if base.is_dir():
            paths += [
                p
                for p in base.rglob("*")
                if p.is_file()
                and p.suffix in CONTENT_HASH_SUFFIXES
                and "__pycache__" not in p.parts
            ]
    paths += [root / f for f in CONTENT_HASH_FILES if (root / f).is_file()]
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _git(*args: str, root: Path = REPO) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def git_state(root: Path = REPO) -> tuple[str | None, bool | None]:
    """HEAD and whether tracked files outside ``experiments/`` differ from
    it. A run's own outputs are under ``experiments/`` and do not make the
    tree that produced them dirty (the rule of scripts/npu_agreement.py)."""
    sha = _git("rev-parse", "HEAD", root=root)
    status = _git(
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--",
        ".",
        ":!experiments",
        root=root,
    )
    return sha, None if status is None else bool(status)


# =============================================================================
# The manifest.
# =============================================================================


def npu_environment(core: Any) -> dict[str, Any]:
    """The versions of spec Section 15 from OpenVINO, each value or the
    reason it could not be read (npu_compile.pipeline.environment)."""
    from npu_compile import pins
    from npu_compile.pipeline import environment as compile_environment

    return dict(compile_environment(core, pins.COMPILER_TYPE))


def manifest(
    *,
    npu: dict[str, Any],
    state: dict[str, Any],
    tools: dict[str, Any],
    blob: dict[str, Any] | None,
    pins: dict[str, Any],
    session: str | None = None,
    run_order_position: int | None = None,
    cooldown_s: float | None = None,
    condition: dict[str, str] | None = None,
    optimization: dict[str, Any] | None = None,
    root: Path = REPO,
) -> dict[str, Any]:
    """A manifest from the OpenVINO environment ``npu`` (`npu_environment`),
    the machine state ``state`` (`environment.snapshot`), the tools and the
    blob."""
    sha, dirty = git_state(root)
    record: dict[str, Any] = {
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_model": environment.cpu_model(),
        "tools": tools,
        "pins": pins,
        "session": session,
        "run_order_position": run_order_position,
    }
    for key, source in (
        ("driver_version", "driver_version"),
        ("compiler_type", "compiler_type"),
        ("compiler_version", "compiler_version"),
        ("openvino_version", "openvino_version"),
        ("device_architecture", "device_architecture"),
        ("device_name", "full_device_name"),
    ):
        value = npu.get(source)
        if isinstance(value, dict) and "unavailable" in value:
            record.update(null(key, f"OpenVINO: {value['unavailable']}"))
        elif value is None:
            record.update(null(key, "OpenVINO reported nothing"))
        else:
            record[key] = value
    for key, source in (
        ("power_source", "power_source"),
        ("power_mode", "power_mode"),
        ("vendor_profile", "vendor_profile"),
        ("cpu_load_at_start", "cpu_load"),
        ("thermal_at_start", "thermal"),
    ):
        value = state.get(source)
        if value is None:
            record.update(null(key, state.get(f"{source}_null_reason") or "not read"))
        else:
            record[key] = value
    if blob is None:
        record.update(null("blob", "this cell ran no blob"))
    else:
        record["blob"] = blob
    if cooldown_s is None:
        record.update(null("cooldown_s", "no cooldown before this cell"))
    else:
        record["cooldown_s"] = cooldown_s
    if condition is not None:
        record["condition"] = condition
    if optimization is not None:
        record["optimization"] = optimization
    return record


# =============================================================================
# Validation, writing and reading.
# =============================================================================


def _check_nulls(block: dict[str, Any], where: str) -> None:
    for key, value in block.items():
        if key.endswith("_null_reason"):
            if key[: -len("_null_reason")] not in block:
                raise ResultSchemaError(
                    f"{where}: {key!r} explains a field that is absent"
                )
            continue
        reason = f"{key}_null_reason"
        if value is None and key not in NULL_WITHOUT_REASON:
            if not block.get(reason):
                raise ResultSchemaError(
                    f"{where}: {key!r} is null and carries no {reason}; a null "
                    "with no reason cannot be told apart from a forgotten field"
                )
        if value is not None and reason in block:
            raise ResultSchemaError(
                f"{where}: {key!r} has a value and a {reason}: the file says the "
                "number is both present and absent"
            )


def _check_condition(manifest: dict[str, Any]) -> None:
    """The optional ``condition`` field: a known label and what made it."""
    if "condition" not in manifest:
        return
    condition = manifest["condition"]
    if (
        not isinstance(condition, dict)
        or condition.get("label") not in CONDITIONS
        or not isinstance(condition.get("detail"), str)
    ):
        raise ResultSchemaError(
            f"manifest.condition {condition!r} is not a label of {CONDITIONS} "
            "with a detail"
        )


def _check_optimization(result: dict[str, Any]) -> None:
    """The cell's level, and the optional ``optimization`` field (P8): the
    variant that built the blob, whose level is the cell's."""
    level = result["cell"]["opt_level"]
    if level not in OPT_LEVELS:
        raise ResultSchemaError(f"cell.opt_level {level!r} is not one of {OPT_LEVELS}")
    record = result["manifest"].get("optimization")
    if record is None:
        if level != "O0":
            raise ResultSchemaError(
                f"a cell at {level} has no manifest.optimization naming its variant"
            )
        return
    _require(record, ("variant", "level"), "manifest.optimization")
    if record["level"] != level or not str(record["variant"]).startswith(level):
        raise ResultSchemaError(
            f"manifest.optimization {record['variant']!r} is not a variant of "
            f"the cell's level {level}"
        )


def _check_sweep_model(result: dict[str, Any]) -> None:
    """The optional ``sweep_model`` field: every key, parameters as a mapping
    of names to integers, and the hash of the model the blob came from."""
    manifest = result["manifest"]
    if "sweep_model" not in manifest:
        return
    record = manifest["sweep_model"]
    _require(record, SWEEP_MODEL_KEYS, "manifest.sweep_model")
    params = record["params"]
    if not isinstance(params, dict) or not all(
        isinstance(k, str) and isinstance(v, int) for k, v in params.items()
    ):
        raise ResultSchemaError("manifest.sweep_model.params is not names to integers")
    blob = manifest.get("blob")
    if not isinstance(blob, dict) or blob.get("model_sha256") != record["model_sha256"]:
        raise ResultSchemaError(
            "manifest.sweep_model.model_sha256 is not the model the blob was "
            "compiled from (manifest.blob.model_sha256)"
        )
    if result["cell"]["member"] != record["name"]:
        raise ResultSchemaError("manifest.sweep_model.name differs from cell.member")


def _require(block: Any, keys: Iterable[str], where: str) -> None:
    if not isinstance(block, dict):
        raise ResultSchemaError(f"{where} is not an object")
    absent = [k for k in keys if k not in block]
    if absent:
        raise ResultSchemaError(f"{where} is missing {absent}")


def _check_summary(value: Any, where: str) -> None:
    if not stats.is_summary(value):
        raise ResultSchemaError(f"{where} is not a summary with {stats.SUMMARY_KEYS}")
    if (
        not value["min"]
        <= value["p25"]
        <= value["median"]
        <= value["p75"]
        <= value["max"]
    ):
        raise ResultSchemaError(f"{where}: its order statistics are out of order")
    if not value["ci95_low"] <= value["median"] <= value["ci95_high"]:
        raise ResultSchemaError(f"{where}: the median is outside its interval")
    if value["n"] < 1:
        raise ResultSchemaError(f"{where}: no samples")


def validate_result(result: dict[str, Any]) -> None:
    """Every rule of the schema; raises `ResultSchemaError` naming the first
    one broken."""
    if result.get("schema") != SCHEMA:
        raise ResultSchemaError(f"schema is {result.get('schema')!r}, not {SCHEMA!r}")
    if result.get("schema_version") != SCHEMA_VERSION:
        raise ResultSchemaError(
            f"schema_version is {result.get('schema_version')!r}; this reader "
            f"reads {SCHEMA_VERSION} and refuses to guess at another"
        )
    _require(result, TOP_LEVEL_KEYS, "the top level")
    kind = result["kind"]
    if kind not in KINDS:
        raise ResultSchemaError(f"kind {kind!r} is not one of {KINDS}")
    _check_nulls(result, "the top level")
    _require(result["cell"], CELL_KEYS, "cell")
    if result["cell"]["mode"] != kind:
        raise ResultSchemaError("cell.mode differs from kind")
    _require(result["manifest"], MANIFEST_KEYS, "manifest")
    _check_nulls(result["manifest"], "manifest")
    _check_condition(result["manifest"])
    _check_optimization(result)
    _check_sweep_model(result)
    _require(result["energy"], ENERGY_KEYS, "energy")
    _check_nulls(result["energy"], "energy")
    metrics = result["metrics"]
    _require(metrics, METRIC_KEYS[kind], "metrics")
    _check_nulls(metrics, "metrics")
    for field in SUMMARY_FIELDS.get(kind, ()):
        if metrics[field] is not None:
            _check_summary(metrics[field], f"metrics.{field}")
    if kind == "latency":
        for key in ("samples_device_ns", "samples_host_ns"):
            if not isinstance(metrics[key], list):
                raise ResultSchemaError(f"metrics.{key} is not a list")
        if metrics["host_us"]["n"] != len(metrics["samples_host_ns"]):
            raise ResultSchemaError("metrics.host_us.n differs from its samples")
        if metrics["runs"] != len(metrics["samples_host_ns"]):
            raise ResultSchemaError("metrics.runs differs from the samples")
    if kind == "throughput":
        for entry in metrics["inferences_per_s"]:
            _require(entry, ("in_flight", "rate"), "metrics.inferences_per_s[]")
            _check_summary(entry["rate"], "metrics.inferences_per_s[].rate")
    if kind == "variance":
        for session in metrics["sessions"]:
            _require(
                session, ("label", "manifest", "device_us", "host_us"), "a session"
            )
            _check_summary(session["host_us"], "a session's host_us")
            _check_nulls(session["manifest"], "a session's manifest")
    if (result["prediction_id"] is None) != (result["prediction_sha"] is None):
        raise ResultSchemaError("prediction_id and prediction_sha are set together")
    performance = kind in ("latency", "throughput", "variance")
    if performance:
        manifests = (
            [s["manifest"] for s in metrics["sessions"]]
            if kind == "variance"
            else [result["manifest"]]
        )
        for m in manifests:
            source = m.get("power_source")
            if not (isinstance(source, dict) and source.get("source") == "ac"):
                raise ResultSchemaError(
                    "a performance cell measured off AC power: spec Section 15 "
                    "requires AC"
                )


def write_result(result: dict[str, Any], directory: Path | None = None) -> Path:
    """Validates, then writes ``<cell name>.json`` through a ``.tmp`` rename."""
    validate_result(result)
    root = directory if directory is not None else RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{result['cell']['name']}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(dumps(result) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return target


def dumps(value: Any, indent: int = 0) -> str:
    """JSON with sorted keys, one key per line, and every list of numbers
    or strings on one line, so a file of samples stays readable."""
    pad = " " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [
            f"{pad}{json.dumps(str(k))}: {dumps(v, indent + 1)}"
            for k, v in sorted(value.items())
        ]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(value, list):
        if all(not isinstance(v, dict | list) for v in value):
            return "[" + ", ".join(json.dumps(v) for v in value) + "]"
        items = [f"{pad}{dumps(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
    return json.dumps(value)


def load_result(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate_result(document)
    except ResultSchemaError as failure:
        raise ResultSchemaError(f"{path.name}: {failure}") from failure
    return document


def is_result(path: Path) -> bool:
    """Whether a JSON file claims this schema (then it must validate)."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and document.get("schema") == SCHEMA


def committed_results(root: Path = REPO) -> list[Path]:
    """Every result file under ``experiments/``."""
    return sorted(p for p in (root / "experiments").rglob("*.json") if is_result(p))


def cell_name(member: str, opt_level: str, precision: str, mode: str) -> str:
    return f"{member}-{opt_level}-{precision}-{mode}"


#: The optimization levels of spec Section 13; ``O0`` was the only one
#: before P8.
OPT_LEVELS: Final[tuple[str, ...]] = ("O0", "O1", "O2")


def cell(
    member: str, group: str, precision: str, mode: str, opt_level: str = "O0"
) -> dict[str, Any]:
    if opt_level not in OPT_LEVELS:
        raise ResultSchemaError(f"opt_level {opt_level!r} is not one of {OPT_LEVELS}")
    return {
        "member": member,
        "group": group,
        "opt_level": opt_level,
        "precision": precision,
        "mode": mode,
        "name": cell_name(member, opt_level, precision, mode),
    }


def field_at(result: dict[str, Any], path: str) -> Any:
    """One field by dotted path; a path not in the file raises, so a typo
    never reads as a null."""
    block: Any = result
    for part in path.split("."):
        if not isinstance(block, dict) or part not in block:
            raise ResultSchemaError(f"{path!r} is not a field of this result")
        block = block[part]
    return block


def values_of(results: list[dict[str, Any]], path: str) -> list[float]:
    """One field across results, refusing a null (the field's or a parent's)
    instead of reading it as 0."""
    values = []
    for result in results:
        block: Any = result
        parts = path.split(".")
        for index, part in enumerate(parts):
            if not isinstance(block, dict) or part not in block:
                raise ResultSchemaError(f"{path!r} is not a field of this result")
            if block[part] is None:
                reason = block.get(f"{part}_null_reason", "no reason recorded")
                where = ".".join(parts[: index + 1])
                raise ResultSchemaError(
                    f"{result['cell']['name']} records {where} as null ({reason}); "
                    "a null cannot go into an aggregate"
                )
            block = block[part]
        values.append(float(block))
    return values
