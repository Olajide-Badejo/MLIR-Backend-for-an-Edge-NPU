# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""`models/suite.json`, the suite cache, and the canonical form of an export.

The manifest pins every member (ADR 0030): a trained model's weights by URL
and sha256, every exported or generated ONNX file by the sha256 of its
canonical form. Nothing in the cache is used unless its hash matches.

**The canonical form** is the export with every `doc_string` and every
`metadata_props` entry cleared. The dynamo exporter writes, per node, the
Python stack trace of the module code it traced, with absolute paths into
the exporting machine's site-packages: a hash of the raw file would pin the
path of the virtual environment, and the raw file would carry a user's
profile path into any artefact made from it. Neither field changes what the
graph computes.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import onnx
from onnx import ModelProto

REPO: Final[Path] = Path(__file__).resolve().parents[2]
MANIFEST_PATH: Final[Path] = REPO / "models" / "suite.json"
SCHEMA: Final[str] = "npu-suite-manifest/1"

#: The member groups of the manifest, in report order.
GROUPS: Final[tuple[str, ...]] = ("trained", "synthetic", "microbenchmarks")


@dataclass(frozen=True)
class Member:
    name: str
    group: str
    entry: dict[str, Any]

    @property
    def export_sha256(self) -> str | None:
        value = self.entry.get("export_sha256")
        return value if isinstance(value, str) else None

    def onnx_path(self, cache: Path) -> Path:
        return cache / "onnx" / self.group / f"{self.name}.onnx"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} manifest")
    return dict(data)


def members(manifest: dict[str, Any]) -> Iterator[Member]:
    for group in GROUPS:
        for name, entry in manifest[group].items():
            yield Member(name, group, entry)


def cache_root() -> Path:
    """`NPU_SUITE_CACHE`, or `.suite-cache` in the repository (gitignored)."""
    override = os.environ.get("NPU_SUITE_CACHE")
    return Path(override) if override else REPO / ".suite-cache"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonicalize(model: ModelProto) -> ModelProto:
    """`model` with every doc_string and metadata_props entry cleared, in place."""
    model.doc_string = ""
    del model.metadata_props[:]
    graph = model.graph
    graph.doc_string = ""
    del graph.metadata_props[:]
    for node in graph.node:
        node.doc_string = ""
        del node.metadata_props[:]
    for collection in (graph.input, graph.output, graph.value_info):
        for info in collection:
            info.doc_string = ""
            del info.metadata_props[:]
    for initializer in graph.initializer:
        initializer.doc_string = ""
        del initializer.metadata_props[:]
    if len(model.functions):
        raise ValueError(
            "a suite member has local functions; the importer refuses them"
        )
    return model


def save_canonical(model: ModelProto, path: Path) -> str:
    """Write the canonical form of `model` to `path` as one file; its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonicalize(model).SerializeToString()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_verified(member: Member, cache: Path) -> ModelProto:
    """The member's cached ONNX file, after its hash is checked.

    Raises `FileNotFoundError` when it has not been fetched and `ValueError`
    when its hash is not the manifest's.
    """
    path = member.onnx_path(cache)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; run scripts/fetch_suite.py to fetch and "
            "export the suite"
        )
    actual = sha256_file(path)
    if actual != member.export_sha256:
        raise ValueError(
            f"{path} has sha256 {actual} and the manifest pins "
            f"{member.export_sha256}; re-run scripts/fetch_suite.py"
        )
    return onnx.load(str(path), load_external_data=False)
