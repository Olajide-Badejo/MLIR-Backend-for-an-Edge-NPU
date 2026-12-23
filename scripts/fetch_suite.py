#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""Fetch, export and verify every member of the model suite (ADR 0030).

For each member of `models/suite.json`:

- a trained model's weights are downloaded into their own directory of the
  cache, `downloads/<member>/`, and their sha256 is checked against the
  manifest **before anything reads them**; a mismatch renames the file to
  `*.rejected` and fails;
- the model is built from the pinned library, the verified weights are
  loaded strictly, and it is exported (`npu_suite.trained`);
- a synthetic model or a microbenchmark is generated from its seed;
- the canonical form of the result is written to `onnx/<group>/<member>.onnx`
  and its sha256 must equal the manifest's `export_sha256`.

Any mismatch fails the run with every mismatch listed; nothing is
overwritten in the manifest unless `--record` is given, which is how a
deliberate change of a pin (a new toolchain, a new generator version) writes
the new export hashes. Weight hashes are never recorded by this script: they
are pinned by hand from two independent sources (see the manifest).

Run it isolated, because it reads untrusted downloads:

    python -I scripts/fetch_suite.py                 everything
    python -I scripts/fetch_suite.py --group microbenchmarks
    python -I scripts/fetch_suite.py --record        re-pin the export hashes

The cache is `NPU_SUITE_CACHE`, or `.suite-cache/` in the repository, which
is gitignored: weights, exports and images are never committed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
# -I drops the script's directory and PYTHONPATH from sys.path; the two
# packages this script uses are added explicitly, and nothing else is.
sys.path.insert(0, str(REPO / "python"))

import onnx  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

USER_AGENT = "npu-mlir-fetch-suite"


def _sha256(path: Path) -> str:
    return suite.sha256_file(path)


def download(member: suite.Member, cache: Path) -> Path:
    """The member's verified weight file, downloaded if it is not cached."""
    weights: dict[str, Any] = member.entry["weights"]
    url: str = weights["url"]
    directory = cache / "downloads" / member.name
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit("/", 1)[-1]
    if not target.is_file():
        partial = target.with_name(target.name + ".part")
        print(f"  downloading {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            with partial.open("wb") as stream:
                while block := response.read(1 << 20):
                    stream.write(block)
        partial.replace(target)
    actual = _sha256(target)
    if actual != weights["sha256"]:
        rejected = target.with_name(target.name + ".rejected")
        target.replace(rejected)
        raise SystemExit(
            f"error: {member.name}: {url} has sha256 {actual}, the manifest pins "
            f"{weights['sha256']}. The file was moved to {rejected} and not read."
        )
    return target


def produce(member: suite.Member, cache: Path, opset: int) -> onnx.ModelProto:
    """The member's ONNX model, before canonicalization."""
    if member.group == "microbenchmarks":
        from npu_suite.microbenchmarks import MICROBENCHMARKS

        return MICROBENCHMARKS[member.name].build()
    if member.group == "synthetic":
        from npu_suite import synthetic

        with tempfile.TemporaryDirectory() as scratch:
            path = synthetic.generate_model(member.name, scratch)
            return onnx.load(str(path))
    from npu_suite import trained

    weights = download(member, cache)
    module = trained.build(member.entry, weights)
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / f"{member.name}.onnx"
        trained.export(module, member.entry["input_shape"], path, opset)
        return onnx.load(str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, help="the cache directory")
    parser.add_argument(
        "--group", action="append", choices=suite.GROUPS, help="only these groups"
    )
    parser.add_argument("--only", action="append", help="only these members")
    parser.add_argument(
        "--record",
        action="store_true",
        help="write the export hashes into the manifest instead of checking them",
    )
    args = parser.parse_args(argv)

    cache = args.cache or suite.cache_root()
    data = suite.load_manifest()
    opset = int(data["opset"])
    selected = [
        member
        for member in suite.members(data)
        if (not args.group or member.group in args.group)
        and (not args.only or member.name in args.only)
    ]
    if not selected:
        print("error: no member selected", file=sys.stderr)
        return 2

    mismatches: list[str] = []
    started = time.perf_counter()
    for member in selected:
        print(f"{member.group}/{member.name}", flush=True)
        model = produce(member, cache, opset)
        digest = suite.save_canonical(model, member.onnx_path(cache))
        expected = member.export_sha256
        if args.record:
            data[member.group][member.name]["export_sha256"] = digest
            print(f"  recorded {digest}")
        elif digest != expected:
            mismatches.append(
                f"{member.group}/{member.name}: export sha256 {digest}, the manifest "
                f"pins {expected}"
            )
            print(f"  MISMATCH {digest}")
        else:
            print(f"  ok {digest}")
    elapsed = time.perf_counter() - started

    if args.record:
        text = json.dumps(data, indent=2) + "\n"
        suite.MANIFEST_PATH.write_text(text, encoding="utf-8", newline="\n")
        print(f"recorded {len(selected)} export hashes in {suite.MANIFEST_PATH}")
    print(f"{len(selected)} members in {elapsed:.1f} s; cache {cache}")
    if mismatches:
        print("error: the suite does not match its manifest:", file=sys.stderr)
        for line in mismatches:
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
