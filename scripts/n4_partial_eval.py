# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""N4-C, offline: the completed calls of the attended run that lost the device, evaluated from their run directories.

The attended run of N4 (``scripts/n4_device_run.py``) stopped at call 13
of 24: the program writer's ``mb_conv`` on three tiles lost the device
(``ZE_RESULT_ERROR_DEVICE_LOST``) and the script wrote its partial record,
``experiments/n4/device-run.json`` (sha256 ``PARTIAL_SHA256``), with no
per-seed checks, because those run only when every call has run. This
script evaluates the twelve calls that completed, offline. It runs nothing
on the NPU, never re-runs a call, and never writes in the run's work
directory or in the partial record.

It reads:

- the partial record, and refuses one whose sha256 is not
  ``PARTIAL_SHA256`` (the record is never edited);
- each completed call's outputs and npu-run report from its run directory
  (``--work``/runs/<label>_<seed>), and refuses an output whose sha256 is
  not the one the partial record holds for it;
- the inputs the run fed (``--work``/<member>/inputs/<seed>).

It prepares the seeded inputs and the reference interpreter's bounds again
(``n0_device_run.prepare``, the same function the run used) in
``--eval-work``, a new directory, and refuses unless the inputs it makes
are byte for byte the inputs the run fed. Then, as
``n4_device_run.evaluate`` would have for these calls:

- every completed call's outputs against the reference interpreter, within
  the derived FP16 tolerance;
- per seed, Intel's one-tile reference against the installed blob, and the
  writer's one-tile blob against Intel's one-tile reference and against
  the installed blob, bit for bit, by the largest difference, and the
  prediction's tolerance rule for the one-tile blobs;
- every call's two timed runs equal (from npu-run's output hashes);
- the device time per label and the one ratio the completed calls can
  give, on the installed blob's runs before the others only (the runs
  after never happened).

It says which items of the prediction (``experiments/predictions/
n4-multi-tile-network.md``) are answered, by which calls; which the device
failure falsifies; and which no call answered.

The record is ``experiments/n4/device-run-partial-eval.json``.

Usage (from the repository root, with the project venv)::

    python scripts/n4_partial_eval.py --work C:/dev/n0/work/n4/device-run \\
        --eval-work C:/dev/n0/work/n4/partial-eval

Exit status: 0 the record was written; 2 refused (the partial record's
sha256, an output's sha256, the inputs, a missing run directory).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import n0_device_run  # noqa: E402
import n4_device_run  # noqa: E402

SCHEMA = "n4-device-run-partial-eval/1"
PARTIAL = REPO / "experiments" / "n4" / "device-run.json"
#: The partial record as the run wrote it (committed unedited, 25516b1).
PARTIAL_SHA256 = "f392fa3b497002176e22383973ed337595d15162d29d0c6faf48bfbf2310ccf2"
OUT = REPO / "experiments" / "n4" / "device-run-partial-eval.json"
EXIT_OK, EXIT_REFUSED = 0, 2

#: (name, first label, second label): the comparisons the completed calls
#: can give, per seed. The first is the prediction's, the other two are
#: recorded by the run (n4_device_run.OBSERVED) and one more.
PAIRS = (
    ("resnet_native_t1_vs_one_tile", "resnet_native_t1", "resnet_one_tile"),
    ("resnet_one_tile_vs_installed", "resnet_one_tile", "resnet_installed_before"),
    (
        "resnet_native_t1_vs_installed",
        "resnet_native_t1",
        "resnet_installed_before",
    ),
)


class Refused(Exception):
    """The evaluation cannot stand on what it was given."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_partial(path: Path) -> dict[str, Any]:
    """The partial record, refused unless it is the one the run wrote."""
    data = path.read_bytes()
    sha = sha256_bytes(data)
    if sha != PARTIAL_SHA256:
        raise Refused(
            f"{path.name} has sha256 {sha}, not the partial record's "
            f"{PARTIAL_SHA256}: it was edited or it is another run's"
        )
    document: dict[str, Any] = json.loads(data.decode("utf-8"))
    return document


def load_call(run: dict[str, Any], work: Path) -> dict[str, Any]:
    """A completed call's outputs and npu-run report, checked against the
    partial record."""
    directory = work / "runs" / f"{run['label']}_{run['seed']}"
    if not directory.is_dir():
        raise Refused(f"{directory} does not exist")
    paths = sorted(directory.glob("output*_*.npy"))
    outputs = [np.load(p) for p in paths]
    expected = [o["sha256"] for o in run["outputs"]]
    found = [sha256_bytes(o.tobytes()) for o in outputs]
    if found != expected:
        raise Refused(
            f"{directory.name}: the outputs' sha256 {found} are not the partial "
            f"record's {expected}"
        )
    report = json.loads((directory / "npu_run.json").read_text(encoding="utf-8"))
    return {"outputs": outputs, "report": report}


def check_inputs(work: Path, eval_work: Path, members: list[str]) -> dict[str, Any]:
    """The inputs prepared again against the inputs the run fed."""
    found: dict[str, Any] = {}
    for member in members:
        for seed in n4_device_run.SEEDS:
            ran = sorted((work / member / "inputs" / str(seed)).glob("input_*.npy"))
            made = sorted(
                (eval_work / member / "inputs" / str(seed)).glob("input_*.npy")
            )
            if not ran or [p.name for p in ran] != [p.name for p in made]:
                raise Refused(
                    f"{member} seed {seed}: the run fed {[p.name for p in ran]}, "
                    f"prepared again {[p.name for p in made]}"
                )
            for a, b in zip(ran, made, strict=True):
                sha_ran = sha256_bytes(a.read_bytes())
                if sha_ran != sha256_bytes(b.read_bytes()):
                    raise Refused(
                        f"{member} seed {seed}: {a.name} prepared again is not "
                        "byte for byte the input the run fed"
                    )
                found[f"{member}/{seed}/{a.name}"] = sha_ran
    return found


def against_reference(
    outputs: list[np.ndarray], prepared: n0_device_run.Prepared, seed: int
) -> list[dict[str, Any]]:
    from npu_agreement import agreement

    return [
        {"name": name, **agreement(o.astype(np.float64), b.value, b.error, b.discrete)}
        for name, o, b in zip(
            prepared.result_names, outputs, prepared.bounds[seed], strict=True
        )
    ]


def evaluate(
    partial: dict[str, Any],
    calls: dict[tuple[str, int], dict[str, Any]],
    prepared: dict[str, n0_device_run.Prepared],
) -> dict[str, Any]:
    """The completed calls' checks, the comparisons per seed, the timing,
    and the prediction's items."""
    from npu_compile.device import bitwise_equal

    runs = partial["runs"]
    per_call = []
    for run in runs:
        key = (run["label"], run["seed"])
        if key not in calls:
            continue
        got = calls[key]
        hashes = got["report"].get("output_hashes_per_run", [])
        per_call.append(
            {
                "position": run["position"],
                "label": run["label"],
                "seed": run["seed"],
                "npu_run_result": got["report"].get("result"),
                "vs_reference_interpreter": against_reference(
                    got["outputs"], prepared[run["member"]], run["seed"]
                ),
                "timed_runs_equal": len(hashes) > 0
                and len({tuple(h) for h in hashes}) == 1,
                "device_us_median": got["report"]
                .get("timing", {})
                .get("device_us", {})
                .get("median"),
            }
        )
    within = {
        (c["label"], c["seed"]): all(o["passed"] for o in c["vs_reference_interpreter"])
        for c in per_call
    }

    per_seed: dict[str, Any] = {}
    for seed in n4_device_run.SEEDS:
        entry: dict[str, Any] = {}
        for name, first, second in PAIRS:
            a, b = calls.get((first, seed)), calls.get((second, seed))
            if a is None or b is None:
                entry[name] = None
                continue
            entry[name] = {
                "bitwise_equal": bitwise_equal(a["outputs"], b["outputs"]),
                "max_abs": n4_device_run.max_abs(a["outputs"], b["outputs"]),
                "both_within_tolerance": within[(first, seed)]
                and within[(second, seed)],
            }
        per_seed[str(seed)] = entry

    medians = n4_device_run.timing(
        [
            {"label": c["label"], "device_us_median": c["device_us_median"]}
            for c in per_call
        ]
    )["device_us_median"]
    ran = {label: value for label, value in medians.items() if value is not None}
    top, bottom, bracket = n4_device_run.RATIOS["resnet_native_t1_over_installed"]
    value = ran[top] / ran[bottom[0]] if top in ran and bottom[0] in ran else None
    timing = {
        "device_us_median": ran,
        "resnet_native_t1_over_installed_before": {
            "value": value,
            "bracket": list(bracket),
            "in_bracket": None if value is None else bracket[0] <= value <= bracket[1],
            "note": "over the installed blob's runs before the others only: the "
            "runs after (calls 19 to 21) never happened",
        },
    }

    seeds = [str(s) for s in n4_device_run.SEEDS]
    completed = {(c["label"], c["seed"]) for c in per_call}
    failure = partial.get("failure") or {}

    def complete(label: str) -> bool:
        return all((label, s) in completed for s in n4_device_run.SEEDS)

    def all_seeds(name: str, key: str) -> bool | None:
        values = [per_seed[s][name] for s in seeds]
        if any(v is None for v in values):
            return None
        return all(v[key] for v in values)

    items = [
        {
            "item": "mb_conv on three tiles bit for bit equal to the installed "
            "blob on all three seeds",
            "status": "unanswered",
            "how": "its first call (13) lost the device; no output",
        },
        {
            "item": "resnet_block on one tile within the FP16 tolerance of the "
            "one-tile reference on all three seeds",
            "status": "answered" if complete("resnet_native_t1") else "unanswered",
            "how": "calls 7 to 12: the writer's one-tile blob and Intel's one-tile "
            "reference, each against the reference interpreter",
            "value": all_seeds("resnet_native_t1_vs_one_tile", "both_within_tolerance"),
        },
        {
            "item": "resnet_block on three tiles bit for bit equal to the writer's "
            "one-tile blob, and within tolerance of the installed blob",
            "status": "unanswered",
            "how": "calls 16 to 18 never ran",
        },
        {
            "item": "the installed blobs' outputs before and after the others agree",
            "status": "unanswered",
            "how": "calls 19 to 24 never ran",
        },
        {
            "item": "mb_conv: the writer's three-tile blob over the installed blob "
            "in [0.6, 1.5]",
            "status": "unanswered",
            "how": "no device time for the writer's three-tile blob",
        },
        {
            "item": "resnet_block: the writer's one-tile blob over the installed "
            "blob in [0.7, 2.0]",
            "status": "answered" if value is not None else "unanswered",
            "how": "calls 1 to 3 and 10 to 12, on the installed blob's runs before "
            "the others only",
            "value": timing["resnet_native_t1_over_installed_before"]["in_bracket"],
        },
        {
            "item": "resnet_block: the writer's three-tile blob over its one-tile "
            "blob in [0.8, 1.5]",
            "status": "unanswered",
            "how": "calls 16 to 18 never ran",
        },
        {
            "item": "what would falsify it: a device failure on any emitter blob",
            "status": "falsified" if failure else "unanswered",
            "how": (
                f"call {failure.get('position')} ({failure.get('label')}, seed "
                f"{failure.get('seed')}): {failure.get('kind')}"
                if failure
                else "no device failure"
            ),
        },
    ]
    return {
        "per_call": per_call,
        "per_seed": per_seed,
        "checks": {
            "all_completed_within_tolerance": all(within.values()),
            "all_completed_timed_runs_equal": all(
                c["timed_runs_equal"] for c in per_call
            ),
            "resnet_one_tile_equals_installed": all_seeds(
                "resnet_one_tile_vs_installed", "bitwise_equal"
            ),
            "resnet_native_t1_equals_one_tile": all_seeds(
                "resnet_native_t1_vs_one_tile", "bitwise_equal"
            ),
            "resnet_native_t1_equals_installed": all_seeds(
                "resnet_native_t1_vs_installed", "bitwise_equal"
            ),
        },
        "timing": timing,
        "prediction_items": items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--work", type=Path, required=True, help="the run's work directory"
    )
    parser.add_argument(
        "--eval-work",
        type=Path,
        required=True,
        help="a new directory for the inputs prepared again",
    )
    parser.add_argument("--partial", type=Path, default=PARTIAL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    work: Path = args.work.resolve()
    eval_work: Path = args.eval_work.resolve()
    try:
        if eval_work == work or work in eval_work.parents:
            raise Refused("--eval-work must not be inside the run's work directory")
        partial = load_partial(args.partial)
        calls = {
            (run["label"], run["seed"]): load_call(run, work)
            for run in partial["runs"]
            if run.get("ok")
        }
        members = list(partial["members"])
        prepared = {m: n0_device_run.prepare(m, eval_work / m) for m in members}
        inputs = check_inputs(work, eval_work, members)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    from npu_bench import results

    sha, dirty = results.git_state()
    found = evaluate(partial, calls, prepared)
    document = {
        "schema": SCHEMA,
        "partial_record": {
            "file": "experiments/n4/device-run.json",
            "sha256": PARTIAL_SHA256,
            "prediction_id": partial["prediction_id"],
            "prediction_sha": partial["prediction_sha"],
            "run_git_sha": partial["manifest"].get("git_sha"),
            "failure": partial.get("failure"),
        },
        "manifest": {
            "git_sha": sha,
            "git_dirty": dirty,
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "run_directory": str(work),
            "device_contact": "none: outputs and reports read from the run directory",
        },
        "completed_calls": len(calls),
        "inputs_equal_to_the_run": inputs,
        **found,
    }
    n0_device_run.write_record(document, args.out)
    for name, ok in found["checks"].items():
        print(f"{name}: {ok}")
    for item in found["prediction_items"]:
        print(f"{item['status']}: {item['item']}")
    print(f"wrote {args.out}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
