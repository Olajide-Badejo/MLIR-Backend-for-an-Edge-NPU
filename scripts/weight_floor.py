# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""How many weight channels of each CNN sit at the scale floor (ADR 0049).

    python scripts/weight_floor.py --work <dir>

`npu-quantize` gives each output channel `s_w = max |w| / 127` rounded up
to f16, and never below `2^-14`. A channel at the floor has `max |w| <
127 * 2^-14`, so its weights use fewer than 255 levels. The weights do not
depend on the activation configuration, so one build per member
(`minmax-symmetric`) is read. Writes `experiments/p7/weight_floor.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python")]

from npu_bench.results import git_state  # noqa: E402
from npu_compile.pipeline import Quantization, build_ir, sha256_file  # noqa: E402
from npu_suite import manifest as suite  # noqa: E402

FLOOR = 2.0**-14
MEMBERS = (
    "resnet18",
    "mobilenet_v2",
    "mobilenet_v3_small",
    "efficientnet_b0",
    "lenet",
    "lenet_batched",
    "depthwise_separable",
    "resnet_block",
    "inception_block",
    "conv_bn_relu_stack",
    "dilated_stack",
)
WEIGHTS = re.compile(
    r"npu\.dequantize %\w+ \{axis = \d+ : i64, scales = array<f32: ([^>]*)>.*"
    r"tensor<[^>]*xi8> to .* loc\((#loc\d+)\)"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    members = {m.name: m for m in suite.members(suite.load_manifest())}
    out = {}
    for name in MEMBERS:
        model = suite.load_verified(members[name], suite.cache_root())
        calibration = REPO / "experiments" / "p7" / "calibration" / f"{name}.json"
        ir = build_ir(
            model,
            args.work / name,
            name,
            quantization=Quantization(calibration, "minmax-symmetric", True),
        )
        text = ir.npu.read_text(encoding="utf-8")
        scales = []
        layers = 0
        floored_layers = []
        locations = dict(re.findall(r'^(#loc\d+) = loc\("([^"]+)"\)$', text, re.M))
        for match in WEIGHTS.finditer(text):
            values = [float(v) for v in match.group(1).split(",")]
            layers += 1
            scales += values
            at_floor = sum(1 for v in values if v <= FLOOR)
            if at_floor:
                floored_layers.append(
                    {"layer": locations.get(match.group(2)), "channels": at_floor}
                )
        out[name] = {
            "npu_mlir_sha256": sha256_file(ir.npu),
            "quantized_weight_layers": layers,
            "channels": len(scales),
            "channels_at_floor": sum(1 for v in scales if v <= FLOOR),
            "layers_with_a_channel_at_floor": floored_layers,
        }
        print(
            f"{name}: {out[name]['channels_at_floor']} of {len(scales)} channels at the floor"
        )
    sha, dirty = git_state()
    document = {
        "schema": "npu-weight-floor/1",
        "floor": FLOOR,
        "git_sha": sha,
        "git_dirty": dirty,
        "members": out,
    }
    target = REPO / "experiments" / "p7" / "weight_floor.json"
    target.write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
