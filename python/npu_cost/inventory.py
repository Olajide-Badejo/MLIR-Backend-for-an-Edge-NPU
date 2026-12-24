# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""The layer inventory: what a profiled layer is, and where it comes from.

The driver's layer level profile (``ZE_GRAPH_PROFILING_LAYER_LEVEL``) lists
the layers of the blob Intel's compiler made, each with a name, the
compiler's op type, an execution unit (``DPU``, ``Shave`` or ``DMA``, as
npu-run names it from which busy time is non zero), a span (its first
task's start to its last compute task's end) and its busy time on each
engine. This module maps those layers back to the OpenVINO IR this project
serialized (ADR 0045):

1. **By name.** A layer whose name is an IR node's name is that node
   (class ``source``). The compiler names a fused group after one of its
   nodes: a convolution after the ``Convolution``, not its bias ``Add``.
2. **Renamed.** A layer whose name is no IR node's, when an IR node of the
   same op type has no layer of its own, is paired with it, the k-th such
   layer in the order of its numeric suffix with the k-th such node in the
   IR's order (class ``renamed``): the compiler names the convolution it
   fused a following ``Multiply`` or ``BatchNormInference`` into after a
   node it created (``Multiply_87388``). The pairing is by type and order,
   not by evidence in the blob, and says so.
3. **Fused.** Every IR node with no layer of its own, other than the
   structural ones, belongs to a layer: the layer of its first data
   producer that has one, or failing that (an input ``Convert`` folded
   into the first convolution) the layer of its first consumer that has
   one. Reshapes and the like are free: they belong to a layer and cost
   nothing.
4. **Compiler.** A layer that is neither (no IR node, no unpaired node of
   its type) is a layer the compiler inserted (class ``compiler``). It is
   reported as its own class, never dropped.

`predict_layers` turns an IR into the layer list the compiler is expected
to make, by the fusion rules the suite's profiles show (ADR 0045), for a
prediction without a profile; `compare` says how far that list is from a
measured one.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

#: IR nodes that are never a layer of their own and never cost anything:
#: graph inputs, constants and outputs (a profiled output is a ``Result``
#: layer found by name, rule 1).
STRUCTURAL: Final[frozenset[str]] = frozenset({"Parameter", "Const", "Result"})

#: IR nodes that only reinterpret a tensor's shape; no data moves.
FREE: Final[frozenset[str]] = frozenset({"Reshape", "Squeeze", "Unsqueeze", "Flatten"})

#: Activations the DPU applies to a layer's output (its post processing
#: stage), seen fused in every suite profile.
FUSED_ACTIVATIONS: Final[frozenset[str]] = frozenset(
    {"Relu", "Clamp", "Sigmoid", "HSwish", "Gelu", "Swish", "Tanh", "Elu"}
)

#: The compiler's op type for an IR type, where the two differ.
COMPILER_TYPE: Final[dict[str, str]] = {"Slice": "StridedSlice"}

#: The execution unit of a layer the inventory predicts, by compiler type,
#: as the suite's profiles show it at -O0 (ADR 0045). ``Result`` is absent:
#: whether a Result is a layer, and on which unit, is not predicted.
PREDICTED_UNIT: Final[dict[str, str]] = {
    "Convolution": "DPU",
    "GroupConvolution": "DPU",
    "MatMul": "DPU",
    "Add": "DPU",
    "Multiply": "DPU",
    "AvgPool": "DPU",
    "MaxPool": "DPU",
    "FakeQuantize": "DPU",
    "StridedSlice": "DPU",
    "MVN": "Shave",
    "ScaledDotProductAttention": "Shave",
    "HSigmoid": "Shave",
    "Convert": "DMA",
    "Transpose": "DMA",
    "Concat": "DMA",
}

#: Bytes per element of an IR port precision.
ELEMENT_BYTES: Final[dict[str, int]] = {
    "FP32": 4,
    "FP16": 2,
    "BF16": 2,
    "I32": 4,
    "I64": 8,
    "I8": 1,
    "U8": 1,
    "BOOLEAN": 1,
}

_SUFFIX = re.compile(r"^[A-Za-z]+_(\d+)$")


# =============================================================================
# The IR.
# =============================================================================


@dataclass(frozen=True)
class Port:
    dims: tuple[int, ...]
    precision: str

    @property
    def elements(self) -> int:
        return math.prod(self.dims) if self.dims else 1

    @property
    def bytes(self) -> int:
        return self.elements * ELEMENT_BYTES.get(self.precision, 2)


@dataclass
class Node:
    index: int
    id: str
    name: str
    type: str
    data: dict[str, str]
    inputs: list[Port]
    outputs: list[Port]
    #: ``(producer id, producer port index)`` per input port, in port order.
    producers: list[str | None] = field(default_factory=list)
    consumers: list[str] = field(default_factory=list)


@dataclass
class Graph:
    nodes: dict[str, Node]
    order: list[str]

    @property
    def by_name(self) -> dict[str, Node]:
        return {node.name: node for node in self.nodes.values()}

    def producer(self, node: Node, port: int) -> Node | None:
        if port >= len(node.producers):
            return None
        source = node.producers[port]
        return self.nodes[source] if source is not None else None

    def data_producers(self, node: Node) -> list[Node]:
        """The producers of ``node`` that are not constants, in port order."""
        out = []
        for source in node.producers:
            if source is not None and self.nodes[source].type != "Const":
                out.append(self.nodes[source])
        return out

    def consumers(self, node: Node) -> list[Node]:
        return [self.nodes[c] for c in node.consumers]


def _ports(element: ElementTree.Element | None) -> tuple[list[Port], list[str]]:
    ports: list[Port] = []
    ids: list[str] = []
    if element is None:
        return ports, ids
    for port in element.findall("port"):
        dims = tuple(int(d.text or 0) for d in port.findall("dim"))
        ports.append(Port(dims, port.get("precision", "FP16")))
        ids.append(port.get("id", ""))
    return ports, ids


def parse_ir(source: Path | str) -> Graph:
    """An OpenVINO IR ``.xml`` (a path, or the text itself) as a `Graph`."""
    text = source if isinstance(source, str) else source.read_text(encoding="utf-8")
    root = ElementTree.fromstring(text)
    nodes: dict[str, Node] = {}
    port_index: dict[tuple[str, str], tuple[str, int]] = {}
    order: list[str] = []
    for index, layer in enumerate(root.iter("layer")):
        data = layer.find("data")
        inputs, input_ids = _ports(layer.find("input"))
        outputs, output_ids = _ports(layer.find("output"))
        node = Node(
            index=index,
            id=layer.get("id", ""),
            name=layer.get("name", ""),
            type=layer.get("type", ""),
            data=dict(data.attrib) if data is not None else {},
            inputs=inputs,
            outputs=outputs,
            producers=[None] * len(inputs),
        )
        nodes[node.id] = node
        order.append(node.id)
        for position, port_id in enumerate(input_ids):
            port_index[(node.id, port_id)] = ("in", position)
        for position, port_id in enumerate(output_ids):
            port_index[(node.id, port_id)] = ("out", position)
    for edge in root.iter("edge"):
        source, target = edge.get("from-layer", ""), edge.get("to-layer", "")
        direction, position = port_index[(target, edge.get("to-port", ""))]
        if direction != "in":
            raise ValueError(f"edge into an output port of layer {target}")
        nodes[target].producers[position] = source
        nodes[source].consumers.append(target)
    return Graph(nodes, order)


# =============================================================================
# The features of a layer: what the cost model reads.
# =============================================================================


def _weight_const(graph: Graph, node: Node, port: int) -> Node | None:
    """The constant behind input ``port`` of ``node``, through the
    Convert, Subtract and Multiply of a dequantized weight (ADR 0038)."""
    current = graph.producer(node, port)
    for _ in range(4):
        if current is None or current.type == "Const":
            return current
        if current.type not in ("Convert", "Subtract", "Multiply"):
            return None
        if current.type != "Convert":
            # The zero point or the scale: a constant, or a converted one.
            other = graph.producer(current, 1)
            if other is not None and other.type == "Convert":
                other = graph.producer(other, 0)
            if other is None or other.type != "Const":
                return None
        current = graph.producer(current, 0)
    return None


def _is_constant(graph: Graph, node: Node, port: int) -> bool:
    """Whether input ``port`` of ``node`` is a constant: a Const, or a
    weight dequantized from one (not an activation)."""
    source = graph.producer(node, port)
    return source is None or _weight_const(graph, node, port) is not None


def _int_list(text: str | None) -> list[int]:
    return [int(v) for v in (text or "").replace(" ", "").split(",") if v]


def _reaches(
    graph: Graph,
    start: Node | None,
    target: str,
    upstream: bool,
    through: frozenset[str] | set[str],
) -> bool:
    """Whether a chain from ``start`` through nodes of the types or names in
    ``through`` reaches a node of type ``target``."""
    seen: set[str] = set()
    frontier = [start] if start is not None else []
    while frontier:
        current = frontier.pop()
        if current.id in seen:
            continue
        seen.add(current.id)
        if current.type == target:
            return True
        if current.type in through or current.name in through:
            frontier += (
                graph.data_producers(current) if upstream else graph.consumers(current)
            )
    return False


#: What a host layout tensor may pass through between a graph input or
#: output and a layer: precision conversions and reshapes.
_HOST_PATH: Final[frozenset[str]] = frozenset({"Convert"}) | FREE


def tensors(
    graph: Graph, node: Node, fused: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """The activations a layer reads and writes: shape, bytes, and whether
    each is a graph input or output (``boundary``), which this project's IR
    holds in its own layout (NCHW) rather than the compiler's."""
    through = set(_HOST_PATH) | set(fused)
    out: list[dict[str, Any]] = []
    for port, p in enumerate(node.inputs):
        source = graph.producer(node, port)
        if source is None or _is_constant(graph, node, port):
            continue
        out.append(
            {
                "role": "in",
                "dims": list(p.dims),
                "bytes": p.bytes,
                "boundary": _reaches(graph, source, "Parameter", True, through),
            }
        )
    if node.outputs:
        port_out = node.outputs[0]
        boundary = any(
            _reaches(graph, consumer, "Result", False, through)
            for consumer in graph.consumers(node)
        )
        out.append(
            {
                "role": "out",
                "dims": list(port_out.dims),
                "bytes": port_out.bytes,
                "boundary": boundary,
            }
        )
    return out


def features(graph: Graph, node: Node, fused: Iterable[str] = ()) -> dict[str, Any]:
    """The cost model's inputs for the layer whose primary node is ``node``
    (and which absorbed the IR nodes ``fused``): its kind, multiply
    accumulates (or elementwise operations), bytes of activations in,
    weights and activations out, the activations' shapes and whether each
    is a graph boundary, and its precision."""
    kind = node.type
    out = node.outputs[0] if node.outputs else Port((), "FP16")
    data_inputs = [
        (port, p)
        for port, p in enumerate(node.inputs)
        if not _is_constant(graph, node, port)
    ]
    in_bytes = sum(p.bytes for _, p in data_inputs)
    weight_bytes = 0
    precision = "fp16"
    macs = 0
    record: dict[str, Any] = {}
    if kind in ("Convolution", "GroupConvolution"):
        weight = _weight_const(graph, node, 1)
        w_dims = node.inputs[1].dims
        n, cin, h, w = node.inputs[0].dims
        _, cout, ho, wo = out.dims
        if kind == "Convolution":
            cout_w, cin_g, kh, kw = w_dims
            groups = 1
        else:
            groups, cout_g, cin_g, kh, kw = w_dims
            cout_w = groups * cout_g
        macs = n * cout_w * ho * wo * cin_g * kh * kw
        weight_bytes = (
            math.prod(w_dims) * ELEMENT_BYTES.get(weight.outputs[0].precision, 2)
            if weight is not None
            else node.inputs[1].bytes
        )
        if weight is not None and weight.outputs[0].precision in ("I8", "U8"):
            source = graph.producer(node, 0)
            if source is not None and source.type == "FakeQuantize":
                precision = "int8"
        strides = _int_list(node.data.get("strides"))
        record.update(
            cin=cin, cout=cout, h=h, w=w, ho=ho, wo=wo, kh=kh, kw=kw,
            stride=strides[0] if strides else 1, groups=groups,
            depthwise=groups > 1 and groups == cin == cout,
        )  # fmt: skip
    elif kind == "MatMul":
        a, b = node.inputs[0].dims, node.inputs[1].dims
        ta = node.data.get("transpose_a", "false") == "true"
        tb = node.data.get("transpose_b", "false") == "true"
        m, k = (a[-1], a[-2]) if ta else (a[-2], a[-1])
        n_cols = b[-2] if tb else b[-1]
        batch = math.prod(out.dims[:-2]) if len(out.dims) > 2 else 1
        macs = batch * m * k * n_cols
        weight = _weight_const(graph, node, 1)
        if weight is not None:
            weight_bytes = math.prod(b) * ELEMENT_BYTES.get(
                weight.outputs[0].precision, 2
            )
            if weight.outputs[0].precision in ("I8", "U8"):
                source = graph.producer(node, 0)
                if source is not None and source.type == "FakeQuantize":
                    precision = "int8"
        record.update(m=m * batch, k=k, n=n_cols)
    elif kind in ("AvgPool", "MaxPool"):
        kernel = _int_list(node.data.get("kernel"))
        window = math.prod(kernel) if kernel else 1
        macs = out.elements * window
        record.update(c=out.dims[1] if len(out.dims) > 1 else 1, window=window)
    elif kind == "ReduceMean":
        macs = node.inputs[0].elements
    elif kind == "ScaledDotProductAttention":
        q, k_dims = node.inputs[0].dims, node.inputs[1].dims
        heads = math.prod(q[:-2])
        macs = 2 * heads * q[-2] * k_dims[-2] * q[-1]
        record.update(heads=heads, s=q[-2], d=q[-1])
    else:
        macs = out.elements
    if kind in ("Add", "Multiply") and len(data_inputs) == 2:
        broadcast = data_inputs[0][1].elements != data_inputs[1][1].elements
        record["broadcast"] = broadcast
    record.update(
        kind=kind,
        tensors=tensors(graph, node, fused),
        macs=int(macs),
        elements=out.elements,
        in_bytes=int(in_bytes),
        weight_bytes=int(weight_bytes),
        out_bytes=int(out.bytes),
        precision=precision,
    )
    return record


# =============================================================================
# Mapping a profile to the IR.
# =============================================================================


@dataclass
class LayerRecord:
    """One profiled (or predicted) layer and the IR nodes it came from."""

    name: str
    layer_type: str
    exec_type: str
    mapping: str
    node: str | None
    fused: list[str] = field(default_factory=list)
    features: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layer_type": self.layer_type,
            "exec_type": self.exec_type,
            "mapping": self.mapping,
            "node": self.node,
            "fused": list(self.fused),
            "features": self.features,
        }


MAPPINGS: Final[tuple[str, ...]] = ("source", "renamed", "compiler")


def _is_layer_candidate(node: Node) -> bool:
    return node.type not in STRUCTURAL | FREE | FUSED_ACTIVATIONS


def _suffix(name: str) -> int:
    match = _SUFFIX.match(name)
    return int(match.group(1)) if match else 1 << 62


def _assign_fused(graph: Graph, records: dict[str, LayerRecord]) -> None:
    """Rule 3: every non structural IR node without a layer joins one."""
    owner: dict[str, str] = {}
    by_name = graph.by_name
    for name, record in records.items():
        if record.node is not None:
            owner[by_name[record.node].id] = name
    pending: list[str] = []
    for node_id in graph.order:
        node = graph.nodes[node_id]
        if node_id in owner or node.type in ("Parameter", "Const"):
            continue
        if node.type == "Result":
            continue
        for producer in graph.data_producers(node):
            if producer.id in owner:
                owner[node_id] = owner[producer.id]
                break
        else:
            pending.append(node_id)
    for node_id in reversed(pending):
        node = graph.nodes[node_id]
        for consumer in graph.consumers(node):
            if consumer.id in owner:
                owner[node_id] = owner[consumer.id]
                break
    for node_id in graph.order:
        node = graph.nodes[node_id]
        if node_id in owner and node.name != records[owner[node_id]].node:
            records[owner[node_id]].fused.append(node.name)


def map_profile(graph: Graph, layers: Sequence[dict[str, Any]]) -> list[LayerRecord]:
    """The profiled ``layers`` (``name``, ``layer_type``, ``exec_type``) mapped
    to ``graph`` by rules 1 to 4, in the profile's order."""
    by_name = graph.by_name
    records: dict[str, LayerRecord] = {}
    claimed: set[str] = set()
    unnamed: list[dict[str, Any]] = []
    for layer in layers:
        node = by_name.get(layer["name"])
        if node is not None:
            records[layer["name"]] = LayerRecord(
                layer["name"],
                layer["layer_type"],
                layer["exec_type"],
                "source",
                node.name,
            )
            claimed.add(node.name)
        else:
            unnamed.append(layer)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for layer in unnamed:
        by_type.setdefault(layer["layer_type"], []).append(layer)
    for layer_type, group in by_type.items():
        candidates = [
            graph.nodes[i]
            for i in graph.order
            if graph.nodes[i].name not in claimed
            and COMPILER_TYPE.get(graph.nodes[i].type, graph.nodes[i].type)
            == layer_type
        ]
        group.sort(key=lambda layer: (_suffix(layer["name"]), layer["name"]))
        for index, layer in enumerate(group):
            if index < len(candidates):
                node = candidates[index]
                records[layer["name"]] = LayerRecord(
                    layer["name"], layer_type, layer["exec_type"], "renamed", node.name
                )
                claimed.add(node.name)
            else:
                records[layer["name"]] = LayerRecord(
                    layer["name"], layer_type, layer["exec_type"], "compiler", None
                )
    _assign_fused(graph, records)
    for record in records.values():
        if record.node is not None:
            record.features = features(graph, by_name[record.node], record.fused)
    return [records[layer["name"]] for layer in layers]


# =============================================================================
# Predicting the layers of an IR.
# =============================================================================


def _fuses_into_producer(graph: Graph, node: Node) -> bool:
    """Whether ``node`` joins its producer's layer by the rules the suite's
    profiles show (ADR 0045)."""
    producers = graph.data_producers(node)
    has_const = any(
        source is not None and graph.nodes[source].type == "Const"
        for source in node.producers
    )
    kind = node.type
    if kind in FUSED_ACTIVATIONS or kind in ("BatchNormInference", "Subtract"):
        return True
    if kind == "Convert":
        # An output Convert joins its producer; an input Convert of a
        # Parameter is its own DMA layer (or folded into a consumer, which
        # is not predictable from the IR: ADR 0045).
        return not (producers and producers[0].type == "Parameter")
    if kind == "Add" and has_const and len(producers) == 1:
        # A bias joins a convolution or a MatMul; the shift of a layer norm
        # (an Add of a constant after the scale Multiply) is a layer.
        return producers[0].type in ("Convolution", "GroupConvolution", "MatMul")
    if kind == "Multiply":
        if has_const and len(producers) == 1:
            # A per channel scale joins the producer; a layer norm's scale
            # joins the shift that follows it.
            return True
        # x * sigmoid(x), SiLU, is applied by the DPU to x's layer; a
        # squeeze and excitation scale, x * sigmoid(y), is a layer.
        for sigmoid in (p for p in producers if p.type == "Sigmoid"):
            others = [p.id for p in producers if p is not sigmoid]
            if graph.data_producers(sigmoid) and (
                graph.data_producers(sigmoid)[0].id in others
            ):
                return True
        return False
    if kind == "Transpose":
        # A Transpose straight after an attention is folded into it, and one
        # after a convolution (through reshapes, its bias and activation) is
        # the layout the DPU writes the convolution's output in.
        current = producers[0] if producers else None
        while current is not None and (
            current.type in FREE | FUSED_ACTIVATIONS or current.type == "Add"
        ):
            if current.type == "Add" and len(graph.data_producers(current)) != 1:
                break
            upstream = graph.data_producers(current)
            current = upstream[0] if upstream else None
        return current is not None and current.type in (
            "ScaledDotProductAttention",
            "Convolution",
            "GroupConvolution",
        )
    if kind == "Slice":
        # The split of a fused QKV projection reads a view.
        return bool(producers) and producers[0].type == "Transpose"
    if kind == "Concat":
        return not has_const
    if kind == "Convolution":
        return False
    return False


def _same_shape_operands(graph: Graph, node: Node) -> bool:
    data = [
        p for port, p in enumerate(node.inputs) if not _is_constant(graph, node, port)
    ]
    return len(data) == 2 and data[0].elements == data[1].elements


def predict_layers(graph: Graph) -> list[LayerRecord]:
    """The layers the compiler is expected to make of ``graph``, by the
    fusion rules, in the IR's order, with their features."""
    records: dict[str, LayerRecord] = {}
    for node_id in graph.order:
        node = graph.nodes[node_id]
        if node.type in STRUCTURAL | FREE:
            continue
        if _fuses_into_producer(graph, node):
            continue
        layer_type = COMPILER_TYPE.get(node.type, node.type)
        if node.type == "ReduceMean":
            layer_type = "AvgPool"
        unit = PREDICTED_UNIT.get(layer_type, "DPU")
        if node.type == "Multiply" and _same_shape_operands(graph, node):
            # The sweep shows a Multiply of two same shape activations on
            # the SHAVE (``inferred.multiply_on_shave``).
            unit = "Shave"
        records[node.name] = LayerRecord(
            node.name, layer_type, unit, "source", node.name
        )
    _assign_fused(graph, records)
    by_name = graph.by_name
    for record in records.values():
        record.features = features(graph, by_name[record.node or ""], record.fused)
    return list(records.values())


def compare(
    predicted: Iterable[LayerRecord], measured: Iterable[LayerRecord]
) -> dict[str, Any]:
    """How the predicted layer list differs from the measured one, by the IR
    node each layer comes from."""
    p = {r.node: r for r in predicted if r.node is not None}
    m = {r.node: r for r in measured if r.node is not None}
    compiler = [r.name for r in measured if r.node is None]
    both = sorted(set(p) & set(m))
    return {
        "predicted": len(p),
        "measured": len(m) + len(compiler),
        "matched": len(both),
        "missing": sorted(f"{m[n].layer_type}:{n}" for n in set(m) - set(p)),
        "extra": sorted(f"{p[n].layer_type}:{n}" for n in set(p) - set(m)),
        "unit_differs": sorted(
            f"{n}:{p[n].exec_type}->{m[n].exec_type}"
            for n in both
            if p[n].exec_type != m[n].exec_type
        ),
        "compiler_layers": compiler,
        "exact": not (set(m) ^ set(p)) and not compiler,
    }
