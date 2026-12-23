//===- OVIRToIR.cpp - Serialize ovir to OpenVINO IR -------------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The OpenVINO IR writer (ADR 0035). The format is OpenVINO's IR version 11:
// a `net` of `layers`, each with a type, an opset version, a `data` element
// holding its attributes, and numbered input and output ports with every
// dimension; then the `edges` that join an output port to an input port; and
// a separate weights file holding every Constant's bytes at the offset and
// size its layer names.
//
// The writer makes no decision. It numbers the layers in a fixed order (the
// function's arguments as Parameters, the ops in program order, then one
// Result per returned value), names each layer from its op's NameLoc, writes
// each attribute the way OpenVINO's own serializer writes it, and appends
// each constant's bytes in layer order. Two runs on one module therefore
// give the same bytes, which pytest checks.
//
// Diagnostics follow the dialect's form, `emitOpError() << "<rule text>"`
// with a unique first literal, and scripts/ovir_coverage.py requires each to
// be in an expected-error under test/Target/OpenVINOIR.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/OpenVINOIR/OVIRToIR.h"
#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIROps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;
using namespace mlir::ovir;

namespace {

using Attributes = std::vector<std::pair<std::string, std::string>>;

//===----------------------------------------------------------------------===//
// Formatting, as OpenVINO's serializer writes each kind of value.
//===----------------------------------------------------------------------===//

std::string escapeXml(StringRef text) {
  std::string out;
  for (char c : text) {
    switch (c) {
    case '&':
      out += "&amp;";
      break;
    case '<':
      out += "&lt;";
      break;
    case '>':
      out += "&gt;";
      break;
    case '"':
      out += "&quot;";
      break;
    case '\'':
      out += "&apos;";
      break;
    default:
      out += c;
    }
  }
  return out;
}

/// `1, 1`: OpenVINO's spelling of an integer list attribute.
std::string joinInts(ArrayRef<int64_t> values, StringRef separator = ", ") {
  std::string out;
  llvm::raw_string_ostream os(out);
  for (auto [index, value] : llvm::enumerate(values))
    os << (index ? separator : "") << value;
  return out;
}

/// A float attribute, as the 17 significant digits that recover the double
/// exactly; an f32 attribute is the double that holds it, which is exact too.
std::string formatDouble(double value) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << llvm::format("%.17g", value);
  return out;
}

std::string formatBool(bool value) { return value ? "true" : "false"; }

/// OpenVINO's element type name and port precision for an element type, or
/// nothing for a type the IR cannot hold.
std::optional<std::pair<StringRef, StringRef>> elementNames(Type type) {
  if (type.isF32())
    return std::make_pair(StringRef("f32"), StringRef("FP32"));
  if (type.isF16())
    return std::make_pair(StringRef("f16"), StringRef("FP16"));
  if (type.isSignlessInteger(8))
    return std::make_pair(StringRef("i8"), StringRef("I8"));
  if (type.isUnsignedInteger(8))
    return std::make_pair(StringRef("u8"), StringRef("U8"));
  if (type.isSignlessInteger(32))
    return std::make_pair(StringRef("i32"), StringRef("I32"));
  if (type.isSignlessInteger(64))
    return std::make_pair(StringRef("i64"), StringRef("I64"));
  return std::nullopt;
}

/// A type a port can have: a static shape tensor of an element type the IR
/// holds, with no encoding.
bool isPortType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() && !tensor.getEncoding() &&
         elementNames(tensor.getElementType());
}

std::string layerNameFromLoc(Location loc) {
  if (auto name = dyn_cast<NameLoc>(loc))
    return name.getName().str();
  if (auto fused = dyn_cast<FusedLoc>(loc))
    for (Location inner : fused.getLocations())
      if (auto name = dyn_cast<NameLoc>(inner))
        return name.getName().str();
  return "";
}

//===----------------------------------------------------------------------===//
// The data attributes of each op, in OpenVINO's names.
//===----------------------------------------------------------------------===//

Attributes windowAttributes(ArrayRef<int64_t> strides,
                            ArrayRef<int64_t> dilations,
                            ArrayRef<int64_t> padsBegin,
                            ArrayRef<int64_t> padsEnd, StringRef autoPad) {
  return {{"strides", joinInts(strides)},
          {"dilations", joinInts(dilations)},
          {"pads_begin", joinInts(padsBegin)},
          {"pads_end", joinInts(padsEnd)},
          {"auto_pad", autoPad.str()}};
}

Attributes dataAttributes(Operation *op) {
  return llvm::TypeSwitch<Operation *, Attributes>(op)
      .Case([](ConvertOp o) -> Attributes {
        return {{"destination_type",
                 elementNames(o.getDestinationType())->first.str()}};
      })
      .Case<AddOp, MultiplyOp, SubtractOp>([](auto o) -> Attributes {
        return {{"auto_broadcast", o.getAutoBroadcast().str()}};
      })
      .Case([](GeluOp o) -> Attributes {
        return {{"approximation_mode", o.getApproximationMode().str()}};
      })
      .Case([](ClampOp o) -> Attributes {
        return {{"min", formatDouble(o.getMin().convertToDouble())},
                {"max", formatDouble(o.getMax().convertToDouble())}};
      })
      .Case<ConvolutionOp, GroupConvolutionOp>([](auto o) {
        return windowAttributes(o.getStrides(), o.getDilations(),
                                o.getPadsBegin(), o.getPadsEnd(),
                                o.getAutoPad());
      })
      .Case([](MaxPoolOp o) -> Attributes {
        return {{"strides", joinInts(o.getStrides())},
                {"pads_begin", joinInts(o.getPadsBegin())},
                {"pads_end", joinInts(o.getPadsEnd())},
                {"kernel", joinInts(o.getKernel())},
                {"rounding_type", o.getRoundingType().str()},
                {"auto_pad", o.getAutoPad().str()}};
      })
      .Case([](AvgPoolOp o) -> Attributes {
        // `exclude-pad` is the specification's spelling; the op holds it as
        // exclude_pad because MLIR names cannot contain a hyphen.
        return {{"strides", joinInts(o.getStrides())},
                {"pads_begin", joinInts(o.getPadsBegin())},
                {"pads_end", joinInts(o.getPadsEnd())},
                {"kernel", joinInts(o.getKernel())},
                {"exclude-pad", formatBool(o.getExcludePad())},
                {"rounding_type", o.getRoundingType().str()},
                {"auto_pad", o.getAutoPad().str()}};
      })
      .Case([](MatMulOp o) -> Attributes {
        return {{"transpose_a", formatBool(o.getTransposeA())},
                {"transpose_b", formatBool(o.getTransposeB())}};
      })
      .Case([](BatchNormInferenceOp o) -> Attributes {
        return {{"epsilon", formatDouble(o.getEpsilon().convertToDouble())}};
      })
      .Case([](MVNOp o) -> Attributes {
        return {{"eps", formatDouble(o.getEps().convertToDouble())},
                {"normalize_variance", formatBool(o.getNormalizeVariance())},
                {"eps_mode", o.getEpsMode().str()}};
      })
      .Case([](ScaledDotProductAttentionOp o) -> Attributes {
        return {{"causal", formatBool(o.getCausal())}};
      })
      .Case([](ReshapeOp o) -> Attributes {
        return {{"special_zero", formatBool(o.getSpecialZero())}};
      })
      .Case([](ConcatOp o) -> Attributes {
        return {{"axis", std::to_string(static_cast<int64_t>(o.getAxis()))}};
      })
      .Case([](FakeQuantizeOp o) -> Attributes {
        return {{"levels", std::to_string(o.getLevels())},
                {"auto_broadcast", o.getAutoBroadcast().str()}};
      })
      .Default([](Operation *) -> Attributes { return {}; });
}

/// The OpenVINO type and opset version the op's class carries (OVIROps.td).
std::pair<StringRef, int64_t> openvinoType(Operation *op) {
  return llvm::TypeSwitch<Operation *, std::pair<StringRef, int64_t>>(op)
      .Case<ConstantOp, ConvertOp, AddOp, MultiplyOp, SubtractOp, ReluOp,
            SigmoidOp, HSwishOp, HSigmoidOp, GeluOp, ClampOp, ConvolutionOp,
            GroupConvolutionOp, MaxPoolOp, AvgPoolOp, MatMulOp,
            BatchNormInferenceOp, MVNOp, ScaledDotProductAttentionOp, ReshapeOp,
            TransposeOp, ConcatOp, SliceOp, FakeQuantizeOp>([](auto o) {
        using OpTy = decltype(o);
        return std::make_pair(OpTy::getOpenVINOType(),
                              OpTy::getOpenVINOOpsetVersion());
      })
      .Default([](Operation *) { return std::make_pair(StringRef(), 0); });
}

//===----------------------------------------------------------------------===//
// The writer.
//===----------------------------------------------------------------------===//

struct Port {
  int64_t layer;
  int64_t port;
};

class Writer {
public:
  explicit Writer(func::FuncOp function) : function(function) {}

  LogicalResult run(raw_ostream &xmlOut, raw_ostream &weightsOut);

private:
  func::FuncOp function;
  std::string xml;
  llvm::raw_string_ostream os{xml};
  std::string weights;
  bool wroteConstant = false;
  llvm::DenseMap<Value, Port> producers;
  llvm::DenseMap<Value, std::vector<std::string>> tensorNames;
  llvm::StringSet<> usedNames;
  std::vector<std::pair<Port, Port>> edges;
  int64_t nextLayer = 0;

  std::string uniqueName(std::string candidate, StringRef type, int64_t id);
  void writePort(int64_t id, RankedTensorType type, ArrayRef<std::string> names,
                 StringRef indent);
  void writeData(const Attributes &attributes);
  LogicalResult writeConstantData(ConstantOp op);
};

std::string Writer::uniqueName(std::string candidate, StringRef type,
                               int64_t id) {
  if (candidate.empty())
    candidate = type.str() + "_" + std::to_string(id);
  if (!usedNames.insert(candidate).second) {
    candidate += "_" + std::to_string(id);
    usedNames.insert(candidate);
  }
  return candidate;
}

void Writer::writePort(int64_t id, RankedTensorType type,
                       ArrayRef<std::string> names, StringRef indent) {
  os << indent << "<port id=\"" << id << "\" precision=\""
     << elementNames(type.getElementType())->second << "\"";
  if (!names.empty()) {
    std::string joined;
    for (auto [index, name] : llvm::enumerate(names))
      joined += (index ? "," : "") + name;
    os << " names=\"" << escapeXml(joined) << "\"";
  }
  if (type.getRank() == 0) {
    os << " />\n";
    return;
  }
  os << ">\n";
  for (int64_t dim : type.getShape())
    os << indent << "\t<dim>" << dim << "</dim>\n";
  os << indent << "</port>\n";
}

void Writer::writeData(const Attributes &attributes) {
  if (attributes.empty())
    return;
  os << "\t\t\t<data";
  for (const auto &[name, value] : attributes)
    os << " " << name << "=\"" << escapeXml(value) << "\"";
  os << " />\n";
}

LogicalResult Writer::writeConstantData(ConstantOp op) {
  auto dense = cast<DenseTypedElementsAttr>(op.getValue());
  auto type = cast<RankedTensorType>(op.getType());
  const size_t elementBytes =
      (type.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  const size_t count = static_cast<size_t>(type.getNumElements());
  ArrayRef<char> raw = dense.getRawData();
  const size_t offset = weights.size();
  wroteConstant = true;
  if (dense.isSplat()) {
    for (size_t i = 0; i < count; ++i)
      weights.append(raw.data(), elementBytes);
  } else {
    weights.append(raw.data(), raw.size());
  }
  const size_t size = weights.size() - offset;
  // A dense attribute of byte sized elements holds exactly this many bytes
  // (the dialect has no i1, the one bit packed type).
  assert(size == count * elementBytes && "dense data of an unexpected size");
  writeData({{"element_type", elementNames(type.getElementType())->first.str()},
             {"shape", joinInts(type.getShape())},
             {"offset", std::to_string(offset)},
             {"size", std::to_string(size)}});
  return success();
}

LogicalResult Writer::run(raw_ostream &xmlOut, raw_ostream &weightsOut) {
  Block &body = function.getBody().front();

  // Every argument and result has to be a port type before anything is
  // written; the ops' own types the dialect has already verified.
  for (BlockArgument argument : body.getArguments())
    if (!isPortType(argument.getType()))
      return function.emitOpError()
             << "has an argument OpenVINO IR cannot hold as a Parameter: "
                "argument "
             << argument.getArgNumber() << " is " << argument.getType()
             << ", and a port is a static shape tensor of f32, f16, i8, ui8, "
                "i32 or i64";
  for (auto [index, type] : llvm::enumerate(function.getResultTypes()))
    if (!isPortType(type))
      return function.emitOpError()
             << "has a result OpenVINO IR cannot hold as a Result: result "
             << index << " is " << type
             << ", and a port is a static shape tensor of f32, f16, i8, ui8, "
                "i32 or i64";
  for (Operation &op : body.without_terminator())
    if (!isa_and_present<OVIRDialect>(op.getDialect()))
      return op.emitOpError() << "is not an ovir operation, and the OpenVINO "
                                 "IR serializer writes ovir operations only";

  auto terminator = cast<func::ReturnOp>(body.getTerminator());
  auto nameAttr = [&](DictionaryAttr attrs) -> std::string {
    if (!attrs)
      return "";
    if (auto name = attrs.getAs<StringAttr>("ovir.name"))
      return name.getValue().str();
    return "";
  };

  // Tensor names: each argument's, and each returned value's, which OpenVINO
  // reads from the producing port.
  std::vector<std::string> resultNames;
  for (auto [index, operand] : llvm::enumerate(terminator.getOperands())) {
    std::string name = nameAttr(function.getResultAttrDict(index));
    if (name.empty())
      name = "output" + std::to_string(index);
    resultNames.push_back(name);
    tensorNames[operand].push_back(name);
  }
  std::vector<std::string> argumentNames;
  for (BlockArgument argument : body.getArguments()) {
    std::string name =
        nameAttr(function.getArgAttrDict(argument.getArgNumber()));
    if (name.empty())
      name = "input" + std::to_string(argument.getArgNumber());
    argumentNames.push_back(name);
  }

  os << "<?xml version=\"1.0\"?>\n";
  os << "<net name=\"" << escapeXml(function.getSymName())
     << "\" version=\"11\">\n";
  os << "\t<layers>\n";

  // Parameters.
  for (BlockArgument argument : body.getArguments()) {
    const int64_t id = nextLayer++;
    auto type = cast<RankedTensorType>(argument.getType());
    const std::string &tensorName = argumentNames[argument.getArgNumber()];
    std::string name = uniqueName(tensorName, "Parameter", id);
    os << "\t\t<layer id=\"" << id << "\" name=\"" << escapeXml(name)
       << "\" type=\"Parameter\" version=\"opset1\">\n";
    writeData(
        {{"shape", joinInts(type.getShape(), ",")},
         {"element_type", elementNames(type.getElementType())->first.str()}});
    std::vector<std::string> names = {tensorName};
    for (const std::string &extra : tensorNames.lookup(argument))
      names.push_back(extra);
    os << "\t\t\t<output>\n";
    writePort(0, type, names, "\t\t\t\t");
    os << "\t\t\t</output>\n";
    os << "\t\t</layer>\n";
    producers[argument] = {id, 0};
  }

  // The ops, in program order.
  for (Operation &op : body.without_terminator()) {
    const int64_t id = nextLayer++;
    auto [type, version] = openvinoType(&op);
    std::string name = uniqueName(layerNameFromLoc(op.getLoc()), type, id);
    os << "\t\t<layer id=\"" << id << "\" name=\"" << escapeXml(name)
       << "\" type=\"" << type << "\" version=\"opset" << version << "\">\n";
    if (auto constant = dyn_cast<ConstantOp>(op)) {
      if (failed(writeConstantData(constant)))
        return failure();
    } else {
      writeData(dataAttributes(&op));
    }
    const int64_t inputs = op.getNumOperands();
    if (inputs) {
      os << "\t\t\t<input>\n";
      for (auto [index, operand] : llvm::enumerate(op.getOperands())) {
        writePort(index, cast<RankedTensorType>(operand.getType()), {},
                  "\t\t\t\t");
        edges.push_back(
            {producers.lookup(operand), {id, static_cast<int64_t>(index)}});
      }
      os << "\t\t\t</input>\n";
    }
    os << "\t\t\t<output>\n";
    for (auto [index, result] : llvm::enumerate(op.getResults())) {
      const int64_t port = inputs + static_cast<int64_t>(index);
      writePort(port, cast<RankedTensorType>(result.getType()),
                tensorNames.lookup(result), "\t\t\t\t");
      producers[result] = {id, port};
    }
    os << "\t\t\t</output>\n";
    os << "\t\t</layer>\n";
  }

  // Results.
  for (auto [index, operand] : llvm::enumerate(terminator.getOperands())) {
    const int64_t id = nextLayer++;
    std::string name = uniqueName(resultNames[index] + "/result", "Result", id);
    os << "\t\t<layer id=\"" << id << "\" name=\"" << escapeXml(name)
       << "\" type=\"Result\" version=\"opset1\" output_names=\""
       << escapeXml(resultNames[index]) << "\">\n";
    os << "\t\t\t<input>\n";
    writePort(0, cast<RankedTensorType>(operand.getType()), {}, "\t\t\t\t");
    os << "\t\t\t</input>\n";
    os << "\t\t</layer>\n";
    edges.push_back({producers.lookup(operand), {id, 0}});
  }
  os << "\t</layers>\n";

  os << "\t<edges>\n";
  for (const auto &[from, to] : edges)
    os << "\t\t<edge from-layer=\"" << from.layer << "\" from-port=\""
       << from.port << "\" to-layer=\"" << to.layer << "\" to-port=\""
       << to.port << "\" />\n";
  os << "\t</edges>\n";
  os << "</net>\n";

  // OpenVINO reads an empty weights file as no buffer at all, and then
  // refuses even a zero element Const that points into it ("ptr is Null"),
  // which a module whose only constants are empty (a Transpose's empty
  // order) would be. One zero byte after the last constant keeps the file
  // non-empty; no Const's offset or size covers it.
  if (wroteConstant && weights.empty())
    weights.push_back('\0');
  xmlOut << xml;
  weightsOut << weights;
  return success();
}

} // namespace

LogicalResult mlir::ovir::translateToOpenVINOIR(ModuleOp module,
                                                raw_ostream &xml,
                                                raw_ostream &weights) {
  SmallVector<func::FuncOp> functions;
  for (auto function : module.getOps<func::FuncOp>())
    if (!function.isExternal())
      functions.push_back(function);
  if (functions.size() != 1)
    return module->emitOpError()
           << "expects exactly one function with a body, as an OpenVINO IR "
              "file is one model, but it holds "
           << functions.size();
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<func::FuncOp>(op))
      return op.emitOpError() << "sits beside the model's function, and the "
                                 "OpenVINO IR serializer reads one function "
                                 "and nothing else";
  return Writer(functions.front()).run(xml, weights);
}

void mlir::ovir::registerOVIRToIRTranslation() {
  static llvm::cl::opt<std::string> weightsPath(
      "ir-weights",
      llvm::cl::desc("With --ovir-to-ir: the file to write the weights to "
                     "(the .bin beside the .xml); required"),
      llvm::cl::value_desc("path"), llvm::cl::init(""));

  TranslateFromMLIRRegistration registration(
      "ovir-to-ir",
      "Write an ovir module as OpenVINO IR (XML; weights to "
      "--ir-weights)",
      [](Operation *op, raw_ostream &output) -> LogicalResult {
        // mlir-translate parses the input into a module and hands that over.
        auto module = cast<ModuleOp>(op);
        if (weightsPath.empty())
          return module->emitOpError()
                 << "needs --ir-weights=<path> with --ovir-to-ir, the file "
                    "the weights go to beside the XML";
        // The XML goes to a buffer first, so a failed translation leaves
        // neither file half written.
        std::string xml;
        llvm::raw_string_ostream xmlStream(xml);
        std::string weights;
        llvm::raw_string_ostream weightsStream(weights);
        if (failed(translateToOpenVINOIR(module, xmlStream, weightsStream)))
          return failure();
        std::error_code error;
        llvm::raw_fd_ostream file(weightsPath, error, llvm::sys::fs::OF_None);
        if (error)
          return module->emitOpError()
                 << "could not open the weights file " << weightsPath << ": "
                 << error.message();
        file << weights;
        output << xml;
        return success();
      },
      [](DialectRegistry &registry) {
        registry.insert<func::FuncDialect, OVIRDialect>();
      });
}
