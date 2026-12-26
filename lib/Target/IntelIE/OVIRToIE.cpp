//===- OVIRToIE.cpp - Emit ovir as Intel's IE dialect text ------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The hybrid path's emitter (N2, ADR 0065). It writes the text Intel's
// `vpux-opt` parses at the IE level, in the custom op form Intel's own
// printer uses, because N2 Stage A showed that the generic form of a
// constant does not read back (experiments/n2/stage-a.json).
//
// The module it writes has the shape Intel's importer gives an OpenVINO IR
// file: `module @main` holding a `net.NetworkInfo` op (the entry point, one
// `DataInfo` per input and output, with the names the importer would read
// from the IR the serializer writes for the same ovir module) and the
// function, whose body is one IE op or `const.Declare` per ovir op. Names
// follow the serializer's rules (OVIRToIR.cpp) exactly, so a layer has the
// same name on both routes: a Parameter is named after its tensor, an op
// after its NameLoc or `<type>_<id>`, a Result `<tensor>/result`, with the
// same suffix on a clash. Each op's location is the fused location the
// importer gives a layer, `fused<{name = ..., type = ...}>["<name>"]`.
//
// What it covers is what the two N2 models need (mb_conv_c64_h56_k3_f16
// and lenet): Constant, Convert, Convolution, Add, Relu, MaxPool, Reshape
// and MatMul, at the boundary f32 and f16 tensors of static shape. Every
// other op and type is refused by name, and nothing is written for a
// refused module. A Reshape's target, which the dialect requires to be a
// constant whose resolved shape is the result shape, becomes the IE op's
// `shape_value`; a constant used only as a target is not written.
//
// Diagnostics follow the dialect's form, `emitOpError() << "<rule text>"`
// with a unique first literal, and scripts/ovir_coverage.py requires each to
// be in an expected-error under test/Target/IntelIE.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/IntelIE/OVIRToIE.h"
#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIROps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::ovir;

namespace {

//===----------------------------------------------------------------------===//
// Text.
//===----------------------------------------------------------------------===//

/// `text` as an MLIR string literal: `"` and `\` and every byte outside
/// printable ASCII as `\XX`, as MLIR's printer writes them.
std::string quote(StringRef text) {
  std::string out = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\' || c < 0x20 || c >= 0x7F) {
      out += '\\';
      out += llvm::hexdigit(c >> 4, /*LowerCase=*/false);
      out += llvm::hexdigit(c & 0xF, /*LowerCase=*/false);
    } else {
      out += static_cast<char>(c);
    }
  }
  return out + "\"";
}

/// `[1, 1]`: an integer array attribute.
std::string intArray(ArrayRef<int64_t> values) {
  std::string out = "[";
  for (auto [index, value] : llvm::enumerate(values))
    out += (index ? ", " : "") + std::to_string(value);
  return out + "]";
}

std::string typeText(Type type) {
  std::string out;
  llvm::raw_string_ostream os(out);
  type.print(os);
  return out;
}

/// The fused location Intel's importer gives a layer.
std::string layerLoc(StringRef name, StringRef type) {
  return "loc(fused<{name = " + quote(name) + ", type = " + quote(type) +
         "}>[" + quote(name) + "])";
}

/// A type the emitter covers at the function boundary: a static shape
/// tensor of f32 or f16 with no encoding.
bool isBoundaryType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() && !tensor.getEncoding() &&
         (tensor.getElementType().isF32() || tensor.getElementType().isF16());
}

//===----------------------------------------------------------------------===//
// Names, as the serializer gives them.
//===----------------------------------------------------------------------===//

std::string layerNameFromLoc(Location loc) {
  if (auto name = dyn_cast<NameLoc>(loc))
    return name.getName().str();
  if (auto fused = dyn_cast<FusedLoc>(loc))
    for (Location inner : fused.getLocations())
      if (auto name = dyn_cast<NameLoc>(inner))
        return name.getName().str();
  return "";
}

/// The OpenVINO layer type the serializer writes for a covered op, and the
/// OpenVINO operation type Intel's importer puts in the op's location (the
/// two differ only for Const, whose operation is Constant).
struct LayerType {
  StringRef layer;
  StringRef operation;
};

std::optional<LayerType> coveredType(Operation *op) {
  return llvm::TypeSwitch<Operation *, std::optional<LayerType>>(op)
      .Case([](ConstantOp) {
        return LayerType{ConstantOp::getOpenVINOType(), "Constant"};
      })
      .Case<ConvertOp, ConvolutionOp, AddOp, ReluOp, MaxPoolOp, ReshapeOp,
            MatMulOp>([](auto o) {
        using OpTy = decltype(o);
        return LayerType{OpTy::getOpenVINOType(), OpTy::getOpenVINOType()};
      })
      .Default([](Operation *) { return std::nullopt; });
}

//===----------------------------------------------------------------------===//
// The emitter.
//===----------------------------------------------------------------------===//

class Emitter {
public:
  explicit Emitter(func::FuncOp function) : function(function) {}

  LogicalResult run(raw_ostream &out);

private:
  func::FuncOp function;
  std::string text;
  llvm::raw_string_ostream os{text};
  llvm::StringSet<> usedNames;
  int64_t nextLayer = 0;
  llvm::DenseMap<Value, std::string> ssa;
  /// Each value's producing layer, by name.
  llvm::DenseMap<Value, std::string> producerName;
  int64_t nextConstant = 0;
  int64_t nextResult = 0;

  std::string uniqueName(std::string candidate, StringRef type, int64_t id);
  std::string operands(Operation &op, unsigned count);
  std::string operandTypes(Operation &op, unsigned count);
  void emitConstant(ConstantOp op, StringRef name);
  void emitOp(Operation &op, StringRef name, StringRef type);
};

std::string Emitter::uniqueName(std::string candidate, StringRef type,
                                int64_t id) {
  if (candidate.empty())
    candidate = type.str() + "_" + std::to_string(id);
  if (!usedNames.insert(candidate).second) {
    candidate += "_" + std::to_string(id);
    usedNames.insert(candidate);
  }
  return candidate;
}

std::string Emitter::operands(Operation &op, unsigned count) {
  std::string out;
  for (unsigned i = 0; i < count; ++i)
    out += (i ? ", " : "") + ssa.lookup(op.getOperand(i));
  return out;
}

std::string Emitter::operandTypes(Operation &op, unsigned count) {
  std::string out;
  for (unsigned i = 0; i < count; ++i)
    out += (i ? ", " : "") + typeText(op.getOperand(i).getType());
  return out;
}

void Emitter::emitConstant(ConstantOp op, StringRef name) {
  std::string value = nextConstant == 0
                          ? std::string("%cst")
                          : "%cst_" + std::to_string(nextConstant - 1);
  ++nextConstant;
  ssa[op.getResult()] = value;
  // Elements are never elided, whatever the command line asks of the
  // printer: Intel's parser has to read every weight.
  OpPrintingFlags flags;
  flags.elideLargeElementsAttrs(std::numeric_limits<int64_t>::max());
  AsmState state(op.getContext(), flags);
  os << "    " << value << " = const.Declare "
     << typeText(op.getResult().getType()) << " = ";
  op.getValue().print(os, state);
  os << " " << layerLoc(name, "Constant") << "\n";
}

void Emitter::emitOp(Operation &op, StringRef name, StringRef type) {
  std::string value = "%" + std::to_string(nextResult++);
  std::string attributes;
  unsigned inputs = op.getNumOperands();
  std::string ieName =
      llvm::TypeSwitch<Operation *, std::string>(&op)
          .Case([&](ConvertOp o) {
            attributes =
                "{dstElemType = " + typeText(o.getDestinationType()) + "}";
            return "IE.Convert";
          })
          .Case([&](ConvolutionOp o) {
            attributes = "{dilations = " + intArray(o.getDilations()) +
                         ", pads_begin = " + intArray(o.getPadsBegin()) +
                         ", pads_end = " + intArray(o.getPadsEnd()) +
                         ", strides = " + intArray(o.getStrides()) + "}";
            return "IE.Convolution";
          })
          .Case([&](AddOp o) {
            // The dialect represents numpy and none.
            attributes =
                std::string("{auto_broadcast = "
                            "#IE.auto_broadcast_type<") +
                (o.getAutoBroadcast() == "numpy" ? "NUMPY"
                                                 : "NONE_OR_EXPLICIT") +
                ">}";
            return "IE.Add";
          })
          .Case([&](ReluOp) { return "IE.ReLU"; })
          .Case([&](MaxPoolOp o) {
            // The dialect represents floor only.
            attributes = "{kernel_size = " + intArray(o.getKernel()) +
                         ", pads_begin = " + intArray(o.getPadsBegin()) +
                         ", pads_end = " + intArray(o.getPadsEnd()) +
                         ", rounding_type = #IE.rounding_type<FLOOR>"
                         ", strides = " +
                         intArray(o.getStrides()) + "}";
            return "IE.MaxPool";
          })
          .Case([&](ReshapeOp o) {
            // The target, resolved, is the result shape
            // (the dialect's verifier); the importer writes
            // the resolved shape as `shape_value`.
            inputs = 1;
            attributes =
                "{shape_value = " +
                intArray(cast<RankedTensorType>(o.getResult().getType())
                             .getShape()) +
                "}";
            return "IE.Reshape";
          })
          .Case([&](MatMulOp o) {
            std::vector<std::string> flags;
            if (o.getTransposeA())
              flags.push_back("transpose_a");
            if (o.getTransposeB())
              flags.push_back("transpose_b");
            if (!flags.empty())
              attributes = "{" + llvm::join(flags, ", ") + "}";
            return "IE.MatMul";
          })
          .Default([](Operation *) { return ""; });
  os << "    " << value << " = " << ieName << "(" << operands(op, inputs)
     << ")";
  if (!attributes.empty())
    os << " " << attributes;
  os << " : " << operandTypes(op, inputs) << " -> "
     << typeText(op.getResult(0).getType()) << " " << layerLoc(name, type)
     << "\n";
  ssa[op.getResult(0)] = value;
}

LogicalResult Emitter::run(raw_ostream &out) {
  Block &body = function.getBody().front();

  // Everything is checked before anything is written.
  for (BlockArgument argument : body.getArguments())
    if (!isBoundaryType(argument.getType()))
      return function.emitOpError()
             << "has an argument the Intel IE emitter does not cover: "
                "argument "
             << argument.getArgNumber() << " is " << argument.getType()
             << ", and the emitter covers static shape tensors of f32 and "
                "f16";
  for (auto [index, type] : llvm::enumerate(function.getResultTypes()))
    if (!isBoundaryType(type))
      return function.emitOpError()
             << "has a result the Intel IE emitter does not cover: result "
             << index << " is " << type
             << ", and the emitter covers static shape tensors of f32 and "
                "f16";
  for (Operation &op : body.without_terminator()) {
    if (!isa_and_present<OVIRDialect>(op.getDialect()))
      return op.emitOpError() << "is not an ovir operation, and the Intel IE "
                                 "emitter writes ovir operations only";
    if (!coveredType(&op))
      return op.emitOpError()
             << "is not covered by the Intel IE emitter, which covers "
                "ovir.Constant, ovir.Convert, ovir.Convolution, ovir.Add, "
                "ovir.Relu, ovir.MaxPool, ovir.Reshape and ovir.MatMul";
  }

  auto terminator = cast<func::ReturnOp>(body.getTerminator());
  auto nameAttr = [&](DictionaryAttr attrs) -> std::string {
    if (!attrs)
      return "";
    if (auto name = attrs.getAs<StringAttr>("ovir.name"))
      return name.getValue().str();
    return "";
  };

  // Tensor names, as the serializer writes them on the ports.
  llvm::DenseMap<Value, std::vector<std::string>> tensorNames;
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
    std::vector<std::string> &names = tensorNames[argument];
    names.insert(names.begin(), name);
  }

  // Layer names, in the serializer's order: Parameters, ops, Results.
  std::vector<std::string> parameterLayers;
  for (BlockArgument argument : body.getArguments()) {
    const int64_t id = nextLayer++;
    parameterLayers.push_back(
        uniqueName(argumentNames[argument.getArgNumber()], "Parameter", id));
    producerName[argument] = parameterLayers.back();
  }
  llvm::DenseMap<Operation *, std::string> opLayers;
  for (Operation &op : body.without_terminator()) {
    const int64_t id = nextLayer++;
    opLayers[&op] =
        uniqueName(layerNameFromLoc(op.getLoc()), coveredType(&op)->layer, id);
    producerName[op.getResult(0)] = opLayers[&op];
  }
  std::vector<std::string> resultLayers;
  for (const std::string &name : resultNames) {
    const int64_t id = nextLayer++;
    resultLayers.push_back(uniqueName(name + "/result", "Result", id));
  }

  auto sortedNames = [&](Value value) {
    std::vector<std::string> names = tensorNames.lookup(value);
    llvm::sort(names);
    std::string out = "[";
    for (auto [index, name] : llvm::enumerate(names))
      out += (index ? ", " : "") + quote(name);
    return out + "]";
  };

  StringRef symbol = function.getSymName();
  os << "module @" << symbol << " {\n";
  os << "  net.NetworkInfo entryPoint : @" << symbol << " inputsInfo : {\n";
  for (BlockArgument argument : body.getArguments()) {
    const std::string &layer = parameterLayers[argument.getArgNumber()];
    os << "    DataInfo " << quote(layer)
       << " tensorNames = " << sortedNames(argument) << " : "
       << typeText(argument.getType()) << " " << layerLoc(layer, "Parameter")
       << "\n";
  }
  os << "  } outputsInfo : {\n";
  for (auto [index, operand] : llvm::enumerate(terminator.getOperands())) {
    const std::string &primary = producerName.lookup(operand);
    os << "    DataInfo " << quote(primary);
    if (resultLayers[index] != primary)
      os << " friendlyName = " << quote(resultLayers[index]);
    os << " tensorNames = " << sortedNames(operand) << " : "
       << typeText(operand.getType()) << " "
       << layerLoc(resultLayers[index], "Result") << "\n";
  }
  os << "  } loc(unknown)\n";

  os << "  func.func @" << symbol << "(";
  for (BlockArgument argument : body.getArguments()) {
    const unsigned index = argument.getArgNumber();
    std::string value = "%arg" + std::to_string(index);
    ssa[argument] = value;
    os << (index ? ", " : "") << value << ": " << typeText(argument.getType())
       << " " << layerLoc(parameterLayers[index], "Parameter");
  }
  os << ")";
  auto results = function.getResultTypes();
  if (results.size() == 1) {
    os << " -> " << typeText(results.front());
  } else if (results.size() > 1) {
    os << " -> (";
    for (auto [index, type] : llvm::enumerate(results))
      os << (index ? ", " : "") << typeText(type);
    os << ")";
  }
  os << " {\n";

  for (Operation &op : body.without_terminator()) {
    if (auto constant = dyn_cast<ConstantOp>(op)) {
      // A constant only a Reshape reads as its target is the IE op's
      // attribute, not an operand.
      bool operand = llvm::any_of(constant->getUses(), [](OpOperand &use) {
        auto reshape = dyn_cast<ReshapeOp>(use.getOwner());
        return !reshape || use.getOperandNumber() != 1;
      });
      if (operand)
        emitConstant(constant, opLayers[&op]);
      continue;
    }
    emitOp(op, opLayers[&op], coveredType(&op)->operation);
  }

  os << "    return";
  for (auto [index, operand] : llvm::enumerate(terminator.getOperands()))
    os << (index ? ", " : " ") << ssa.lookup(operand);
  if (terminator.getNumOperands()) {
    os << " :";
    for (auto [index, operand] : llvm::enumerate(terminator.getOperands()))
      os << (index ? ", " : " ") << typeText(operand.getType());
  }
  os << " "
     << layerLoc(resultNames.empty() ? std::string("output") : resultNames[0],
                 "Output")
     << "\n";
  os << "  } " << layerLoc(symbol, "Func") << "\n";
  os << "} " << layerLoc("module", "Module") << "\n";

  out << text;
  return success();
}

} // namespace

LogicalResult mlir::ovir::translateToIntelIE(ModuleOp module, raw_ostream &os) {
  SmallVector<func::FuncOp> functions;
  for (auto function : module.getOps<func::FuncOp>())
    if (!function.isExternal())
      functions.push_back(function);
  if (functions.size() != 1)
    return module->emitOpError()
           << "holds " << functions.size()
           << " functions with a body, and the Intel IE emitter writes one "
              "network from exactly one";
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<func::FuncOp>(op))
      return op.emitOpError() << "sits beside the network's function, and "
                                 "the Intel IE emitter reads one function "
                                 "and nothing else";
  return Emitter(functions.front()).run(os);
}

void mlir::ovir::registerOVIRToIntelIETranslation() {
  TranslateFromMLIRRegistration registration(
      "ovir-to-intel-ie",
      "Write an ovir module as an Intel NPU compiler IE dialect module "
      "(text, for vpux-opt; the N2 hybrid path)",
      [](Operation *op, raw_ostream &output) -> LogicalResult {
        return translateToIntelIE(cast<ModuleOp>(op), output);
      },
      [](DialectRegistry &registry) {
        registry.insert<func::FuncDialect, OVIRDialect>();
      });
}
