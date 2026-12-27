//===- OVIRToNative.cpp - An ovir module as a native NPU blob ---*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// See OVIRToNative.h. A module goes to N3's emitter (Emitter.h) when one
// tile is asked for and its function holds no ovir.Convert, ovir.Relu or
// ovir.Multiply and at most one ovir.Convolution; every other module goes
// to N4's program writer (Network.h). Diagnostics follow the dialect's form,
// `emitOpError() << "<rule text>"` with a unique first literal, and each is
// in an expected-error under test/Target/NPUNative.
//
// The metadata names are the ones Intel's importer reads from the OpenVINO
// IR the serializer writes for the same module, by the serializer's rules
// as lib/Target/IntelIE/OVIRToIE.cpp restates them: a Parameter is named
// after its tensor, an op after its NameLoc or `<type>_<id>`, a Result
// `<tensor>/result`, with the same suffix on a clash.
//
//===----------------------------------------------------------------------===//

#include "NPU/Target/NPUNative/OVIRToNative.h"
#include "NPU/Dialect/OVIR/IR/OVIRDialect.h"
#include "NPU/Dialect/OVIR/IR/OVIROps.h"
#include "NPU/Target/NPUNative/Network.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::ovir;

namespace {

llvm::cl::opt<unsigned> nativeTiles(
    "native-tiles",
    llvm::cl::desc("With --ovir-to-native: the tiles to write for, 1 to 3; "
                   "more than one goes to the program writer of N4"),
    llvm::cl::init(npu::native::kNativeTiles));

/// A static 1xCxHxW tensor of f16.
bool isBoundary(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() && !tensor.getEncoding() &&
         tensor.getRank() == 4 && tensor.getElementType().isF16() &&
         tensor.getDimSize(0) == 1;
}

std::string nameFromLoc(Location loc) {
  if (auto name = dyn_cast<NameLoc>(loc))
    return name.getName().str();
  if (auto fused = dyn_cast<FusedLoc>(loc))
    for (Location inner : fused.getLocations())
      if (auto name = dyn_cast<NameLoc>(inner))
        return name.getName().str();
  return "";
}

std::string attrName(DictionaryAttr attrs) {
  if (attrs)
    if (auto name = attrs.getAs<StringAttr>("ovir.name"))
      return name.getValue().str();
  return "";
}

/// The FP16 bit patterns of an f16 elements attribute.
std::vector<uint16_t> halfBits(ElementsAttr value) {
  std::vector<uint16_t> out;
  out.reserve(value.getNumElements());
  for (APFloat element : value.getValues<APFloat>())
    out.push_back(
        static_cast<uint16_t>(element.bitcastToAPInt().getZExtValue()));
  return out;
}

/// The module's one function with a body, or failure with the diagnostic.
FailureOr<func::FuncOp> theFunction(ModuleOp module) {
  SmallVector<func::FuncOp> functions;
  for (auto function : module.getOps<func::FuncOp>())
    if (!function.isExternal())
      functions.push_back(function);
  if (functions.size() != 1)
    return module->emitOpError()
           << "expects one function with a body, as the native emitter "
              "writes one network from exactly one, but it holds "
           << functions.size();
  for (Operation &op : module.getBody()->getOperations())
    if (!isa<func::FuncOp>(op))
      return op.emitOpError() << "sits beside the network's function, and "
                                 "the native emitter reads one function and "
                                 "nothing else";
  return functions.front();
}

} // namespace

FailureOr<npu::native::ConvLayer>
mlir::ovir::extractNativeLayer(ModuleOp module) {
  FailureOr<func::FuncOp> found = theFunction(module);
  if (failed(found))
    return failure();
  func::FuncOp function = *found;
  Block &body = function.getBody().front();
  if (body.getNumArguments() != 1)
    return function.emitOpError()
           << "expects one input, as the native emitter covers a network of "
              "one input, but it has "
           << body.getNumArguments();
  if (function.getNumResults() != 1)
    return function.emitOpError()
           << "expects one output, as the native emitter covers a network of "
              "one output, but it has "
           << function.getNumResults();
  if (!isBoundary(body.getArgument(0).getType()))
    return function.emitOpError()
           << "has an input the native emitter does not cover: "
           << body.getArgument(0).getType()
           << ", and the emitter covers a static 1xCxHxW tensor of f16";
  if (!isBoundary(function.getResultTypes().front()))
    return function.emitOpError()
           << "has an output the native emitter does not cover: "
           << function.getResultTypes().front()
           << ", and the emitter covers a static 1xCxHxW tensor of f16";

  ConvolutionOp conv;
  AddOp add;
  for (Operation &op : body.without_terminator()) {
    if (isa<ConstantOp>(op))
      continue;
    if (auto c = dyn_cast<ConvolutionOp>(op)) {
      // A second convolution goes to the program writer (emitModule).
      conv = c;
      continue;
    }
    if (auto a = dyn_cast<AddOp>(op)) {
      if (add)
        return op.emitOpError() << "is a second ovir.Add, and the native "
                                   "emitter covers one bias add";
      add = a;
      continue;
    }
    return op.emitOpError()
           << "is not covered by the native emitter, which covers one "
              "ovir.Convolution with an ovir.Constant filter and an optional "
              "ovir.Add of an ovir.Constant bias";
  }
  if (!conv)
    return function.emitOpError()
           << "holds no ovir.Convolution, and the native emitter writes one "
              "convolution";

  if (conv.getInput() != body.getArgument(0))
    return conv.emitOpError() << "does not read the network's input, and the "
                                 "native emitter covers a single layer";
  auto filterOp = conv.getFilter().getDefiningOp<ConstantOp>();
  auto filterType = cast<RankedTensorType>(conv.getFilter().getType());
  if (!filterOp)
    return conv.emitOpError() << "has a filter that is not an ovir.Constant, "
                                 "which the native emitter needs";
  // The ovir verifier holds auto_pad to "explicit", so the pads are read
  // as written.
  if (llvm::any_of(conv.getDilations(), [](int64_t d) { return d != 1; }))
    return conv.emitOpError()
           << "has a dilation other than 1, which the native emitter does "
              "not cover";
  // The input is f16 (checked above), and the ovir verifier makes the filter
  // and the result share its element type.
  auto outType = cast<RankedTensorType>(conv.getResult().getType());

  Value result = cast<func::ReturnOp>(body.getTerminator()).getOperand(0);
  std::vector<uint16_t> bias;
  if (add) {
    auto biasOp = add.getOperand(1).getDefiningOp<ConstantOp>();
    auto biasType = cast<RankedTensorType>(add.getOperand(1).getType());
    const int64_t K = outType.getDimSize(1);
    if (add.getOperand(0) != conv.getResult() || !biasOp ||
        biasType.getShape() != ArrayRef<int64_t>{1, K, 1, 1} ||
        !biasType.getElementType().isF16() || add.getAutoBroadcast() != "numpy")
      return add.emitOpError()
             << "is not a bias add the native emitter covers: the "
                "convolution's result plus an f16 ovir.Constant of shape "
                "1xKx1x1, numpy broadcast";
    if (result != add.getResult())
      return add.emitOpError()
             << "is a bias add whose result is not the network's output";
    bias = halfBits(biasOp.getValue());
  } else if (result != conv.getResult()) {
    return conv.emitOpError()
           << "has a result that is not the network's output, and no bias "
              "add follows it";
  }
  // Every other op is an ovir.Constant, and its users can only be the
  // convolution's filter, the bias add's second operand or the return,
  // which the checks above settle, so no constant feeds anything else.

  auto inType = cast<RankedTensorType>(conv.getInput().getType());
  npu::native::ConvLayer layer;
  layer.inC = inType.getDimSize(1);
  layer.inH = inType.getDimSize(2);
  layer.inW = inType.getDimSize(3);
  layer.outC = filterType.getDimSize(0);
  layer.kernelH = filterType.getDimSize(2);
  layer.kernelW = filterType.getDimSize(3);
  layer.strideH = conv.getStrides()[0];
  layer.strideW = conv.getStrides()[1];
  layer.padTop = conv.getPadsBegin()[0];
  layer.padLeft = conv.getPadsBegin()[1];
  layer.padBottom = conv.getPadsEnd()[0];
  layer.padRight = conv.getPadsEnd()[1];
  layer.weights = halfBits(filterOp.getValue());
  layer.bias = std::move(bias);

  // Names, in the serializer's order: the Parameter, the ops, the Result.
  llvm::StringSet<> used;
  int64_t nextLayer = 0;
  auto unique = [&](std::string candidate, StringRef type) {
    const int64_t id = nextLayer++;
    if (candidate.empty())
      candidate = type.str() + "_" + std::to_string(id);
    if (!used.insert(candidate).second) {
      candidate += "_" + std::to_string(id);
      used.insert(candidate);
    }
    return candidate;
  };
  std::string argName = attrName(function.getArgAttrDict(0));
  if (argName.empty())
    argName = "input0";
  std::string resName = attrName(function.getResultAttrDict(0));
  if (resName.empty())
    resName = "output0";
  const std::string parameter = unique(argName, "Parameter");
  std::string producer;
  for (Operation &op : body.without_terminator()) {
    StringRef type =
        llvm::TypeSwitch<Operation *, StringRef>(&op)
            .Case([](ConstantOp) { return ConstantOp::getOpenVINOType(); })
            .Case(
                [](ConvolutionOp) { return ConvolutionOp::getOpenVINOType(); })
            .Case([](AddOp) { return AddOp::getOpenVINOType(); })
            .Default([](Operation *) { return StringRef(); });
    std::string name = unique(nameFromLoc(op.getLoc()), type);
    if (op.getNumResults() && op.getResult(0) == result)
      producer = name;
  }
  const std::string resultLayer = unique(resName + "/result", "Result");

  layer.networkName = function.getSymName().str();
  layer.inputName = parameter;
  layer.inputTensorNames = {argName};
  layer.outputName = producer;
  layer.outputFriendlyName = resultLayer;
  layer.outputTensorNames = {resName};

  std::string why = npu::native::refusal(layer);
  if (!why.empty())
    return conv.emitOpError()
           << "is not covered by the native emitter: " << why;
  return layer;
}

FailureOr<npu::native::Network> mlir::ovir::extractNetwork(ModuleOp module,
                                                           unsigned tiles) {
  FailureOr<func::FuncOp> found = theFunction(module);
  if (failed(found))
    return failure();
  func::FuncOp function = *found;
  Block &body = function.getBody().front();
  if (body.getNumArguments() != 1 || function.getNumResults() != 1)
    return function.emitOpError()
           << "expects one input and one output for the program writer, but "
              "it has "
           << body.getNumArguments() << " and " << function.getNumResults();
  auto boundary = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape() && !tensor.getEncoding() &&
           tensor.getRank() == 4 && tensor.getDimSize(0) == 1 &&
           (tensor.getElementType().isF16() || tensor.getElementType().isF32());
  };
  for (Type type :
       {body.getArgument(0).getType(), function.getResultTypes().front()})
    if (!boundary(type))
      return function.emitOpError()
             << "has a boundary tensor the program writer does not cover: "
             << type << ", and it covers a static 1xCxHxW tensor of f16 or f32";

  npu::native::Network net;
  Value arg = body.getArgument(0);
  auto argType = cast<RankedTensorType>(arg.getType());
  net.C = argType.getDimSize(1);
  net.H = argType.getDimSize(2);
  net.W = argType.getDimSize(3);
  net.f32Input = argType.getElementType().isF32();
  // The chain: the network's input as f16 and the value the chain has
  // reached.
  Value in16 = net.f32Input ? Value() : arg;
  Value cur = in16;
  Value result = cast<func::ReturnOp>(body.getTerminator()).getOperand(0);
  auto perChannel = [](Value v, int64_t k) -> std::optional<ElementsAttr> {
    auto c = v.getDefiningOp<ConstantOp>();
    auto type = cast<RankedTensorType>(v.getType());
    if (!c || type.getShape() != ArrayRef<int64_t>{1, k, 1, 1} ||
        !type.getElementType().isF16())
      return std::nullopt;
    return c.getValue();
  };
  auto advance = [&](Value next) { cur = next; };
  for (Operation &op : body.without_terminator()) {
    if (isa<ConstantOp>(op))
      continue;
    if (auto c = dyn_cast<ConvertOp>(op)) {
      auto to = cast<RankedTensorType>(c.getResult().getType());
      if (c.getInput() == arg && net.f32Input && !in16 &&
          to.getElementType().isF16()) {
        in16 = cur = c.getResult();
        continue;
      }
      if (cur && c.getInput() == cur && to.getElementType().isF32() &&
          c.getResult() == result && !net.f32Output) {
        net.f32Output = true;
        advance(c.getResult());
        continue;
      }
      return op.emitOpError()
             << "is a conversion the program writer does not cover: it "
                "converts the network's f32 input to f16, or the chain's f16 "
                "result to the network's f32 output";
    }
    if (!cur || net.f32Output)
      return op.emitOpError()
             << "does not continue the chain from the network's input, "
                "which is what the program writer covers";
    if (auto conv = dyn_cast<ConvolutionOp>(op)) {
      if (conv.getInput() != cur || net.residual)
        return op.emitOpError()
               << "reads a value other than the chain's, and the program "
                  "writer covers a chain of convolutions from the network's "
                  "input before its residual add";
      auto filterOp = conv.getFilter().getDefiningOp<ConstantOp>();
      auto filterType = cast<RankedTensorType>(conv.getFilter().getType());
      if (!filterOp || !filterType.getElementType().isF16())
        return op.emitOpError() << "has a filter that is not an f16 "
                                   "ovir.Constant, which the program writer "
                                   "needs";
      if (llvm::any_of(conv.getDilations(), [](int64_t d) { return d != 1; }))
        return op.emitOpError() << "has a dilation other than 1, which the "
                                   "program writer does not cover";
      npu::native::NetConv layer;
      layer.inC = cast<RankedTensorType>(cur.getType()).getDimSize(1);
      layer.outC = filterType.getDimSize(0);
      layer.kernelH = filterType.getDimSize(2);
      layer.kernelW = filterType.getDimSize(3);
      layer.strideH = conv.getStrides()[0];
      layer.strideW = conv.getStrides()[1];
      layer.padTop = conv.getPadsBegin()[0];
      layer.padLeft = conv.getPadsBegin()[1];
      layer.padBottom = conv.getPadsEnd()[0];
      layer.padRight = conv.getPadsEnd()[1];
      layer.weights = halfBits(filterOp.getValue());
      net.convs.push_back(std::move(layer));
      advance(conv.getResult());
      continue;
    }
    if (auto add = dyn_cast<AddOp>(op)) {
      if (add.getOperand(0) == cur && !net.convs.empty() &&
          add.getOperand(1).getDefiningOp<ConstantOp>()) {
        npu::native::NetConv &last = net.convs.back();
        auto bias = perChannel(add.getOperand(1), last.outC);
        if (net.residual || !bias || !last.bias.empty() ||
            !last.scale.empty() || last.relu ||
            add.getAutoBroadcast() != "numpy")
          return op.emitOpError()
                 << "is not a bias add the program writer covers: an f16 "
                    "ovir.Constant of shape 1xKx1x1 added once to a "
                    "convolution's result, before its scale and ReLU, numpy "
                    "broadcast";
        last.bias = halfBits(*bias);
        advance(add.getResult());
        continue;
      }
      const bool joins =
          (add.getOperand(0) == cur && add.getOperand(1) == in16) ||
          (add.getOperand(0) == in16 && add.getOperand(1) == cur);
      if (!joins || net.convs.empty() || net.residual ||
          add.getOperand(0).getType() != add.getOperand(1).getType())
        return op.emitOpError()
               << "is not a residual add the program writer covers: the "
                  "chain's result plus the network's input, of the same "
                  "type, once";
      net.residual = true;
      advance(add.getResult());
      continue;
    }
    if (auto mul = dyn_cast<MultiplyOp>(op)) {
      std::optional<ElementsAttr> scale;
      if (!net.convs.empty())
        scale = perChannel(mul.getOperand(1), net.convs.back().outC);
      if (mul.getOperand(0) != cur || net.convs.empty() || net.residual ||
          !scale || !net.convs.back().scale.empty() || net.convs.back().relu ||
          mul.getAutoBroadcast() != "numpy")
        return op.emitOpError()
               << "is not a channel scale the program writer covers: a "
                  "convolution's result times an f16 ovir.Constant of shape "
                  "1xKx1x1, once, before its ReLU, numpy broadcast";
      net.convs.back().scale = halfBits(*scale);
      advance(mul.getResult());
      continue;
    }
    if (auto relu = dyn_cast<ReluOp>(op)) {
      const bool afterConv =
          !net.residual && !net.convs.empty() && !net.convs.back().relu;
      const bool afterAdd = net.residual && !net.residualRelu;
      if (relu.getInput() != cur || (!afterConv && !afterAdd))
        return op.emitOpError()
               << "is a ReLU the program writer does not cover: one after a "
                  "convolution's bias and scale, or one after the residual "
                  "add";
      if (afterAdd)
        net.residualRelu = true;
      else
        net.convs.back().relu = true;
      advance(relu.getResult());
      continue;
    }
    return op.emitOpError()
           << "is not covered by the program writer, which covers "
              "ovir.Convert, ovir.Convolution, ovir.Add, ovir.Multiply, "
              "ovir.Relu and ovir.Constant";
  }
  if (cur != result)
    return function.emitOpError()
           << "returns a value that is not the end of the chain the program "
              "writer covers";
  // Every op of the body is a step of the chain or a constant, and each
  // step reads the chain's value (and the input, for the residual add) and
  // constants only, so every value the chain passed through feeds exactly
  // the next step, and the input the first convolution and the residual add.

  // Names, in the serializer's order (as extractNativeLayer).
  llvm::StringSet<> used;
  int64_t nextLayer = 0;
  auto unique = [&](std::string candidate, StringRef type) {
    const int64_t id = nextLayer++;
    if (candidate.empty())
      candidate = type.str() + "_" + std::to_string(id);
    if (!used.insert(candidate).second) {
      candidate += "_" + std::to_string(id);
      used.insert(candidate);
    }
    return candidate;
  };
  std::string argName = attrName(function.getArgAttrDict(0));
  if (argName.empty())
    argName = "input0";
  std::string resName = attrName(function.getResultAttrDict(0));
  if (resName.empty())
    resName = "output0";
  const std::string parameter = unique(argName, "Parameter");
  std::string producer;
  for (Operation &op : body.without_terminator()) {
    StringRef type =
        llvm::TypeSwitch<Operation *, StringRef>(&op)
            .Case([](ConstantOp) { return ConstantOp::getOpenVINOType(); })
            .Case(
                [](ConvolutionOp) { return ConvolutionOp::getOpenVINOType(); })
            .Case([](AddOp) { return AddOp::getOpenVINOType(); })
            .Case([](MultiplyOp) { return MultiplyOp::getOpenVINOType(); })
            .Case([](ReluOp) { return ReluOp::getOpenVINOType(); })
            .Case([](ConvertOp) { return ConvertOp::getOpenVINOType(); })
            .Default([](Operation *) { return StringRef(); });
    std::string name = unique(nameFromLoc(op.getLoc()), type);
    if (op.getNumResults() && op.getResult(0) == result)
      producer = name;
  }
  const std::string resultLayer = unique(resName + "/result", "Result");
  net.networkName = function.getSymName().str();
  net.inputName = parameter;
  net.inputTensorNames = {argName};
  net.outputName = producer;
  net.outputFriendlyName = resultLayer;
  net.outputTensorNames = {resName};

  std::string why = npu::native::networkRefusal(net, tiles);
  if (!why.empty())
    return function.emitOpError() << "is not covered by the program writer on "
                                  << tiles << " tile(s): " << why;
  return net;
}

namespace {

/// Whether a module goes to N4's program writer: more than one tile, or a
/// function with an op N3's emitter does not take (ovir.Convert, ovir.Relu,
/// ovir.Multiply) or more than one convolution.
bool forProgramWriter(func::FuncOp function, unsigned tiles) {
  if (tiles > 1)
    return true;
  unsigned convs = 0;
  for (Operation &op : function.getBody().front()) {
    if (isa<ConvertOp, ReluOp, MultiplyOp>(op))
      return true;
    if (isa<ConvolutionOp>(op))
      ++convs;
  }
  return convs > 1;
}

/// The emitted blob of a module, or failure with the refusal reported.
/// refusal() and networkRefusal() are the emitters' whole contract: what
/// they let through the encoder can hold, so a failure past them is a fault
/// in the emitter, not a rule, and stops the tool.
FailureOr<npu::native::NativeBlob> emitModule(ModuleOp module) {
  FailureOr<func::FuncOp> function = theFunction(module);
  if (failed(function))
    return failure();
  const unsigned tiles = nativeTiles;
  if (tiles < 1 || tiles > npu::native::kMaxNativeTiles)
    return module->emitOpError()
           << "is asked for " << tiles
           << " tiles, and the NPU 5010 has 3 (DPU_GROUPS_3): --native-tiles="
           << tiles;
  auto emit = [&]() -> FailureOr<llvm::Expected<npu::native::NativeBlob>> {
    if (forProgramWriter(*function, tiles)) {
      FailureOr<npu::native::Network> net = extractNetwork(module, tiles);
      if (failed(net))
        return failure();
      return npu::native::emitNetwork(*net, tiles);
    }
    FailureOr<npu::native::ConvLayer> layer = extractNativeLayer(module);
    if (failed(layer))
      return failure();
    return npu::native::emitConv(*layer);
  };
  FailureOr<llvm::Expected<npu::native::NativeBlob>> attempt = emit();
  if (failed(attempt))
    return failure();
  llvm::Expected<npu::native::NativeBlob> &emitted = *attempt;
  if (!emitted)
    llvm::report_fatal_error(
        llvm::Twine("native emitter fault past refusal: ") +
        llvm::toString(emitted.takeError()));
  return std::move(*emitted);
}

} // namespace

void mlir::ovir::registerOVIRToNativeTranslation() {
  TranslateFromMLIRRegistration blob(
      "ovir-to-native",
      "Write an ovir module as an NPU 5010 blob with this project's native "
      "emitter (N3: one FP16 convolution on one tile; N4: a chain of "
      "convolutions with a residual add, on one to three tiles)",
      [](Operation *op, raw_ostream &output) -> LogicalResult {
        FailureOr<npu::native::NativeBlob> emitted =
            emitModule(cast<ModuleOp>(op));
        if (failed(emitted))
          return failure();
        output.write(reinterpret_cast<const char *>(emitted->bytes.data()),
                     emitted->bytes.size());
        return success();
      },
      [](DialectRegistry &registry) {
        registry.insert<func::FuncDialect, OVIRDialect>();
      });
  TranslateFromMLIRRegistration trace(
      "ovir-to-native-trace",
      "Write every value the native emitter sets for an ovir module, with "
      "the rule it follows, one per line",
      [](Operation *op, raw_ostream &output) -> LogicalResult {
        FailureOr<npu::native::NativeBlob> emitted =
            emitModule(cast<ModuleOp>(op));
        if (failed(emitted))
          return failure();
        for (const npu::native::TraceEntry &entry : emitted->trace)
          output << entry.where << "\t0x" << llvm::utohexstr(entry.value)
                 << "\t" << entry.rule << "\n";
        return success();
      },
      [](DialectRegistry &registry) {
        registry.insert<func::FuncDialect, OVIRDialect>();
      });
}
