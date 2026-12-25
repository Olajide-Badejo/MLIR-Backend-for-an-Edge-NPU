//===- Quantize.cpp - INT8 post training quantization -----------*- C++ -*-===//
//
// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The quantization pass (spec Section 14, ADR 0049): a float npu module and
// calibration's statistics file in, the same module with npu.quantize and
// npu.dequantize (ADR 0024) around the ops the INT8 policy chooses out.
//
// The pass is all or nothing. It first reads the file and checks it against
// the module, value by value, and only then changes the IR; a failure at
// any point leaves the module as it was, apart from ops already rewritten
// when a later weight is refused, and the pass then fails, so nothing of a
// failed run reaches a compile.
//
// Keys (python/npu_quant/calibration.py): `arg<N>` is the function's N-th
// argument; `op:<I>` the result of the I-th op of the body in program order,
// counting every op except the terminator.
//
// Every diagnostic starts with a unique literal, and each is the
// expected-error of a lit test under test/Transforms.
//
//===----------------------------------------------------------------------===//

#include "NPU/Dialect/NPU/IR/NPUOps.h"
#include "NPU/Dialect/NPU/IR/NPUShapeUtils.h"
#include "NPU/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cmath>
#include <limits>
#include <optional>
#include <string>

namespace mlir::npu {
#define GEN_PASS_DEF_NPUQUANTIZE
#include "NPU/Transforms/Passes.h.inc"
} // namespace mlir::npu

using namespace mlir;

namespace {

constexpr llvm::StringLiteral kSchema = "npu-calibration/1";
constexpr const char *kConfigs[] = {
    "minmax-symmetric",      "minmax-asymmetric",  "percentile-symmetric",
    "percentile-asymmetric", "mse-symmetric",      "mse-asymmetric",
    "entropy-symmetric",     "entropy-asymmetric",
};
/// f16's smallest normal number, the floor of a weight scale.
constexpr double kMinWeightScale = 6.103515625e-05; // 2^-14

RankedTensorType tensorType(Value value) {
  return cast<RankedTensorType>(value.getType());
}

/// One activation quantizer from the file.
struct Quantizer {
  float scale = 0;
  int64_t zeroPoint = 0;
  bool isUnsigned = false;
};

/// The name a value's quantizer ops are given: the producer's ONNX name, or
/// `input<N>` for an argument, so the layer names stay readable.
std::string baseName(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return "input" + std::to_string(arg.getArgNumber());
  if (auto name = dyn_cast<NameLoc>(value.getDefiningOp()->getLoc()))
    return name.getName().str();
  return "value";
}

Location named(MLIRContext *context, const std::string &name) {
  return NameLoc::get(StringAttr::get(context, name));
}

/// `value` rounded up to the next f16 number.
double roundUpToF16(double value) {
  llvm::APFloat number(value);
  bool lost = false;
  number.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmTowardPositive,
                 &lost);
  number.convert(llvm::APFloat::IEEEdouble(),
                 llvm::APFloat::rmNearestTiesToEven, &lost);
  return number.convertToDouble();
}

class Quantization {
public:
  Quantization(ModuleOp module, func::FuncOp function, StringRef config,
               bool activations, ArrayRef<std::string> keepFloat)
      : module(module), function(function), config(config.str()),
        activations(activations), builder(module.getContext()) {
    for (const std::string &name : keepFloat)
      this->keepFloat.insert(name);
  }

  LogicalResult readFile(StringRef path);
  LogicalResult apply();

private:
  ModuleOp module;
  func::FuncOp function;
  std::string config;
  bool activations;
  /// The ONNX names of the ops the mixed precision policy keeps float.
  llvm::StringSet<> keepFloat;
  OpBuilder builder;

  SmallVector<Operation *> ops;
  llvm::DenseMap<Operation *, int64_t> indexOf;
  llvm::StringMap<Quantizer> quantizers;
  llvm::DenseMap<Value, Value> dequantized;

  std::string keyOf(Value value) const;
  bool quantizedByPolicy(Operation *op) const;
  bool keptFloat(Operation *op) const;
  LogicalResult checkEntry(const llvm::json::Object &entry);

  Value quantizeActivation(Value value, const Quantizer &q);
  FailureOr<SmallVector<float>> quantizeWeights(Operation *consumer,
                                                unsigned operand, int64_t axis);
  LogicalResult quantizeBias(Operation *consumer, unsigned operand,
                             float inputScale, ArrayRef<float> weightScales);
};

std::string Quantization::keyOf(Value value) const {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return "arg" + std::to_string(arg.getArgNumber());
  return "op:" + std::to_string(indexOf.lookup(value.getDefiningOp()));
}

/// The INT8 policy of ADR 0049: every conv2d, and every matmul whose right
/// operand is a constant (weights). A matmul of two activations stays float.
bool Quantization::quantizedByPolicy(Operation *op) const {
  if (isa<npu::Conv2DOp>(op))
    return true;
  if (auto matmul = dyn_cast<npu::MatMulOp>(op))
    return isa_and_nonnull<npu::ConstantOp>(matmul.getRhs().getDefiningOp());
  return false;
}

/// Whether the mixed precision policy (ADR 0057) keeps `op` float: its
/// location is the ONNX node name the policy file lists.
bool Quantization::keptFloat(Operation *op) const {
  auto name = dyn_cast<NameLoc>(op->getLoc());
  return name && keepFloat.contains(name.getName().strref());
}

LogicalResult Quantization::readFile(StringRef path) {
  for (Operation &op : function.getBody().front().without_terminator()) {
    indexOf[&op] = static_cast<int64_t>(ops.size());
    ops.push_back(&op);
    if (isa<npu::QuantizeOp, npu::DequantizeOp>(op))
      return op.emitOpError()
             << "is already a quantizer: npu-quantize takes a float module";
  }

  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return module.emitError() << "cannot read the calibration file '" << path
                              << "': " << buffer.getError().message();
  auto parsed = llvm::json::parse((*buffer)->getBuffer());
  if (!parsed) {
    std::string message = llvm::toString(parsed.takeError());
    return module.emitError()
           << "the calibration file '" << path << "' is not JSON: " << message;
  }
  const llvm::json::Object *root = parsed->getAsObject();
  if (!root || root->getString("schema") != std::optional<StringRef>(kSchema))
    return module.emitError()
           << "the calibration file '" << path << "' is not " << kSchema;

  const llvm::json::Object *shape = root->getObject("module");
  std::optional<int64_t> opCount =
      shape ? shape->getInteger("operations") : std::nullopt;
  std::optional<int64_t> argCount =
      shape ? shape->getInteger("arguments") : std::nullopt;
  const int64_t haveOps = static_cast<int64_t>(ops.size());
  const int64_t haveArgs = static_cast<int64_t>(function.getNumArguments());
  if (!opCount || !argCount || *opCount != haveOps || *argCount != haveArgs)
    return module.emitError()
           << "the calibration file was written for a module of "
           << (opCount ? std::to_string(*opCount) : std::string("?"))
           << " ops and "
           << (argCount ? std::to_string(*argCount) : std::string("?"))
           << " arguments, and this one has " << haveOps << " and " << haveArgs;

  const llvm::json::Array *values = root->getArray("values");
  if (!values)
    return module.emitError() << "the calibration file has no values";
  for (const llvm::json::Value &item : *values) {
    const llvm::json::Object *entry = item.getAsObject();
    if (!entry || failed(checkEntry(*entry)))
      return entry
                 ? failure()
                 : module.emitError() << "a calibration value is not an object";
  }

  // Every value the policy quantizes has a quantizer, and no other value
  // does: the file and the policy agree exactly. An op the mixed precision
  // policy keeps float still has its statistics in the file, which was
  // written for the whole INT8 policy, and every name it keeps must be an
  // op the INT8 policy quantizes.
  llvm::StringMap<bool> needed;
  llvm::StringSet<> kept;
  for (Operation *op : ops)
    if (quantizedByPolicy(op)) {
      std::string key = keyOf(op->getOperand(0));
      if (!quantizers.count(key))
        return op->emitOpError()
               << "reads the value " << key
               << ", which the calibration file has no statistics for";
      needed[key] = true;
      if (keptFloat(op))
        kept.insert(cast<NameLoc>(op->getLoc()).getName().strref());
    }
  for (const auto &entry : quantizers)
    if (!needed.count(entry.getKey()))
      return module.emitError()
             << "the calibration file names " << entry.getKey()
             << ", which the INT8 policy does not quantize";
  for (const auto &name : keepFloat)
    if (!kept.contains(name.getKey()))
      return module.emitError()
             << "keep-float names " << name.getKey()
             << ", which is not an op the INT8 policy quantizes";
  return success();
}

LogicalResult Quantization::checkEntry(const llvm::json::Object &entry) {
  std::optional<StringRef> key = entry.getString("key");
  if (!key)
    return module.emitError() << "a calibration value has no key";

  // The value the key names, and what the file says produced it.
  Value value;
  StringRef producer;
  if (key->starts_with("arg")) {
    unsigned index = 0;
    if (key->drop_front(3).getAsInteger(10, index) ||
        index >= function.getNumArguments())
      return module.emitError() << "the calibration key " << *key
                                << " names no argument of the function";
    value = function.getArgument(index);
    producer = "argument";
  } else if (key->starts_with("op:")) {
    unsigned index = 0;
    if (key->drop_front(3).getAsInteger(10, index) || index >= ops.size() ||
        ops[index]->getNumResults() != 1)
      return module.emitError() << "the calibration key " << *key
                                << " names no op result of the function";
    value = ops[index]->getResult(0);
    producer = ops[index]->getName().getStringRef();
  } else {
    return module.emitError()
           << "the calibration key " << *key << " is neither arg<N> nor op:<I>";
  }
  if (entry.getString("producer") != std::optional<StringRef>(producer))
    return module.emitError()
           << "the calibration value " << *key << " was produced by '"
           << entry.getString("producer").value_or("?")
           << "' when calibrated, and here by '" << producer << "'";

  RankedTensorType type = tensorType(value);
  const llvm::json::Array *shape = entry.getArray("shape");
  bool sameShape =
      shape && shape->size() == static_cast<size_t>(type.getRank());
  for (size_t d = 0; sameShape && d < shape->size(); ++d)
    sameShape = (*shape)[d].getAsInteger() ==
                std::optional<int64_t>(type.getDimSize(static_cast<int>(d)));
  std::string elementName;
  llvm::raw_string_ostream(elementName) << type.getElementType();
  if (!sameShape ||
      entry.getString("element_type") != std::optional<StringRef>(elementName))
    return module.emitError() << "the calibration value " << *key
                              << " has another type than " << type;

  const llvm::json::Object *all = entry.getObject("parameters");
  const llvm::json::Object *params = all ? all->getObject(config) : nullptr;
  if (!params)
    return module.emitError() << "the calibration value " << *key
                              << " has no parameters for " << config;
  std::optional<double> scale = params->getNumber("scale");
  std::optional<int64_t> zero = params->getInteger("zero_point");
  std::optional<StringRef> storage = params->getString("storage");
  if (!scale || !std::isfinite(*scale) || *scale <= 0.0 ||
      !std::isfinite(static_cast<float>(*scale)) ||
      static_cast<float>(*scale) <= 0.0f)
    return module.emitError() << "the calibration value " << *key
                              << " has a scale that is not finite and "
                                 "positive for "
                              << config;
  if (!storage || (*storage != "i8" && *storage != "ui8"))
    return module.emitError() << "the calibration value " << *key
                              << " has a storage type other than i8 or ui8";
  const bool isUnsigned = *storage == "ui8";
  const int64_t lo = isUnsigned ? 0 : -128, hi = isUnsigned ? 255 : 127;
  if (!zero || *zero < lo || *zero > hi)
    return module.emitError() << "the calibration value " << *key
                              << " has a zero point outside " << *storage;
  quantizers[*key] = {static_cast<float>(*scale), *zero, isUnsigned};
  return success();
}

Value Quantization::quantizeActivation(Value value, const Quantizer &q) {
  if (Value done = dequantized.lookup(value))
    return done;
  MLIRContext *context = module.getContext();
  if (auto arg = dyn_cast<BlockArgument>(value))
    builder.setInsertionPointToStart(arg.getOwner());
  else
    builder.setInsertionPointAfter(value.getDefiningOp());
  RankedTensorType floatType = tensorType(value);
  Type storage = q.isUnsigned
                     ? IntegerType::get(context, 8, IntegerType::Unsigned)
                     : IntegerType::get(context, 8);
  auto storageType = RankedTensorType::get(floatType.getShape(), storage);
  const std::string name = baseName(value);
  SmallVector<float> scales{q.scale};
  SmallVector<int64_t> zeros{q.zeroPoint};
  auto quantize =
      npu::QuantizeOp::create(builder, named(context, name + "/quantize"),
                              storageType, value, scales, zeros, IntegerAttr());
  auto dequantize = npu::DequantizeOp::create(
      builder, named(context, name + "/dequantize"), floatType,
      quantize.getResult(), scales, zeros, IntegerAttr());
  dequantized[value] = dequantize.getResult();
  return dequantize.getResult();
}

FailureOr<SmallVector<float>> Quantization::quantizeWeights(Operation *consumer,
                                                            unsigned operand,
                                                            int64_t axis) {
  Value weights = consumer->getOperand(operand);
  auto constant = weights.getDefiningOp<npu::ConstantOp>();
  auto dense = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                        : DenseElementsAttr();
  RankedTensorType type = tensorType(weights);
  if (!dense || !type.getElementType().isF32())
    return consumer->emitOpError()
           << "has weights that are not an f32 npu.constant; the INT8 policy "
              "quantizes constant weights only";

  ArrayRef<int64_t> shape = type.getShape();
  const int64_t channels = shape[axis];
  int64_t inner = 1;
  for (int64_t d = axis + 1; d < type.getRank(); ++d)
    inner *= shape[d];
  SmallVector<float> values(dense.getValues<float>());
  SmallVector<double> largest(channels, 0.0);
  for (size_t i = 0; i < values.size(); ++i) {
    const int64_t c = (static_cast<int64_t>(i) / inner) % channels;
    largest[c] =
        std::max(largest[c], std::fabs(static_cast<double>(values[i])));
  }
  SmallVector<float> scales;
  for (double m : largest)
    scales.push_back(
        static_cast<float>(std::max(roundUpToF16(m / 127.0), kMinWeightScale)));
  SmallVector<int8_t> q(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const int64_t c = (static_cast<int64_t>(i) / inner) % channels;
    double level = std::nearbyint(static_cast<double>(values[i]) /
                                  static_cast<double>(scales[c]));
    q[i] = static_cast<int8_t>(std::clamp(level, -127.0, 127.0));
  }

  MLIRContext *context = module.getContext();
  builder.setInsertionPoint(consumer);
  auto storageType = RankedTensorType::get(shape, IntegerType::get(context, 8));
  auto attr = DenseElementsAttr::get(storageType, ArrayRef<int8_t>(q));
  const std::string name = baseName(consumer->getResult(0));
  auto stored = npu::ConstantOp::create(
      builder, named(context, name + "/weights_i8"), storageType, attr);
  SmallVector<int64_t> zeros(channels, 0);
  auto dequantize = npu::DequantizeOp::create(
      builder, named(context, name + "/weights"), type, stored.getResult(),
      scales, zeros, builder.getI64IntegerAttr(axis));
  consumer->setOperand(operand, dequantize.getResult());
  if (constant->use_empty())
    constant->erase();
  return scales;
}

LogicalResult Quantization::quantizeBias(Operation *consumer, unsigned operand,
                                         float inputScale,
                                         ArrayRef<float> weightScales) {
  Value bias = consumer->getOperand(operand);
  auto constant = bias.getDefiningOp<npu::ConstantOp>();
  auto dense = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                        : DenseElementsAttr();
  RankedTensorType type = tensorType(bias);
  if (!dense || !type.getElementType().isF32() || type.getRank() != 1 ||
      type.getDimSize(0) != static_cast<int64_t>(weightScales.size()))
    return consumer->emitOpError()
           << "has a bias that is not an f32 npu.constant with one value per "
              "output channel";
  SmallVector<float> scales;
  SmallVector<int32_t> q;
  size_t c = 0;
  for (float b : dense.getValues<float>()) {
    const float scale = static_cast<float>(
        static_cast<double>(inputScale) * static_cast<double>(weightScales[c]));
    const double level =
        std::nearbyint(static_cast<double>(b) / static_cast<double>(scale));
    if (!(scale > 0.0f) ||
        std::fabs(level) > std::numeric_limits<int32_t>::max())
      return consumer->emitOpError()
             << "has a bias of " << b << " in channel " << c
             << ", which does not fit an i32 at scale " << scale;
    scales.push_back(scale);
    q.push_back(static_cast<int32_t>(level));
    ++c;
  }
  MLIRContext *context = module.getContext();
  builder.setInsertionPoint(consumer);
  auto storageType =
      RankedTensorType::get(type.getShape(), IntegerType::get(context, 32));
  auto attr = DenseElementsAttr::get(storageType, ArrayRef<int32_t>(q));
  const std::string name = baseName(consumer->getResult(0));
  auto stored = npu::ConstantOp::create(
      builder, named(context, name + "/bias_i32"), storageType, attr);
  SmallVector<int64_t> zeros(scales.size(), 0);
  auto dequantize = npu::DequantizeOp::create(
      builder, named(context, name + "/bias"), type, stored.getResult(), scales,
      zeros, builder.getI64IntegerAttr(0));
  consumer->setOperand(operand, dequantize.getResult());
  if (constant->use_empty())
    constant->erase();
  return success();
}

LogicalResult Quantization::apply() {
  SmallVector<Operation *> targets;
  for (Operation *op : ops)
    if (quantizedByPolicy(op) && !keptFloat(op))
      targets.push_back(op);
  for (Operation *op : targets) {
    Value input = op->getOperand(0);
    const Quantizer &q = quantizers.find(keyOf(input))->second;
    if (auto conv = dyn_cast<npu::Conv2DOp>(op)) {
      FailureOr<SmallVector<float>> scales = quantizeWeights(op, 1, 0);
      if (failed(scales))
        return failure();
      if (conv.getBias() && failed(quantizeBias(op, 2, q.scale, *scales)))
        return failure();
    } else {
      const int64_t axis = tensorType(op->getOperand(1)).getRank() - 1;
      if (failed(quantizeWeights(op, 1, axis)))
        return failure();
    }
    if (activations)
      op->setOperand(0, quantizeActivation(input, q));
  }
  return success();
}

struct NPUQuantizePass : public npu::impl::NPUQuantizeBase<NPUQuantizePass> {
  using NPUQuantizeBase::NPUQuantizeBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!llvm::is_contained(kConfigs, StringRef(config))) {
      module.emitError() << "npu-quantize needs config=<method>-<symmetry>, "
                            "one of minmax, percentile, mse or entropy and "
                            "symmetric or asymmetric, not '"
                         << config << "'";
      return signalPassFailure();
    }
    if (calibration.empty()) {
      module.emitError() << "npu-quantize needs calibration=<statistics file>";
      return signalPassFailure();
    }
    SmallVector<func::FuncOp> functions(module.getOps<func::FuncOp>());
    if (functions.size() != 1) {
      module.emitError() << "npu-quantize expects one function, the model, "
                            "and the module has "
                         << functions.size();
      return signalPassFailure();
    }
    Quantization quantization(module, functions.front(), config, activations,
                              keepFloat);
    if (failed(quantization.readFile(calibration)) ||
        failed(quantization.apply()))
      return signalPassFailure();
  }
};

} // namespace
