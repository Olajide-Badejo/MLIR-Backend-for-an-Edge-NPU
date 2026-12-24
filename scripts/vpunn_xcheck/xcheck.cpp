// SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Per layer DPU cycles from Intel's VPUNN cost model (intel/npu-nn-cost-model)
// for VPUDevice::NPU_5_0, for the cross-check of ADR 0047. Built outside this
// project's tree against a checkout of that repository (CMakeLists.txt here);
// scripts/intel_crosscheck.py writes its input and reads its output.
//
// Input, one layer per line on stdin:
//   id op dtype in_w in_h in_c out_w out_h out_c kh kw sh sw pt pb pl pr
// with op one of conv, dw, add, mul, maxpool, avgpool and dtype fp16 or int8.
// Output, one line per layer: the id, then for one tile and for three tiles
// either "cycles microseconds" or "ERR:<text>".
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vpu/performance.h"
#include "vpu_layer_cost_model.h"

using namespace VPUNN;

static Operation operationOf(const std::string &s) {
  if (s == "conv")
    return Operation::CONVOLUTION;
  if (s == "dw")
    return Operation::DW_CONVOLUTION;
  if (s == "add")
    return Operation::ELTWISE;
  if (s == "mul")
    return Operation::ELTWISE_MUL;
  if (s == "maxpool")
    return Operation::MAXPOOL;
  if (s == "avgpool")
    return Operation::AVEPOOL;
  throw std::runtime_error("unknown op " + s);
}

// The library's headers change how a stream splits words, so the line is
// split by hand.
static std::vector<std::string> words(const std::string &line) {
  std::vector<std::string> out;
  std::string current;
  for (char ch : line) {
    if (ch == ' ' || ch == '\t' || ch == '\r') {
      if (!current.empty())
        out.push_back(current);
      current.clear();
    } else {
      current.push_back(ch);
    }
  }
  if (!current.empty())
    out.push_back(current);
  return out;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: xcheck MODEL.vpunn < layers.txt\n";
    return 2;
  }
  const VPUDevice device = VPUDevice::NPU_5_0;
  VPULayerCostModel model{device, std::string(argv[1])};
  const double mhz = static_cast<double>(get_dpu_fclk(device));
  std::cout << "# dpu_fclk_mhz " << mhz << " nn_initialized "
            << model.get_cost_model().nn_initialized() << "\n";
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    const std::vector<std::string> w = words(line);
    if (w.size() != 17) {
      std::cout << "BAD " << w.size() << "\n";
      continue;
    }
    unsigned v[14];
    for (int i = 0; i < 14; ++i)
      v[i] = static_cast<unsigned>(std::stoul(w[3 + i]));
    const DataType dtype = w[2] == "int8" ? DataType::UINT8 : DataType::FLOAT16;
    std::cout << w[0];
    for (unsigned tiles : {1u, 3u}) {
      try {
        DPULayer layer(device, operationOf(w[1]),
                       {VPUTensor({v[0], v[1], v[2], 1}, dtype)},
                       {VPUTensor({v[3], v[4], v[5], 1}, dtype)}, {v[7], v[6]},
                       {v[9], v[8]}, {v[10], v[11], v[12], v[13]});
        const auto cycles = model.Layer(layer, 1u, tiles, false, false, true);
        if (Cycles::isErrorCode(cycles))
          std::cout << " ERR:" << Cycles::toErrorText(cycles);
        else
          std::cout << " " << cycles << " "
                    << static_cast<double>(cycles) / mhz;
      } catch (const std::exception &) {
        std::cout << " ERR:exception";
      }
    }
    std::cout << "\n";
  }
  return 0;
}
