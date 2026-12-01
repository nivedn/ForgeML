#ifndef NPU_NPUCONFIG_H
#define NPU_NPUCONFIG_H

#include <cstdint>

// The machine of docs/npu-design.md. python/tests/npu_reference.py has the same numbers, and a
// test compares the two.
namespace npu {

constexpr int64_t kSramBytes = 3 * 1024 * 1024; // the scratchpad
constexpr int64_t kAlign = 64;                  // every buffer starts on and fills whole units of this
constexpr int64_t kElementBytes = 4;            // f32, the only type of v1
constexpr unsigned kSramSpace = 1;              // memref memory space of the SRAM; 0 is DDR

// Attribute of an op that takes time: the forge op it was lowered from ("forge.linear#1"), which
// forge-npu-sim sums the counters by.
constexpr const char *kOriginAttr = "npu.origin";

// The tile limits for this machine (docs/npu-design.md, D5): 1 MiB of staged slices and 1 MiB of
// accumulator, which is held twice, fill the 3 MiB; tiles are at least one 32 x 32 block.
constexpr int64_t kStagedBudget = 1024 * 1024;
constexpr int64_t kAccBudget = 1024 * 1024;
constexpr int64_t kMatrixUnit = 32;

constexpr int64_t alignUp(int64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

} // namespace npu

#endif // NPU_NPUCONFIG_H
