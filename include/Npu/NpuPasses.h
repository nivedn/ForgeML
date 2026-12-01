#ifndef NPU_NPUPASSES_H
#define NPU_NPUPASSES_H

namespace npu {

// Registers every npu pass, so forge-opt can run them by name.
void registerNpuPasses();

// The pieces registerNpuPasses is made of, one per pass file.
void registerNpuPlanPass();
void registerNpuDoubleBufferPass();
void registerConvertForgeToNpuPass();

} // namespace npu

#endif // NPU_NPUPASSES_H
