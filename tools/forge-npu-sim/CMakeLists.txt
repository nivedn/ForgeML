add_llvm_executable(forge-npu-sim forge-npu-sim.cpp)
llvm_update_compile_flags(forge-npu-sim)
target_link_libraries(forge-npu-sim PRIVATE MLIRNpu npusim MLIRParser MLIRFuncDialect
  MLIRArithDialect MLIRMemRefDialect)
