add_llvm_executable(forge-bench forge-bench.cpp)
llvm_update_compile_flags(forge-bench)
# Shared libraries only. Homebrew's LLVM and MLIR are shared; linking any static copy next to
# the dylib gives two of every dialect and two of every analysis key, and the program crashes in
# the type uniquer or the pass manager. MLIRExecutionEngineShared is the engine as its own dylib
# (what mlir-runner links).
mlir_target_link_libraries(forge-bench PRIVATE MLIRParser MLIRLLVMDialect
  MLIRBuiltinToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation)
target_link_libraries(forge-bench PRIVATE MLIRExecutionEngineShared LLVM)
