add_llvm_executable(forge-triton forge-triton.cpp)
llvm_update_compile_flags(forge-triton)
target_link_libraries(forge-triton PRIVATE MLIRForge MLIRParser MLIRFuncDialect)
