add_llvm_executable(forge-opt forge-opt.cpp)
llvm_update_compile_flags(forge-opt)
target_link_libraries(forge-opt PRIVATE MLIRForge MLIRNpu MLIRFuncDialect MLIROptLib)
