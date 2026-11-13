# C++/MLIR toolchain (macOS)

How the ForgeML C++ side is built, and the evidence that it works. Verified on 2026-10-13 (schedule task T07). Later tasks (T09 onward) reuse the build recipe below.

## Versions in use

| Component | Version | Notes |
|---|---|---|
| macOS | 26.7.1, arm64 | |
| Compiler | Apple clang 21.0.0 (clang-2100.3.34.2) | `/usr/bin/c++`. This is the compiler CMake picks, and it is the one we want. |
| CMake | 4.4.4 | |
| Ninja | 1.13.2 | |
| ccache | 4.14.1 | `max_size` set to 10 GB |
| LLVM + MLIR | Homebrew LLVM 23.1.3 (cellar `23.1.3_1`) | At `/opt/homebrew/opt/llvm` (keg-only, see below) |

## Install

```bash
brew install cmake ninja ccache llvm
```

## Shell setup

Two lines in `~/.zshrc`:

```bash
export LLVM_PREFIX="$(brew --prefix llvm)"
export PATH="$PATH:$LLVM_PREFIX/bin"
```

`llvm` is keg-only, so Homebrew does not put it on your PATH. Append it, never prepend. If Homebrew's `bin` came first, `clang` would resolve to Homebrew's clang everywhere, and mixing two compilers is a classic source of confusing link errors. Appended, you get `mlir-opt`, `mlir-tblgen` and `FileCheck` while `clang` stays Apple's.

## Build recipe

This is the configure command the ForgeML build will use. It is the one that was proven against the smoke test below.

```bash
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
```

```bash
cmake --build build
```

A project's `CMakeLists.txt` needs `find_package(MLIR REQUIRED CONFIG)`, then extends `CMAKE_MODULE_PATH` with `${MLIR_CMAKE_DIR}` and `${LLVM_CMAKE_DIR}` before it includes `TableGen`, `AddLLVM`, `AddMLIR` and `HandleLLVMOptions`. The smoke test shows the full pattern. The `build/` directory must be in `.gitignore` once T09 creates one.

## What was verified

| Check | Result |
|---|---|
| `cmake`, `ninja`, `ccache` run | 4.4.4, 1.13.2, 4.14.1 |
| `mlir-opt --version`, `mlir-tblgen --version`, `llvm-config --version` | all Homebrew LLVM 23.1.3 |
| `$LLVM_PREFIX/lib/cmake/mlir/MLIRConfig.cmake` exists | yes |
| `mlir-opt --canonicalize test.mlir` | folds `arith.addi %a, 0` away, leaving one `arith.addi %arg0, %arg1` |
| `mlir-tblgen -gen-op-decls -I "$LLVM_PREFIX/include" check.td` | generates the `check::NopOp` declaration, so MLIR's `.td` files resolve |
| `find_package(MLIR)` configure, compile and link | configures in about 3 s; `./build/check` prints `MLIR context up, arith dialect loaded` |
| ccache | after a clean, rebuilds are direct cache hits (3 of 3 across terminal and headless runs). One early rebuild missed for a reason that was not pinned down; if you ever see repeated misses on unchanged code, run `ccache -s -v` and investigate. |

## What the Homebrew build does and does not include

Present (seen in use): `mlir-opt`, `mlir-tblgen`, `llvm-config`, `FileCheck`, `split-file`, the MLIR CMake config, and static MLIR libraries (`libMLIR*.a`).

Not present:

- **`llvm-lit`.** The bottle installs `FileCheck` but not lit. When T13 (lit tests) starts, install it as a Python dev dependency (`uv add --dev lit`) and point the lit config at `$LLVM_PREFIX/bin/FileCheck`.
- **MLIR Python bindings.** The formula does not enable them. They would need a from-source LLVM build, which is Phase 3 and not planned before that.

Build settings from the formula that matter to our code: LLVM is built with RTTI on and exceptions off. `HandleLLVMOptions` applies the matching flags, so C++ in this repo should not use exceptions. Confirm with `ninja -C build -v` once the real project builds.

## Things to know

- **Assertions are off.** `mlir-opt --version` reports "Optimized build" with no "with assertions". MLIR's internal assertions will not fire, so malformed IR can crash with less helpful messages than an assertions-enabled build. Rely on our own verifiers (T12) and `mlir-opt`'s verification.
- **`brew upgrade llvm` changes headers and libraries.** The `opt/llvm` link follows the new version and everything must be rebuilt. Consider `brew pin llvm` for the duration of the project, and do a deliberate upgrade between milestones if you want one.
- **Harmless warnings you will see:**
  - `CMake Warning (policy) ... CMP0219` from LLVM's own `HandleLLVMOptions.cmake` under CMake 4.x. It is not in our code, and CMake's message suggests `-Wno-policy` if the noise bothers you.
  - `ld: warning: ignoring duplicate libraries: libMLIRIR.a` from the smoke test linking `MLIRIR` and a dialect library that also depends on it. LLVM's CMake helpers (`add_llvm_executable`, `add_mlir_dialect_library`) are expected to avoid this in the real project, and it is harmless either way.

## If it breaks

| Symptom | Likely cause |
|---|---|
| `Could not find a package configuration file provided by "MLIR"` | `MLIR_DIR` or `LLVM_DIR` is wrong or unset. Check the paths exist. |
| `Unknown CMake command "add_mlir_library"` or `AddMLIR` not found | `CMAKE_MODULE_PATH` was not extended with `MLIR_CMAKE_DIR` before the `include()` lines. |
| Link errors mentioning `std::` or libc++ symbols | Two compilers are mixed. `which clang` should be `/usr/bin/clang`. |
| `mlir-opt: command not found` | The `PATH` line is not loaded. Open a new terminal. |

## Smoke test

A scratch project outside the repo (it lives in `~/mlir-check`). Recreate it to re-verify the toolchain after an upgrade.

`test.mlir`:

```mlir
func.func @add(%a: i32, %b: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %x = arith.addi %a, %c0 : i32
  %y = arith.addi %x, %b : i32
  return %y : i32
}
```

`check.td`:

```tablegen
include "mlir/IR/OpBase.td"
def Check_Dialect : Dialect { let name = "check"; let cppNamespace = "::check"; }
def Check_NopOp : Op<Check_Dialect, "nop", []> {}
```

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(MlirCheck LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
find_package(MLIR REQUIRED CONFIG)
message(STATUS "MLIR_DIR = ${MLIR_DIR}  LLVM version = ${LLVM_PACKAGE_VERSION}")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})
add_executable(check main.cpp)
target_link_libraries(check PRIVATE MLIRIR MLIRArithDialect)
```

`main.cpp`:

```cpp
#include "mlir/IR/MLIRContext.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/Support/raw_ostream.h"

int main() {
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::arith::ArithDialect>();
  llvm::outs() << "MLIR context up, arith dialect loaded\n";
}
```

Then run `mlir-opt --canonicalize test.mlir`, `mlir-tblgen -gen-op-decls -I "$LLVM_PREFIX/include" check.td`, and the two `cmake` commands from the build recipe followed by `./build/check`.
