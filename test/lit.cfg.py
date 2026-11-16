import os

import lit.formats

config.name = "Forge"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir"]
config.excludes = ["Inputs"]

config.test_source_root = os.path.dirname(__file__)
repo_root = os.path.dirname(config.test_source_root)
config.test_exec_root = os.path.join(repo_root, "build", "test")

# forge-opt from our build, FileCheck and `not` from Homebrew LLVM
llvm_bin = os.path.join(os.environ.get("LLVM_PREFIX", "/opt/homebrew/opt/llvm"), "bin")
config.environment["PATH"] = os.pathsep.join(
    [os.path.join(repo_root, "build", "bin"), llvm_bin, config.environment["PATH"]]
)
