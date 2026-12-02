// The tools log what they decide to the file named by FORGE_LOG_FILE (docs/logging.md).
// Appending, so start from nothing.
// RUN: rm -f %t.info %t.debug %t.quiet %t.fail
// RUN: env FORGE_LOG=info FORGE_LOG_FILE=%t.info FORGE_RUN_ID=lit1 forge-opt %s --forge-pipeline > /dev/null 2> /dev/null
// RUN: FileCheck %s --check-prefix=INFO --input-file=%t.info
// RUN: env FORGE_LOG=debug FORGE_LOG_FILE=%t.debug forge-opt %s --forge-pipeline > /dev/null 2> /dev/null
// RUN: FileCheck %s --check-prefix=DEBUG --input-file=%t.debug
// The default level is warn: a normal run writes nothing, so the other tests' output does not change.
// RUN: env FORGE_LOG_FILE=%t.quiet forge-opt %s --forge-pipeline > /dev/null 2> /dev/null
// RUN: not test -s %t.quiet
// A failure is logged at error, which the default level keeps: here a tile that cannot fit.
// RUN: env FORGE_LOG_FILE=%t.fail not forge-opt %s --forge-tile=budget=1 > /dev/null 2> /dev/null
// RUN: FileCheck %s --check-prefix=FAIL --input-file=%t.fail

// INFO: INFO  run=lit1 pid={{[0-9]+}} forge-opt: start argv={{.*}}--forge-pipeline
// INFO: INFO  run=lit1 pid={{[0-9]+}} pass: forge-fuse on @main ok ops=7->5 seconds={{[0-9.]+}}
// INFO: INFO  run=lit1 pid={{[0-9]+}} tile: forge.linear M=4 N=3 K=2 -> tile=
// INFO: INFO  run=lit1 pid={{[0-9]+}} memory-plan: @main buffers=1 arena=
// INFO: INFO  run=lit1 pid={{[0-9]+}} forge-opt: done ok

// Debug adds why things happened, here each fusion.
// DEBUG: DEBUG run={{[0-9a-f]+}} pid={{[0-9]+}} fuse: matmul + add -> linear
// DEBUG: DEBUG run={{[0-9a-f]+}} pid={{[0-9]+}} fuse: linear + relu -> linear {relu}

// FAIL: ERROR run={{[0-9a-f]+}} pid={{[0-9]+}} tile: forge.matmul M=4 N=3 K=2 has no tile
// FAIL: ERROR run={{[0-9a-f]+}} pid={{[0-9]+}} pass: forge-tile on @main FAILED seconds={{0\.[0-9]+}}

func.func @main(%x: tensor<4x2xf32>) -> tensor<4x3xf32> {
  %w = forge.const dense<1.0> : tensor<2x3xf32>
  %b = forge.const dense<0.5> : tensor<3xf32>
  %m = forge.matmul %x, %w : (tensor<4x2xf32>, tensor<2x3xf32>) -> tensor<4x3xf32>
  %s = forge.add %m, %b : (tensor<4x3xf32>, tensor<3xf32>) -> tensor<4x3xf32>
  %r = forge.relu %s : tensor<4x3xf32>
  return %r : tensor<4x3xf32>
}
