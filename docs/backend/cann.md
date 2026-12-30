# `vla.cpp` on Ascend NPUs (CANN)

What running `vla.cpp` on Huawei's Ascend NPUs takes through the CANN backend.

> **Status: running on an Ascend 910_9382 die (Atlas A3) under CANN 9.0.0.**
> vla.cpp builds with `GGML_CANN=ON` and runs π0.5 and SmolVLA on the NPU, each
> checked against a CPU-only build of the same commit (see
> [Fidelity](#fidelity)). The latency, memory and power numbers are in
> [benchmark/ascend-a3.md](../benchmark/ascend-a3.md).

## What the backend gives you

- **One ggml device per die.** ggml-cann, from llama.cpp, registers every
  Ascend die the runtime sees as a ggml backend. `VLA_DEVICE` picks one by its
  index among the registered dies (a 910_9382 exposes two dies per NPU; 16 dies
  across a machine index 0-15). `VLA_DEVICE=cpu` skips them, and an index past
  the registered dies stays on the CPU instead of aborting.
- **A CPU fallback.** ggml-cann covers only a subset of the ops the archs
  build, and which ops a graph gets depends on its tensor shapes, so
  `src/backend.h` wraps the CANN backend in `fallback_backend_new`, as Hexagon
  and OpenCL already do. Rejected ops run on the CPU (16 threads, the default
  cap), and `VLA_FALLBACK_STATS=1` prints which ops went where and how much
  was copied.
- **The CANN build's own CPU run is not a fidelity reference** (see
  [Fidelity](#fidelity)), for the same reason as on Hexagon.

## Flash attention

CANN's `FLASH_ATTN_EXT` kernel accepts only F16 K/V. `fa_kv()` therefore does
*not* cast K/V to F16 for CANN, unlike Hexagon: casting the experts' F32 K/V to
F16 to satisfy the kernel measured about 3x *slower* than letting the F32 op
fall back to the CPU. Since `19ded60` SmolVLA's `attn_mlp` runs explicit
attention on the NPU instead (two matmuls, a softmax, the F32 masks), the way
π0.5's expert already did. `--flash-attn` still only fuses SmolVLA's SigLIP
tower, whose F32 K/V CANN rejects, so at the default weights it is slower than
not passing it; the full screen is in
[benchmark/ascend-a3.md](../benchmark/ascend-a3.md#fastest-configuration)
(π0.5's fastest row combines it with `--weight-dtype f16`).

## Op coverage, measured

From `vla_predict_check` at the defaults with `VLA_FALLBACK_STATS=1`, both
architectures at the two views the LIBERO client sends:

- **π0.5** (2 views, 224): every op accepted. All three graphs (vision tower,
  VLM, action expert) run entirely on the NPU; no graph splits, nothing copied
  through the fallback in steady state.
- **SmolVLA** (2 views, 512, since `19ded60`): every op accepted — with
  explicit attention in the VLM and the expert, and the SigLIP tower off the
  flash path, no op is rejected and `VLA_FALLBACK_STATS` prints nothing.
  Before `19ded60` the SigLIP tower's opt-in F32 `FLASH_ATTN_EXT`
  (`[64,15,50,1]`) fell back to the CPU (702 nodes in 351 runs, 257.9 MiB
  copied in and 78.7 MiB out per prediction).

## Weights

The NPU keeps the GEMM weights resident in BF16 by default (`matmul_weights =
BF16`), which cuts what sits in HBM roughly in half: π0.5 reserves 5.05 GiB of
the die's 64 GiB HBM, against 10.09 GiB of F32 on the CPU-only build.
`--weight-dtype bf16|f16|f32` overrides this; for π0.5 `--weight-dtype f16`
also runs measurably faster (see the benchmark report).

## What changed in `vla.cpp`

1. **Build flags.** `GGML_CANN` joined the accelerator list in
   `CMakeLists.txt` and defines `GGML_USE_CANN`.
2. **A rung in the backend ladder** ([src/backend.h](../../src/backend.h)),
   after OpenVINO: it goes through the registry because `ggml_backend_cann_init`
   is declared but not defined in a header ggml-cann installs, sets
   `VLA_DEVICE`'s die, and wraps the result in the fallback. An `is_cann` flag
   on `Backend` marks it, and the `fa_kv` note above is the only place it
   changes codegen.
3. **No arch and no scheduler changes.** The fallback wraps one backend, so
   the ~84 gallocr/compute sites across the archs stay as they were.

## Fidelity

`vla_predict_check` on the NPU at the defaults, against a CPU-only build
(`-DGGML_CANN=OFF`) of the same commit run with `--weight-dtype f32
--flash-attn 0`. The CANN build's own CPU run is not a reference. Views are
the ones the LIBERO client sends. The bar is 2.9e-3.

| Model | Views | max\|Δ\| | mean\|Δ\| | Verdict |
|---|--:|--:|--:|---|
| π0.5 | 2 | 3.2e-4 | 9.9e-6 | pass (11x margin) |
| SmolVLA | 2 | 2.0e+0 | 9.6e-3 | **FAIL**, see below |

A repeated NPU run returns the same actions bit for bit on both archs (the
harness fixes the flow-matching noise, so this is the backend, not the
sampling).

**SmolVLA fails at `19ded60`.** With explicit attention running on the NPU in
the VLM and the expert, every one of the 7 real action columns moves against
the CPU reference (per-column max 0.08 to 2.0; the first step's gripper
flips from -0.96 to +0.99); padding columns stay zero. The deviation is
deterministic and reproducible bit for bit. π0.5, whose expert already ran
this pattern, is unchanged (max delta identical to the previous commit), and
on the CPU the explicit code matches the flash code to 1.1e-3 — the deviation
is specific to the new NPU path. **Before `19ded60`**, with all of SmolVLA's
attention on the CPU fallback, the model passed at max 7.3e-4, mean 2.3e-5.

## Building

The CANN toolkit must be installed and sourced before CMake runs; 9.0.0 is
what this die was checked with, aarch64, gcc 11.4, CMake 3.22.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CANN=ON -DVLA_BUILD_TESTS=ON
cmake --build build -j
```

`VLA_BUILD_TESTS` is optional; it builds `vla_predict_check` for the fidelity
check above.

## Running

```bash
# die 13 of the 16 a 910_9382 machine exposes (npu-smi names NPU 6; its chip 1)
VLA_DEVICE=13 ./build/vla-bench --ckpt pi05-libero.gguf --images 2 --size 224 --warmup 3 --reps 20
VLA_DEVICE=13 ./build/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```

Note that `VLA_DEVICE` indexes *dies* while `npu-smi` addresses *NPUs*: die 13
of 0-15 is NPU 6, chip 1, on this machine. `VLA_DEVICE=cpu` runs the CPU
backend inside the same binary.
