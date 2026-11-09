# Changelog

Notable changes to vla.cpp. Format loosely follows [Keep a Changelog](https://keepachangelog.com).

## [Unreleased]

### Added

- **Real-Time Chunking** for the flow-matching heads: SmolVLA, π0, π0.5, GR00T N1.5 / N1.6 / N1.7, VLA-JEPA, MolmoAct2 and Evo1.
  A request can carry the unexecuted rows of the previous chunk (`vla::Inputs::rtc`, `vla_predict_rtc`,
  `PredictRequest.rtc`, `Model.predict(..., rtc=...)`); each Euler step then pulls the new chunk toward
  them as LeRobot's `RTCProcessor` does (prefix schedules LINEAR / EXP / ONES / ZEROS, clipped guidance
  weight), as three elementwise ops in the cached graph. A model that never gets a previous chunk computes
  exactly what it did before. Once it has, requests without one run the guided graph with zero guidance:
  bit-identical on CPU and CUDA, within 1e-7 on Hexagon and 4e-4 on OpenVINO GPU, which round or compile
  that graph on their own. `src/rtc.{h,cpp}`, `tests/test_rtc.cpp`.
- **New model: MolmoAct2** (`allenai/MolmoAct2-LIBERO`: SigLIP-so400m at 378 px with 2x2 attention
  pooling, a 36-layer Qwen3-style LM, and a 36-block flow-matching expert that cross-attends to each LM
  layer's keys and values; 10 Euler steps). `src/models/molmoact2.cpp` follows the checkpoint's
  `modeling_molmoact2.py` (`predict_action`, continuous actions); `Qwen3LM::block` can now hand back a
  layer's K/V. `scripts/convert_molmoact2_to_gguf.py` streams the 22 GB fp32 checkpoint into a 9.6 GB
  bf16 GGUF with one norm tag's statistics baked in. The robot state is part of the prompt, so the client
  builds it (`eval/client/molmoact2_prompt.py`): preset `molmoact2`, `scripts/tokenize_prompt.py --arch
  molmoact2` for `vla-cli --text`, and `eval/run_libero.sh -m molmoact2`. On the checkpoint's sample,
  f32 weights match the reference run with bf16-rounded weights to
  7.7e-6 on the action chunk; the bf16 weights are 1.7e-3 (CPU), 1.4e-3 (CUDA, RTX 3060, 446 ms) and 5.6e-4
  (Metal, M4, 1.9 s) from the fp32 reference. Fastest flags: `--weight-dtype f16 --flash-attn`, 328 ms on the
  RTX 3060 at 9.2e-4 (`--weight-dtype f16` alone: 381 ms, 5.2e-4). GGUF: `vrfai/molmoact2-libero-gguf`. A LIBERO
  smoke run (task 0 of each suite, 3 episodes each, 10-action chunks) succeeds 12/12; no full sweep yet.
- **New model: Cosmos3 Policy** (`lerobot/Cosmos3-Edge-Policy-LIBERO`, a world-action model: a 28-layer
  Mixture-of-Transformers denoises 4 latent video frames and a 16-step action chunk together, 30 UniPC
  steps). `src/models/cosmos3_policy.cpp` follows lerobot's `policies/cosmos3`: the Wan2.2 VAE encoder and the
  two-stream backbone as ggml graphs, the UniPC solver on the host, the canvas, the prompt (JSON caption, chat
  template, byte-level BPE from the GGUF) and the rot6d decode for `vla-cli --text ... --libero`.
  `scripts/convert_cosmos3_policy_to_gguf.py` converts the checkpoint. Agrees with lerobot's policy in bf16 to
  2e-3 to 2e-2 on the action chunk; the client preset `cosmos3_policy` and `eval/run_libero.sh -m cosmos3_policy`
  serve it. CPU and CUDA only.
- **Models compiled by ggml-compiler.** A GGUF written by `ggml-compiler
  compile` that carries a `vla` serving manifest loads as the `compiled` arch
  and serves through `vla-server`, `vla-cli`, `vla-bench` and `libvla` with no
  model-specific code: the manifest names each program input's role (camera,
  instruction, state, noise) and preprocessing, and the actions output with its
  statistics. ggml-compiler's runtime is built in-tree against vla.cpp's own
  ggml (`VLA_COMPILED`, default ON), so compiled models run on every backend
  vla.cpp builds. First version: fixed shapes, one entry point, token ids from
  the client. [docs/COMPILED.md](docs/COMPILED.md).
- **Hexagon NPU on the Qualcomm Dragonwing IQ-10 (Linux).**
  `scripts/build_linux_hexagon.sh` cross-builds vla.cpp with `GGML_HEXAGON=ON`
  in Qualcomm's toolchain container, `vla-server` included. On the IQ-10 (v81,
  llama.cpp `b11223`) SmolVLA, π0, π0.5, Evo-1, GR00T N1.5 / N1.6 / N1.7,
  VLA-JEPA, VLA-Adapter, OpenVLA-OFT, Octo-Small and TurboVLA run within 2.9e-3
  of the CPU build on fixed inputs and serve through `eval/client`. These run
  on the CPU: concats the NPU refuses on buffers above 4 GB of DSP address
  space; copies that read a weight (also answered `NO_SUPPORT`; VLA-Adapter);
  matmuls of a 2D weight against a batch, which it computes wrong; and repeats,
  which can read stale cache lines, or are answered `NO_SUPPORT` when they read
  a weight (TurboVLA). GR00T N1.7's LM leaves flash attention (F16 scores on the
  HMX) unless `--flash-attn` is given. Three matmuls that the HMX does not take move onto it: SigLIP's
  4304-wide MLP is zero-padded to 4320 at load, π0.5's SigLIP takes flash
  attention, and Evo-1's LM attention takes F16 K/V. GR00T N1.5, N1.6, π0.5 and
  Evo-1 run 27-40% faster, within the bar on fixed inputs. π0.5's VLM and action
  expert take flash attention too, and the experts' KV concats run as row copies
  that stay on the NPU (π0, π0.5, SmolVLA). VLA-Adapter's and OpenVLA-OFT's
  DINOv2 + SigLIP towers take the same padding and flash attention, `linear()`
  multiplies a batch of activations as one matrix of rows, and large transposing
  copies run on the CPU: OpenVLA-OFT, VLA-Adapter and TurboVLA run 51-57%
  faster, Evo-1 and SmolVLA 8-10%. VLA-JEPA's LM leaves flash attention unless
  `--flash-attn` is given, which brings it within the bar on a served LIBERO
  observation at 13% more latency. VLA-Adapter's LM and action head and Octo's
  block transformer pad their softmax rows to a multiple of 32, and
  VLA-Adapter's and OpenVLA-OFT's DINOv2 build GELU (erf) from ops the NPU runs:
  VLA-Adapter 17% faster, Octo 4%. ACT runs within 6.1e-4 of the CPU F32
  reference (1.0e-3 served): pads that read a weight, also answered
  `NO_SUPPORT`, run on the CPU, and its ResNet's im2col matrices are
  zero-padded to a multiple of 32 so the convs' matmuls take the HMX (152.9 ms,
  170.8 ms on the CPU). Explicit attention takes F16 K/V with its head dim and
  keys zero-padded to a multiple of 32, the padding masked out, so both matmuls
  run on the HMX: OpenVLA-OFT's LM, Octo's block transformer, Evo-1's DiT
  cross-attention and GR00T's DiT (OpenVLA-OFT 35% faster, Evo-1 29%, Octo
  29%, GR00T N1.5 11%); VLA-Adapter's LM only for V. Fidelity is measured
  against a CPU-only build of the same commit. GR00T N1.6 keeps its SigLIP2
  tower in F32 weights and its first three blocks' matmuls on the CPU, which
  brings it within the bar on a served LIBERO observation (8.9e-4, 7% slower);
  GR00T N1.5 stays above it there, as the CPU is at F16. See
  `docs/backend/hexagon.md` for the build, the skel install and the numbers.
- **Q8_0 files for the Hexagon NPU.** `scripts/quantize_gguf.py` gains
  `--pad-m32` (zero-pads FFN widths that are not a multiple of 32, which the HMX
  needs for a packed weight), `--dit` (also packs the DiT's weight matrices
  except adaLN and the time embedding) and `--keep-float REGEX` (leaves the
  matching weights float). `docs/benchmark/qualcomm-iq10.md` reports latency,
  memory and fidelity on the IQ-10 for each Q8_0 configuration of the 13 models,
  checked on fixed inputs and five served observations, and the configuration
  per model that passes all checks: π0, π0.5, Octo-Small, ACT, TurboVLA and
  Evo-1 have one; the other seven stay at F16.
  `scripts/quantize_gguf.py --type-for REGEX=TYPE` packs matching weights as
  another type, so one file can mix Q8_0, Q4_0 and float weights. On the IQ-10,
  π0's Q8_0 configuration with 123 weights moved to Q4_0 passes all checks with
  23% less system RAM than that configuration, under half of F16's; Octo-Small
  and TurboVLA have no weight group that does.
- **ROCm/HIP backend for VLA inference.** `-DGGML_HIP=ON` selects ggml's HIP
  backend without compiling vla.cpp's CUDA-only kernels. On Linux `gfx1200`
  (Radeon RX 9060 XT) with ROCm 7.14 and llama.cpp `b11223`, every arch except
  BitVLA (int2, CUDA only) runs and is benchmarked in
  `docs/benchmark/rx-9060-xt.md`, and all but OpenVLA-OFT were checked against
  the CPU build on fixed inputs; SmolVLA and π0.5 were also checked on
  `gfx1151`. SmolVLA takes the same F32 LM weights and F16
  cross-attention K/V on HIP as on CUDA. See `docs/backend/rocm.md` for the
  measured numerical differences, build commands and current limits.
- **New model: ACT** (LeRobot `policies/act`). `scripts/convert_act_to_gguf.py`
  converts a LeRobot `pretrained_model` directory, folding the ResNet's frozen
  batch norms and dropping the training-only VAE encoder. No language input, so
  `vla-server` and `vla-cli` accept requests without tokens for it. The ResNet
  runs at the cameras' own size, all views in one batch; on CUDA (Turing and
  newer) it is ggml's direct convolution on F16 kernels, unless
  `--weight-dtype f32` is given. `vla-bench --height` and `VLA_IMG_H` in
  `vla_predict_check` give non-square inputs.
- **FoldQuant W8A8 / W4A4 inference** for GR00T N1.5 / N1.6 / N1.7 and π0.5. A
  FoldQuant GGUF carries the language backbone and the action
  module as INT8 or INT4 codes with per-row scales in a block-Hadamard,
  SmoothQuant-folded frame; activations are quantized per token and the
  projections run as integer GEMMs (`src/kernels/foldquant/` on CUDA,
  `src/sycl/vla_sycl_foldquant.cpp` on SYCL with oneDNN's int8 matmul, both
  bit-identical to the reference in `src/foldquant_ref.cpp` that the CPU runs;
  OpenVINO ops on the OpenVINO CPU and GPU plugins with INT8/INT4 weight
  constants). On every other backend
  (Metal, Hexagon, OpenCL, the OpenVINO NPU) the sites are read back as
  float weights with FoldQuant's rounding and run the stock float path;
  `VLA_FQ_DEQUANT=1` does the same on CUDA or CPU. The format and arithmetic are
  in `docs/QUANTIZATION.md`.
- `scripts/convert_quantized_model_to_gguf.py` converts a FoldQuantVLA quantized
  model (its quantized checkpoint or its earlier fake-quant state) to a FoldQuant
  GGUF with no calibration and nothing re-rounded; `--check-onnx` byte-compares
  every site against the TensorRT plugin graphs. The family converters expose
  `convert(ckpt, out, writer_factory=...)` for it.
- **Every OpenVINO arch on the Intel NPU.** On the NPU, NPUW is off for
  vla.cpp's graphs and RMSNorm can no longer overflow f16; on every plugin,
  `ggml_conv_2d`'s 2D im2col chain folds into one Convolution.
  `GGML_OPENVINO_NPU_PROPS` passes NPU compile properties such as
  `NPU_TURBO=YES`, and `vla-bench --gap-ms` idles between timed calls to show the
  NPU's clock drop. On a Core Ultra X7 358H all eleven OpenVINO archs now compile
  and run on the AI Boost NPU, where six failed before, and SmolVLA goes from
  1,679 to 165 ms. Per-arch error is in `docs/backend/ov.md`; π0 is still wrong
  on the NPU.
- **Fused graphs on SYCL.** SmolVLA, VLA-Adapter and GR00T N1.5 / N1.6 run as
  fused nodes by default, Evo-1 with `--act-dtype bf16` (now also on SYCL), and
  GR00T N1.7 behind `VLA_GR00T_N17_FUSE=1`. Flash attention on oneDNN's SDPA is
  the SYCL default for SmolVLA, Evo-1, π0, π0.5 and TurboVLA, and TurboVLA keeps
  F16 weights there. On an Arc B390 that takes SmolVLA from 228 to 62 ms,
  VLA-Adapter from 145 to 63 ms, GR00T N1.5 and N1.6 by 1.5-1.7x and TurboVLA by
  1.8x; Evo-1 runs in 144 ms with bf16 activations. The fused graphs move actions
  1.45-2.8x further from the CPU at F32 than the per-op graph; each has an off
  switch (`docs/backend/sycl.md`). `VLA_SMOLVLA_NPU_VISION` is a prototype that
  encodes SmolVLA's last view on the NPU while the GPU does the rest.
- **π0 and π0.5 kernels on SYCL**: BF16 activations, flash attention on
  oneDNN's SDPA, fused elementwise nodes, and opt-in W8A8 / W4 GEMMs for π0.5
  (`VLA_PI05_W8A8`, `VLA_PI05_W4`). On an Arc B390, π0 goes from 368 to 270 ms
  and π0.5 from 370 to 276 ms, or 165 ms with `--act-dtype bf16`.
- **Faster π0.5 FoldQuant on Intel GPUs** with `-DVLA_SYCL_TLA_DIR=<sycl-tla>`:
  INT4 x INT4 DPAS GEMMs for the W4A4 sites, flash attention over the cached
  prefix K/V with q/k/v + RoPE fused, and the expert's adaRMS folded into the
  activation nodes. On an Arc B390, W4A4 runs in 92 ms against 263 ms for bf16
  (2 views, 48 tokens). See `docs/backend/sycl.md`.
- `vla_encode_images` (C API and Python) runs only the vision tower, so its
  output can go into `precomputed_img_emb` later or on another device (π0.5).
  `vla-server --warmup N` runs N dummy predicts before binding (default 1).
- `scripts/foldquant_fake_export.py` (uncalibrated file for bring-up),
  `scripts/inspect_gguf_quant.py` (contract check) and `scripts/foldquant_ref.py`
  (numpy reference).
- **Asynchronous serving.** `vla-server` is now a ZeroMQ ROUTER with prediction
  on its own thread, so it keeps receiving while the model runs and a DEALER
  client can keep requests in flight; REQ clients are unchanged. `--queue latest`
  (default) keeps one pending request per client and answers a superseded one
  with `error="superseded"`; `--queue fifo` serves every request in order.
  Replies report `latency_ms_queue`. The lerobot fork's `lerobot-vla-cpp
  --mode=async` drives it with a timestep-aligned action queue.

### Changed

- **llama.cpp `v1.0.0`** (was `b11223`). On the Arduino VENTUNO Q's Hexagon NPU
  (v75, 4 threads) SmolVLA goes from 919 to 724 ms, ACT from 254 to 226 ms,
  Octo-Small from 169 to 142 ms, TurboVLA from 542 to 225 ms and Evo-1 from 4.56
  to 3.31 s, each within 2.9e-3 of the CPU build. The NPU now computes GELU as
  the tanh form, so `vla::gelu()` and its fallback rule are gone; it runs
  `GELU_ERF`, ACT's `POOL_2D` and TurboVLA's softmax and flash attention, which
  went to the CPU before; and its op fusion is exact, so vla.cpp leaves it on.
  The OpenVINO patch drops six fixes upstream now has (both GELU modes, the Intel
  OpenCL platform, the RESHAPE `op_case` guard, the IMROPE bound and the 2D im2col
  fold, with its `GGML_OPENVINO_FUSE_CONV2D` switch). ggml now lists every
  OpenVINO device, so `backend_init` opens the one `GGML_OPENVINO_DEVICE` selects,
  and a device OpenVINO does not list stops the process with the list instead of
  falling back to the CPU plugin. ggml-cuda's `rms_norm` now sums float4s on
  aligned rows, so the fused CUDA RMSNorm kernels follow it and stay
  bit-identical to ggml. Hexagon builds need toolchain image v0.8 (Hexagon tools
  21, SDK 6.7 on Windows).
- **Faster OpenVINO dispatch.** The naive path checks a graph fingerprint before
  its compile cache, π0.5 opts out of the accuracy hint, and π0.5 pads its prompt
  to 16-token buckets, so a LIBERO run no longer compiles one model per prompt
  length until the GPU runs out of memory. Every arch on the Arc B390's GPU
  plugin got 1.3-2.6x faster; π0.5 went from 586 to 225 ms.
- **Faster CUDA inference with the same output.** At the default precision,
  every arch except ACT runs fused CUDA nodes, BF16 GEMMs on the fastest
  cuBLASLt algorithm that matches ggml's call (`gemm_exact`) and fused
  attention (`attn_exact`). The actions are bit-identical to the plain ggml
  graph, so success rates at the defaults carry over. BitVLA's ternary GEMM
  moves to tensor cores. On a Jetson AGX Orin, mean latency drops 23-40% for
  every arch except Octo-Small, which is host-bound (BitVLA 134 -> 80 ms,
  GR00T N1.7 134 -> 94 ms, π0 350 -> 269 ms), for 0-207 MiB more device memory.
  `VLA_FUSED_OPS=0` runs the old path; `tests/test_fused_cuda_ops.cpp` checks
  each node against the ggml chain it replaces. See
  `docs/backend/cuda-exact.md`.
- **Faster FoldQuant checkpoints on CUDA, same output.** The fused path also
  covers π0.5 and the GR00T models around their integer sites, and the act
  node absorbs the gate or norm before it (`glu_act`, `norm_act`). On the Jetson
  AGX Orin the calibrated LIBERO W4A4 files run 30-35% faster than on
  `1012c05` (GR00T N1.7 84 -> 56 ms, π0.5 216 -> 143 ms), with the same action
  bits.

## [0.4.0] - 2026-09-30

### Added

- **New models: Octo-Small and TurboVLA**, both with LIBERO checkpoints
  ([octo](https://hf.co/vrfai/octo-small-libero-gguf),
  [turbovla](https://hf.co/vrfai/turbovla-libero-gguf)). vla.cpp now runs 13
  architectures.
- **OpenVINO backend** (`-DGGML_OPENVINO=ON`) for Intel CPUs, iGPUs and NPUs.
  Every arch except BitVLA runs on it within 1e-3 of an F32 CPU reference on the
  OpenVINO CPU plugin; 3.0x to 9.6x the native CPU backend on an Arc B390 iGPU.
  See `docs/backend/ov.md`.
- **Snapdragon X on Windows on Arm**: Hexagon NPU (`-DGGML_HEXAGON=ON`) and
  Adreno GPU (`-DGGML_OPENCL=ON`), with unsupported ops falling back to the CPU.
  See `docs/backend/hexagon-windows.md`.
- **Portable release tarballs** for Linux x86-64 (CPU, CUDA 12.8, CUDA 13.4),
  Linux aarch64 (CPU, CUDA 13.4 for Orin, Thor and DGX Spark) and macOS Metal,
  plus `cmake --install` rules and a self-contained Python wheel.
- **Tokenizer in the GGUF**: `vla-cli --text` builds each arch's real prompt
  and tokenizes in-process for Octo, π0, π0.5 and OpenVLA-OFT, with no Python.
- `-hf` picks files and tags within a repo (`user/repo:Q8_0`), `--num-steps`
  sets the flow-matching step count, and `--weight-dtype f16` is 2.5-3.5x faster
  than BF16 on CPUs without BF16 matmul.
- GR00T N1.7 checkpoints trained with relative actions.
- Per-device latency and memory reports in `docs/benchmark/`, and a real-robot
  rollout guide in the README.

### Changed

- **Faster predict**: 6-18% lower latency on an RTX 5090 for every arch except
  BitVLA, with byte-identical actions.
- llama.cpp `b11223`, SentencePiece `v0.2.1`, OpenVINO 2026.4.
- The Docker image covers sm_75 to sm_120 instead of sm_89 only.
- The x86 CUDA 12.8 tarball is renamed `linux-x86_64-cuda-12.8`, and the macOS
  tarball ships `vla-cli` and `vla-bench` only.
- `VLA_OCTO` is renamed `VLA_SPM`; the old name still works with a warning.
- The command line now overrides a `--config` file, and a missing file or a bad
  value in it is an error.

### Fixed

- **Numerics now match each model's reference** for π0, SmolVLA, GR00T N1.7,
  VLA-JEPA, Evo-1 and BitVLA, and the eval client
  normalizes VLA-Adapter and GR00T state like the reference. On 100 paired
  LIBERO-Object episodes π0 goes from 83 to 90 successes, SmolVLA from 90 to 92
  and GR00T N1.7 from 97 to 99 (none statistically significant).
- `vla-server` and `vlm-server` return an error on a bad request instead of
  crashing, and malformed GGUF metadata is rejected at load.
- BitVLA on CUDA: wrong actions from BF16/F16/Q8_0 weights, ignored
  `VLA_DEVICE`, and kernel races.
- The C API and Python bindings are safe to call from several threads.
- Quantized SmolVLA, TurboVLA and Evo-1 files failed to load.

## [0.3.0] - 2026-08-14

Every architecture is byte-identical to 0.2.0 at matching settings.
`libero_object`, 100 episodes per model, on one RTX 3090:

| Model | SR | Latency, fastest | Fastest flags |
|---|---:|---:|---|
| `bitvla` | 99/100 | 48.0 ms | `--weight-dtype bf16` |
| `gr00t_n1_5` | 99/100 | 67.9 ms | *(none)* |
| `gr00t_n1_7` | 98/100 | 55.4 ms | *(none)* |
| `openvla_oft` | 97/100 | 219.5 ms | *(none)* |
| `pi05` | 96/100 | 112.3 ms | *(none)* |
| `vla_adapter` | 96/100 | 69.7 ms | *(none)* |
| `evo1` | 91/100 | 114.1 ms | `--act-dtype bf16 --flash-attn` |
| `smolvla` | 90/100 | 50.5 ms | `--flash-attn --mm-prec default` |
| `gr00t_n1_6` | 84/100 | 55.5 ms | *(none)* |
| `pi0` | 81/100 | 94.1 ms | `--act-dtype bf16 --flash-attn` |
| `vla_jepa` | not evaluated | 44.0 ms | *(none)* |

SR is measured at each model's defaults, so it does not carry over to the four
rows whose fastest flags change numerics. Full detail in `refactor-report.md`.

### Added
- Model code split into three levels: `src/layers/` (stateless graph fragments), `src/modules/` (weights plus the graph consuming them), `src/models/` (config, composition, `predict`).
- `vla::WeightLoader`: declares weights by name, reports a miss once, allocates and uploads in one call. Replaces the `mk`/`mk_mm`/`mk_f32` lambdas and `ok &= a&&b&&c` chain each of the eleven architectures carried.
- `vla-server` flags `--weight-dtype f32|bf16`, `--act-dtype f32|bf16`, `--flash-attn [0|1]`, `--mm-prec default|f32`, also readable from a `"runtime"` object in the `--config` JSON.
- `eval/refactor_verify.sh`: diffs every architecture's action chunk at two precisions against a reference run, with `BENCH=N` for per-config `predict()` timing.

### Changed
- GR00T N1.5/N1.6/N1.7 and VLA-JEPA default to BF16 weights. `--weight-dtype f32` restores the old default of v0.2.0, bit-identically.
- The per-architecture precision switches (`VLA_GR00T_BF16_WEIGHTS`, `VLA_*_FA`, `VLA_*_BF16_ACT`, `VLA_*_F32_WEIGHTS`, `VLA_MM_PREC`, `VLA_WEIGHT_DTYPE`) are retired. Setting one now fails the load naming its replacement instead of being ignored.
- Deduplicated: `build_dit_block` 4 copies to 1, `SigLipLayerW` 5 to 1, `Qwen3LayerW` 4 to 1, the DINOv2+SigLIP declaration 2 to 1. 1,817 lines of shared code now serve all eleven architectures.
- BF16 elementwise kernels address rows by block index instead of a per-element 64-bit divide, and move eight values per thread on contiguous rows. `VLA_BF16_FLAT=1` selects the scalar path.

### Fixed
- BF16 activations aborted on any fused elementwise run: ggml fuses upstream of the extension hook, and its fused path handles F32/F16 only. The hook now gets first refusal on fused add/mul.
- Boolean environment switches read their value, not their presence, so `VLA_EVO1_FA=0` no longer enabled flash attention.
- SmolVLA ignored its runtime options, leaving its weight dtype unsettable once `VLA_WEIGHT_DTYPE` retired.


### Known limitations
- Thread count, solver steps, GR00T embodiment and un-normalisation key remain environment-only (`VLA_N_THREADS`, `VLA_NUM_STEPS`, `VLA_GR00T_EMBODIMENT`, `VLA_*_UNNORM_KEY`).
- VLA-JEPA has no LIBERO success rate; the client cannot emit its `<embodied>` tokens.

## [0.2.0] - 2026-08-12

### Added
- SYCL backend for Intel GPUs (Arc, Flex, Data Center Max, Xe iGPU). `VLA_DEVICE` picks the ordinal on CUDA and SYCL alike. See `docs/backend/sycl.md`.
- Stable C ABI (`include/vla.h`, `libvla`) and Python bindings over it (`bindings/python`).
- Four more architectures: π0.5, VLA-Adapter, OpenVLA-OFT and VLA-JEPA.
- `vla-bench` for engine-only latency, and `-hf user/repo[:file.gguf]` to fetch a checkpoint on first use.
- `vla-cli --text`, tokenized by `scripts/tokenize_prompt.py` with the tokenizer the architecture was trained on.
- Release workflow publishing Linux x86-64 (CPU and CUDA), Linux aarch64 (CPU), macOS Metal and a GHCR image.
- Opt-in BF16 activations for Evo-1 and pi0 (`VLA_EVO1_BF16_ACT`, `VLA_PI0_BF16_ACT`). Weight GEMMs, bias adds, residuals, norms and activations carry BF16; attention scores, softmax, RoPE and the flow-matching integrator stay F32. Needs CUDA and a BF16 checkpoint, and is ignored otherwise.
- Opt-in fused attention for Evo-1, pi0 and SmolVLA (`VLA_EVO1_FA`, `VLA_PI0_FA`, `VLA_SMOLVLA_FA`). Off by default: ggml's CUDA flash attention computes K/V at F16 whatever the input type, which measured 4 to 5 points lower on libero_object.

### Changed
- One shared backend ladder (`src/backend.h`) instead of a copy per arch. CMake rejects two accelerators in one build directory.
- Shared headers for the Qwen3-VL tower, the DINOv2+SigLIP dual tower, the DiT time embeddings, the causal mask and CHW image preprocessing.
- `vla::graph_cache` keeps the compute graph across `predict` calls in nine architectures, not just GR00T N1.7. Output is unchanged.
- llama.cpp pinned at b10331. GR00T N1.5 and N1.6 shift by up to 4.6e-4 on actions peaking near 0.87, from an upstream ggml kernel change in the SigLIP tower they share. The other nine architectures are bit-identical.
- Evo-1 encodes every camera view in one vision graph and one compute, rather than a `graph_compute` per view. The arithmetic per view is unchanged, only the submission pattern.
- BitVLA's ternary GEMM feeds four column tiles per CTA from one shared activation block, and pads its shared-memory row stride to 144 B to break 16-way bank conflicts. `VLA_BITVLA_NARROW_GEMM=1` selects the previous one-tile kernel.
- The CUDA BF16 kernels live in `src/cuda/` and depend only on the public ggml header. The fetched ggml gets one addition to carry them: a function-pointer hook at the top of its CUDA op dispatch (`scripts/patch_ggml_cuda_ext_hook.py`). Left unregistered the pointer is null and ggml behaves exactly as shipped. This is the first llama.cpp patch since 0.1.0 removed the old `patches/` script, and it makes Python 3 a requirement for configuring any build.
- llama.cpp's tool binaries are no longer part of the default build. Ask for one by name when you want it: `cmake --build build --target llama-mtmd-cli`.
- `vla_core` links ggml alone; the VLA architectures call no `llama_*` API. Only the VLM path links llama.
- Build snippets no longer pass `-DGGML_CUDA_GRAPHS=ON`, which llama.cpp already defaults on.

### Fixed
- Reject checkpoint geometry that contradicts itself before it sizes a buffer, in smolvla, bitvla, gr00tn1d6, vla_adapter and the Qwen3-VL position resample.
- A peer that stalls mid-message no longer parks either server.
- Treat a missing state vector as zeros in every architecture rather than dereferencing it.
- Build every registered test before `ctest`, so the four that were never built stop reporting as not run.

## [0.1.1] - 2026-07-04

### Added
- `vla-cli`: one-shot inference from the command line (image + tokens to action), no server needed.
- `scripts/quantize_gguf.py`: repack LM weights to Q8_0/Q4_0. The loader runs quantized GGUFs directly (Q8_0 roughly halves the LM, near-lossless).

### Changed
- One shared GGUF reader across the model loaders, replacing the per-arch copies.
- Cap inbound message size (256 MiB) and image count (16) on `vla-server` and `vlm-server`.
- Scale CPU threads to the machine core count across all loaders instead of a fixed 4.
- Read GGUF file offsets as 64-bit and reject non-float embedding tensors in row-fetch.

### Fixed
- Reject out-of-range language tokens in OpenVLA-OFT and VLA-Adapter.
- Zero the padded action dimensions so only real action dims carry values.
- Reject images that do not match the model input size in VLA-Adapter and OpenVLA-OFT (out-of-bounds read on a smaller view).
- Validate Evo-1 action dims at load so a client-supplied noise buffer cannot underrun.
- Only enable the BitVLA CUDA path once every device buffer allocates.

## [0.1.0] - 2026-07-03

First tagged release. One self-contained GGUF per model (vision tower + LM + action
expert + dataset stats), CPU or CUDA, no external mmproj and no patch to llama.cpp.

### Added
- Seven VLA policies auto-detected from the GGUF: SmolVLA, pi0, BitVLA, Evo-1, GR00T N1.5/N1.6/N1.7.
- In-tree vision towers (SigLIP, BitSigLIP, InternViT, RADIO) on stable public ggml/llama APIs.
- ZeroMQ + protobuf `vla-server`; a separate `vlm-server` for VLM chat.
- BitVLA 1.58-bit custom ternary CUDA kernels.
- Per-arch HuggingFace -> GGUF converters and mmproj-merge helpers (`scripts/`).
- Robot eval harness for LIBERO, SimplerEnv, and ALOHA (`eval/`), with device benchmark reports.
- Minimal CI: pixel-shuffle unit test, converter-remap test, CPU build gate.
- `pyproject.toml` for the Python tooling and a CUDA `Dockerfile` for `vla-server`.

### Changed
- llama.cpp is fetched + pinned via CMake `FetchContent` (tag `b9866`); bumping is a
  one-line `GIT_TAG` change. Removed the `patches/` fetch script.

[Unreleased]: https://github.com/VinRobotics/vla.cpp/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/VinRobotics/vla.cpp/releases/tag/v0.4.0
[0.3.0]: https://github.com/VinRobotics/vla.cpp/releases/tag/v0.3.0
[0.2.0]: https://github.com/VinRobotics/vla.cpp/releases/tag/v0.2.0
[0.1.1]: https://github.com/VinRobotics/vla.cpp/releases/tag/v0.1.1
[0.1.0]: https://github.com/VinRobotics/vla.cpp/releases/tag/v0.1.0
