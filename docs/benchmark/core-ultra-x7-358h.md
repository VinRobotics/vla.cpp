# Intel Core Ultra X7 358H: Arc B390 iGPU, AI Boost NPU and CPU

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

Five ways to run on this chip, from three builds. The OpenVINO build selects its device with
`GGML_OPENVINO_DEVICE`: `GPU` for the Arc B390 iGPU, `NPU` for the AI Boost NPU and `CPU` for
OpenVINO's CPU plugin. Every OpenVINO run was checked against ggml's `OpenVINO: using device` line,
so a silent fallback to another device would have been counted as a failure. A SYCL build runs
ggml's SYCL backend on the Arc B390, and a build with neither gives ggml's own CPU backend. All
five sections were measured in one round, at one commit, under one power profile. MolmoAct2 and
Cosmos3 Policy were added in a second round under the same profile (see Test setup).

## Test setup

| | |
|---|---|
| Device | Intel Core Ultra X7 358H (Panther Lake): 16 cores, 16 threads; Arc B390 iGPU; AI Boost NPU; 62 GiB of shared RAM |
| Threads | 16 (the default: all hardware threads, capped at 16), for both CPU sections |
| Power | platform profile `performance`; PL1 45 W over a 28 s window, PL2 65 W; `intel_pstate` `powersave` governor with EPP `performance`. `thermald --adaptive` was running and lowers PL1 when the package runs hot; see the [notes](#notes) |
| OS | Ubuntu 24.04.4 LTS, kernel 7.0.0-43 |
| Drivers | GPU compute runtime 26.22.38646.4, NPU driver 1.33.0, Level Zero loader 1.16.1 |
| Toolkit | OpenVINO 2026.4.0, the version `scripts/install_ov.sh` pins, unpacked into a private directory; the system's 2026.2.1 was not used. oneAPI 2026.1 (DPC++ 2026.1.1). GCC 13.3 |
| SYCL adapter | OpenCL (`UR_ADAPTERS_FORCE_LOAD=.../libur_adapter_opencl.so.0`, `ONEAPI_DEVICE_SELECTOR=opencl:gpu`). The Level Zero adapter crashes with this machine's compute runtime (26.22) and loader (1.16.1), so every SYCL run went through OpenCL. The A380 report ran on Level Zero. |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:40 to 2026-12-06 17:55 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 13:02 to 2026-12-08 01:58 (UTC+07), rebuilt at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same toolkits, drivers and power settings |
| Build | OpenVINO: `-DGGML_OPENVINO=ON -DCMAKE_BUILD_TYPE=Release -G Ninja`, after sourcing OpenVINO's `setupvars.sh`. SYCL: `-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -G Ninja`, after sourcing oneAPI's `setvars.sh`. ggml CPU backend: `-DCMAKE_BUILD_TYPE=Release -G Ninja`. All three with `GGML_NATIVE=ON`. llama.cpp patched with `scripts/patch_ggml_openvino.py` for the OpenVINO build and `scripts/patch_ggml_sycl_ext_hook.py` for the SYCL build |
| Runtime flags | defaults; the fastest flags per model are in each section's second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

Memory is shared with the CPU. **Peak device buffers** is the process's GPU or NPU buffer memory from the DRM `fdinfo` counters, sampled every 0.5 s: `drm-total-gtt`, `-system` and `-stolen` for the xe GPU driver, and `drm-total-memory` for the intel_vpu NPU driver. **Peak RSS** is the process's peak resident set (`getrusage`). The two are separate counters, so adding them can double-count a buffer the CPU also maps. The two CPU sections report peak RSS only.

## Model configuration

Each model runs at its native view count and input size, with weights as
shipped. Checkpoints are the `vrfai/*` GGUFs; where a repo ships several, we use
the `libero_object` variant. Settings not listed are the defaults.

| Model | Checkpoint | Views | Input | Lang tokens | Action chunk | Action dim | Action head | Steps |
|---|---|--:|--:|--:|--:|--:|---|--:|
| SmolVLA | `smolvla-libero-gguf` | 2 | 512 | 16 | 50 | 7 | flow matching | 10 |
| π0 | `pi0-libero-finetuned-v044-gguf` | 2 | 224 | 16 | 50 | 7 | flow matching | 10 |
| π0.5 | `pi05-libero-gguf` | 2 | 224 | 16 | 50 | 7 | flow matching | 10 |
| GR00T N1.5 | `gr00tn1d5-libero-object-gguf` | 1 | 224 | 16 | 16 | 32 | flow matching (DiT) | 4 |
| GR00T N1.6 | `gr00tn1d6-libero-gguf` | 1 | 224 | 16 | 50 | 128 | flow matching (DiT) | 4 |
| GR00T N1.7 | `gr00tn1d7-libero-gguf` | 1 | 256 | 16 | 40 | 132 | flow matching (DiT) | 4 |
| VLA-JEPA | `vla-jepa-libero` | 1 | 256 | 16 + 32 | 7 | 7 | flow matching (DiT) | 4 |
| Evo-1 | `evo1-libero-gguf` | 1 | 448 | 16 | 50 | 7 | flow matching | 32 |
| BitVLA | `bitvla-libero-gguf` (int2) | 1 | 224 | 16 | 8 | 7 | parallel decoding | 1 |
| VLA-Adapter | `vla-adapter-libero-gguf` | 1 | 224 | 16 | 8 | 7 | bridge-attention policy | 1 |
| OpenVLA-OFT | `openvla-oft-libero-gguf` | 1 | 224 | 16 | 8 | 7 | L1 regression head | 1 |
| Octo-Small | `octo-small-libero-gguf` | 2 | 256 + 128 | 16 | 4 | 7 | DDPM diffusion | 20 |
| TurboVLA | `turbovla-libero-gguf` | 2 | 256 | 16 | 12 | 7 | single-pass decoder | 1 |
| ACT | `act-aloha-sim-transfer-cube-gguf` | 1 | 640 x 480 | - | 100 | 14 | transformer decoder | 1 |
| MolmoAct2 | `molmoact2-libero-gguf` | 2 | 256 | 16 | 10 | 32 | flow matching (action expert) | 10 |
| Cosmos3 Policy | `cosmos3-policy-libero-gguf` | 2 | 256 | 16 | 16 | 10 | video-action diffusion (UniPC) | 30 |

- **Lang tokens** is the synthetic prompt length. VLA-JEPA adds its 32
  `<embodied>` tokens with `--extra-token 151697 --extra-count 32`.
- **Action dim** is the checkpoint's padded width. LIBERO uses the first 7 dims.
- **GR00T** needs its embodiment set in the environment:
  `VLA_GR00T_EMBODIMENT=new_embodiment` for N1.5, `libero_panda` for N1.6 and
  `libero_sim` for N1.7. **Octo** needs `VLA_OCTO_UNNORM_DATASET=libero_object`.
- **Octo** takes a 256 px primary view and a 128 px wrist view.
- **ACT** is an ALOHA checkpoint (sim transfer cube,
  `ravediamond/act-aloha-sim-transfer-cube-gguf`): no language, a 14-dim
  bimanual state and action, run with `--images 1 --size 640 --height 480`.
- **MolmoAct2** (`allenai/MolmoAct2-LIBERO`) runs its bf16 GGUF on two 256 px
  views. Its action expert predicts a 10-step chunk of the 7 LIBERO dims, padded to 32.
- **Cosmos3 Policy** runs its bf16 GGUF. It packs the two 256 px views into one
  320 x 192 canvas and denoises 4 latent video frames together with a 16 x 10
  action chunk (position delta, 6D rotation, gripper) over 30 UniPC steps.

### How the fastest configuration is picked

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`;
- `--act-dtype bf16 --flash-attn`, for π0, π0.5 and Evo-1 on SYCL only. These
  are the only archs that take BF16 activations.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention, bf16 activations and lower-precision weights can move the
action chunk. Success rates measured at the defaults therefore do not carry over
to these rows.

## Latency and memory: Arc B390 iGPU (OpenVINO GPU plugin)

π0 runs at F32 inference precision on the GPU by default
(`GGML_OPENVINO_GPU_PRECISION=f32`, which vla.cpp sets for π0 alone). π0.5 pads
its prompt to a 16-token bucket, which the 16-token synthetic prompt already
fills, and runs with `GGML_OPENVINO_EXEC_MODE=performance`; both are vla.cpp's
defaults for π0.5 on OpenVINO. ACT runs on all three OpenVINO devices in this
round. On 48 inputs its actions match the ggml CPU f32 reference to within
4.8e-7 on the OpenVINO CPU, 6.0e-7 on the GPU and 8.7e-4 on the NPU (max error).

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 1 | 640 x 480 | 7.4 | 7.5 | 7.5 | 7.6 | - | 270 | 822 |
| TurboVLA | 2 | 256 | 27.6 | 27.8 | 27.7 | 28.2 | - | 1078 | 1547 |
| GR00T N1.5 | 1 | 224 | 99.4 | 100.0 | 100.0 | 100.4 | 37.0 | 10507 | 6657 |
| GR00T N1.6 | 1 | 224 | 107.7 | 110.3 | 108.0 | 108.5 | 14.7 | 14720 | 9924 |
| VLA-JEPA | 1 | 256 | 109.2 | 110.0 | 109.9 | 110.4 | 18.8 | 9385 | 5009 |
| GR00T N1.7 | 1 | 256 | 113.4 | 113.8 | 113.9 | 114.1 | 18.8 | 15033 | 11000 |
| VLA-Adapter | 1 | 224 | 160.3 | 161.4 | 161.4 | 162.2 | 82.6 | 7437 | 3572 |
| SmolVLA | 2 | 512 | 167.7 | 169.1 | 169.0 | 170.2 | 111.2 | 4209 | 3646 |
| π0.5 | 2 | 224 | 179.9 | 180.1 | 180.1 | 180.3 | 33.5 | 15964 | 11458 |
| Evo-1 | 1 | 448 | 520.5 | 549.5 | 524.9 | 582.9 | 250.7 | 4978 | 3230 |
| π0 | 2 | 224 | 570.7 | 586.5 | 581.5 | 600.5 | 82.5 | 25055 | 17017 |
| OpenVLA-OFT | 1 | 224 | 1188.8 | 1207.4 | 1209.1 | 1215.7 | 85.7 | 42611 | 15264 |
| MolmoAct2 | 2 | 256 | 1213.2 | 1216.1 | 1216.1 | 1218.1 | 2.6 | 26092 | 10317 |
| Cosmos3 Policy | 2 | 256 | 1495.4 | 2322.6 | 1964.5 | 3792.7 | 18.0 | 11563 | 7776 |

### Fastest configuration: Arc B390 iGPU (OpenVINO GPU plugin)

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | `--flash-attn --mm-prec default` | 7.1 | 7.1 | 7.1 | 7.2 | - | 182 | 717 | -5% |
| TurboVLA | `--flash-attn --mm-prec default` | 24.9 | 25.1 | 25.1 | 25.2 | - | 1068 | 1547 | -10% |
| GR00T N1.5 | *(defaults)* | 99.4 | 100.0 | 100.0 | 100.4 | 37.0 | 10507 | 6657 | - |
| GR00T N1.6 | `--weight-dtype f16 --flash-attn` | 104.7 | 104.9 | 104.8 | 105.0 | 14.0 | 4963 | 5031 | -5% |
| VLA-JEPA | *(defaults)* | 109.2 | 110.0 | 109.9 | 110.4 | 18.8 | 9385 | 5009 | - |
| GR00T N1.7 | *(defaults)* | 113.4 | 113.8 | 113.9 | 114.1 | 18.8 | 15033 | 11000 | - |
| SmolVLA | `--flash-attn` | 122.1 | 123.2 | 122.5 | 125.1 | 65.9 | 4130 | 3577 | -27% |
| VLA-Adapter | *(defaults)* | 160.3 | 161.4 | 161.4 | 162.2 | 82.6 | 7437 | 3572 | - |
| π0.5 | *(defaults)* | 179.9 | 180.1 | 180.1 | 180.3 | 33.5 | 15964 | 11458 | - |
| Evo-1 | `--flash-attn` | 432.9 | 442.6 | 435.5 | 474.4 | 142.1 | 4867 | 3121 | -19% |
| π0 | *(defaults)* | 570.7 | 586.5 | 581.5 | 600.5 | 82.5 | 25055 | 17017 | - |
| MolmoAct2 | `--weight-dtype bf16 --flash-attn` | 1078.2 | 1081.5 | 1081.0 | 1082.9 | 2.6 | 26092 | 10387 | -11% |
| OpenVLA-OFT | `--flash-attn` | 1099.5 | 1107.4 | 1107.5 | 1114.0 | 85.9 | 42611 | 15260 | -8% |
| Cosmos3 Policy | `--weight-dtype f16` | 1498.7 | 1954.7 | 1780.6 | 2965.7 | 18.1 | 10016 | 7777 | -16% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 8.0 | 7.5 | 8.1 | 7.3 | 7.5 | 7.3 | 7.8 | 7.3 |
| TurboVLA | 28.0 | 25.1 | 27.7 | 25.0 | 27.9 | 25.1 | 28.0 | 25.5 |
| GR00T N1.5 | 175.2 | 98.1 | 129.9 | 98.1 | 114.7 | 117.1 | 99.3 | 136.3 |
| GR00T N1.6 | 117.1 | 106.8 | 108.2 | 106.4 | 107.8 | 106.6 | 124.4 | 105.5 |
| VLA-JEPA | 110.3 | 108.8 | 109.9 | 108.7 | 110.3 | 108.7 | 110.3 | 108.7 |
| GR00T N1.7 | 114.1 | 112.7 | 113.9 | 112.6 | 114.1 | 112.8 | 113.3 | 111.8 |
| VLA-Adapter | 160.9 | 161.5 | 161.3 | 161.4 | 161.1 | 160.9 | 161.1 | 161.0 |
| SmolVLA | 169.7 | 122.3 | 169.5 | 123.7 | 168.5 | 123.9 | 169.4 | 123.4 |
| π0.5 | 180.0 | 180.2 | 180.1 | 180.1 | 179.8 | 179.9 | 176.1 | 176.2 |
| Evo-1 | 558.1 | 466.1 | 558.0 | 467.4 | 558.4 | 490.6 | 582.9 | 489.7 |
| π0 | 589.1 | 614.6 | 579.6 | 667.8 | 585.0 | 597.4 | 580.4 | 599.5 |
| OpenVLA-OFT | 1475.2 | 1154.5 | 1629.7 | 1239.7 | 1292.3 | 1175.2 | 1236.2 | 1485.2 |
| MolmoAct2 | 1212.6 | 1080.9 | 1212.8 | 1079.8 | 1213.2 | 1078.7 | 1212.8 | 1079.4 |
| Cosmos3 Policy | 2675.6 | 1839.6 | 1946.3 | 2352.1 | 2040.8 | 3830.0 | 1789.0 | 2684.1 |

</details>

## Latency and memory: Arc B390 iGPU (SYCL)

SYCL builds run fused graphs by default for SmolVLA, VLA-Adapter, GR00T N1.5
and GR00T N1.6 (PR #73), and fused elementwise ops in π0.5's action expert
(PR #42). Evo-1 and π0.5 run their fused graphs only with `--act-dtype bf16`,
which is why that flag set is their fastest row. SmolVLA, Evo-1, π0.5 and
TurboVLA also default to flash attention on SYCL, and TurboVLA to F16 weights,
unless `--flash-attn` or `--weight-dtype` says otherwise. The fused graphs need
BF16 weights, so the screen's `--weight-dtype f16` columns run the per-op graph.
Each fused path has an escape hatch that restores the per-op graph, such as
`VLA_SMOLVLA_NO_FUSE=1`; the model's load log names it, and
[sycl.md](../backend/sycl.md#sycl-defaults-fused-graphs-and-flash-attention)
lists them. GR00T N1.7's fused graph is opt-in and is not in these tables; the
[notes](#notes) give it, and how far the fused graphs' actions move from the
per-op graph's.

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 15.6 | 15.8 | 15.7 | 15.9 | 1.5 | 833 | 458 |
| ACT | 1 | 640 x 480 | 21.1 | 21.2 | 21.2 | 21.4 | - | 297 | 450 |
| TurboVLA | 2 | 256 | 24.8 | 24.9 | 24.9 | 25.2 | - | 681 | 461 |
| SmolVLA | 2 | 512 | 60.3 | 60.4 | 60.4 | 60.6 | 15.7 | 1199 | 445 |
| VLA-Adapter | 1 | 224 | 61.7 | 61.9 | 61.9 | 62.1 | 22.3 | 2841 | 1077 |
| GR00T N1.5 | 1 | 224 | 99.5 | 99.7 | 99.6 | 99.8 | 12.7 | 3686 | 428 |
| VLA-JEPA | 1 | 256 | 100.2 | 100.3 | 100.3 | 100.4 | 38.5 | 4031 | 431 |
| GR00T N1.6 | 1 | 224 | 104.6 | 104.8 | 104.8 | 105.0 | 12.9 | 4718 | 420 |
| GR00T N1.7 | 1 | 256 | 174.9 | 175.3 | 175.2 | 175.7 | 38.6 | 5094 | 420 |
| Evo-1 | 1 | 448 | 264.8 | 265.3 | 265.1 | 266.2 | 74.5 | 1544 | 523 |
| π0 | 2 | 224 | 265.9 | 266.2 | 266.1 | 266.5 | 56.5 | 5549 | 489 |
| π0.5 | 2 | 224 | 271.1 | 271.4 | 271.4 | 271.7 | 55.9 | 5748 | 553 |
| OpenVLA-OFT | 1 | 224 | 433.1 | 434.5 | 434.2 | 436.2 | 79.2 | 14616 | 1049 |
| MolmoAct2 | 2 | 256 | 877.0 | 878.0 | 877.7 | 879.4 | 2.7 | 8873 | 440 |
| Cosmos3 Policy | 2 | 256 | 2657.0 | 2660.0 | 2660.3 | 2662.9 | 40.5 | 6531 | 1792 |

### Fastest configuration: Arc B390 iGPU (SYCL)

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 15.6 | 15.8 | 15.7 | 15.9 | 1.5 | 833 | 458 | - |
| ACT | `--weight-dtype bf16 --flash-attn` | 18.1 | 18.2 | 18.2 | 18.3 | - | 286 | 459 | -14% |
| TurboVLA | *(defaults)* | 24.8 | 24.9 | 24.9 | 25.2 | - | 681 | 461 | - |
| SmolVLA | *(defaults)* | 60.3 | 60.4 | 60.4 | 60.6 | 15.7 | 1199 | 445 | - |
| VLA-Adapter | *(defaults)* | 61.7 | 61.9 | 61.9 | 62.1 | 22.3 | 2841 | 1077 | - |
| GR00T N1.5 | `--flash-attn --mm-prec default` | 86.5 | 86.6 | 86.6 | 86.7 | 12.8 | 3689 | 445 | -13% |
| VLA-JEPA | `--flash-attn` | 91.4 | 91.5 | 91.4 | 91.8 | 31.6 | 4036 | 439 | -9% |
| GR00T N1.6 | *(defaults)* | 104.6 | 104.8 | 104.8 | 105.0 | 12.9 | 4718 | 420 | - |
| Evo-1 | `--act-dtype bf16 --flash-attn` | 140.5 | 140.8 | 140.8 | 140.9 | 25.5 | 1461 | 523 | -47% |
| π0.5 | `--act-dtype bf16 --flash-attn` | 163.3 | 163.6 | 163.6 | 163.9 | 15.1 | 5748 | 553 | -40% |
| GR00T N1.7 | `--flash-attn --mm-prec default` | 165.9 | 166.3 | 166.2 | 166.6 | 31.6 | 5098 | 424 | -5% |
| π0 | `--act-dtype bf16 --flash-attn` | 239.6 | 240.3 | 240.4 | 240.9 | 45.6 | 5451 | 489 | -10% |
| OpenVLA-OFT | *(defaults)* | 433.1 | 434.5 | 434.2 | 436.2 | 79.2 | 14616 | 1049 | - |
| MolmoAct2 | `--flash-attn` | 673.3 | 674.0 | 673.9 | 674.9 | 2.6 | 8922 | 445 | -23% |
| Cosmos3 Policy | `--weight-dtype bf16 --flash-attn` | 1999.0 | 2000.6 | 2000.6 | 2001.5 | 40.6 | 6532 | 1792 | -25% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--act-dtype bf16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 15.9 | 15.7 | 16.0 | 15.8 | 16.0 | 15.9 | 15.8 | 15.8 |  |
| ACT | 21.3 | 19.2 | 21.2 | 19.2 | 20.3 | 18.2 | 22.2 | 20.1 |  |
| TurboVLA | 24.9 | 24.9 | 24.8 | 24.9 | 25.2 | 25.1 | 24.9 | 24.9 |  |
| SmolVLA | 61.1 | 61.2 | 61.3 | 61.3 | 60.9 | 61.2 | 218.3 | 218.6 |  |
| VLA-Adapter | 62.0 | 62.2 | 62.2 | 62.2 | 62.2 | 62.2 | 282.1 | 282.1 |  |
| GR00T N1.5 | 100.0 | 86.8 | 100.1 | 86.7 | 100.1 | 86.8 | 433.8 | 410.2 |  |
| VLA-JEPA | 100.4 | 91.7 | 100.5 | 91.7 | 100.6 | 91.8 | 266.8 | 258.3 |  |
| GR00T N1.6 | 105.1 | 103.9 | 105.1 | 104.1 | 105.1 | 104.1 | 500.2 | 487.2 |  |
| GR00T N1.7 | 175.8 | 166.6 | 175.6 | 166.4 | 176.1 | 166.8 | 532.6 | 522.9 |  |
| Evo-1 | 267.3 | 266.8 | 266.2 | 267.3 | 267.0 | 266.5 | 526.8 | 526.3 | 141.8 |
| π0 | 266.5 | 266.7 | 266.4 | 266.9 | 266.3 | 266.7 | 813.9 | 813.6 | 241.1 |
| π0.5 | 272.2 | 272.1 | 271.6 | 272.0 | 272.0 | 271.5 | 865.7 | 865.4 | 163.8 |
| OpenVLA-OFT | 434.1 | 435.7 | 435.6 | 435.0 | 435.0 | 435.1 | 1550.9 | 1548.3 |  |
| MolmoAct2 | 878.0 | 673.7 | 878.8 | 674.2 | 878.9 | 674.1 | 1614.9 | 1414.7 |  |
| Cosmos3 Policy | 2658.7 | 2002.2 | 2658.5 | 2005.2 | 2659.1 | 2000.4 | 9907.3 | 9250.4 |  |

</details>

## Latency and memory: AI Boost NPU (OpenVINO NPU plugin)

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 1 | 640 x 480 | 6.9 | 8.7 | 8.4 | 10.6 | - | 112 | 595 |
| TurboVLA | 2 | 256 | 23.4 | 24.9 | 23.8 | 28.9 | - | 486 | 1787 |
| VLA-JEPA | 1 | 256 | 91.5 | 92.2 | 92.0 | 92.9 | 23.0 | 3953 | 8772 |
| VLA-Adapter | 1 | 224 | 123.1 | 124.1 | 124.0 | 125.0 | 49.4 | 3129 | 6970 |
| GR00T N1.5 | 1 | 224 | 133.8 | 134.5 | 134.5 | 135.1 | 28.1 | 3752 | 9705 |
| GR00T N1.7 | 1 | 256 | 145.5 | 146.0 | 145.9 | 146.5 | 23.0 | 5083 | 12384 |
| SmolVLA | 2 | 512 | 153.9 | 155.1 | 155.1 | 156.1 | 54.6 | 1191 | 5038 |
| GR00T N1.6 | 1 | 224 | 161.3 | 162.1 | 162.2 | 162.6 | 28.1 | 4923 | 12091 |
| Evo-1 | 1 | 448 | 253.0 | 253.8 | 253.8 | 254.6 | 76.7 | 1528 | 5582 |
| OpenVLA-OFT | 1 | 224 | 408.6 | 409.3 | 409.5 | 409.9 | 51.0 | 14975 | 35241 |
| π0.5 | 2 | 224 | 409.6 | 411.6 | 411.4 | 413.7 | 56.4 | 5785 | 14873 |
| π0 | 2 | 224 | 413.3 | 415.0 | 414.5 | 415.6 | 57.0 | 5594 | 14242 |
| Cosmos3 Policy | 2 | 256 | 3470.3 | 3472.5 | 3472.1 | 3474.9 | 16.5 | 6264 | 14782 |

### Fastest configuration: AI Boost NPU (OpenVINO NPU plugin)

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak device buffers MiB | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | *(defaults)* | 6.9 | 8.7 | 8.4 | 10.6 | - | 112 | 595 | - |
| TurboVLA | *(defaults)* | 23.4 | 24.9 | 23.8 | 28.9 | - | 486 | 1787 | - |
| VLA-JEPA | *(defaults)* | 91.5 | 92.2 | 92.0 | 92.9 | 23.0 | 3953 | 8772 | - |
| VLA-Adapter | *(defaults)* | 123.1 | 124.1 | 124.0 | 125.0 | 49.4 | 3129 | 6970 | - |
| GR00T N1.5 | *(defaults)* | 133.8 | 134.5 | 134.5 | 135.1 | 28.1 | 3752 | 9705 | - |
| GR00T N1.7 | *(defaults)* | 145.5 | 146.0 | 145.9 | 146.5 | 23.0 | 5083 | 12384 | - |
| SmolVLA | *(defaults)* | 153.9 | 155.1 | 155.1 | 156.1 | 54.6 | 1191 | 5038 | - |
| GR00T N1.6 | *(defaults)* | 161.3 | 162.1 | 162.2 | 162.6 | 28.1 | 4923 | 12091 | - |
| Evo-1 | *(defaults)* | 253.0 | 253.8 | 253.8 | 254.6 | 76.7 | 1528 | 5582 | - |
| OpenVLA-OFT | *(defaults)* | 408.6 | 409.3 | 409.5 | 409.9 | 51.0 | 14975 | 35241 | - |
| π0.5 | *(defaults)* | 409.6 | 411.6 | 411.4 | 413.7 | 56.4 | 5785 | 14873 | - |
| π0 | *(defaults)* | 413.3 | 415.0 | 414.5 | 415.6 | 57.0 | 5594 | 14242 | - |
| Cosmos3 Policy | *(defaults)* | 3470.3 | 3472.5 | 3472.1 | 3474.9 | 16.5 | 6264 | 14782 | - |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 10.5 | 13.4 | 10.4 | 13.2 | 10.6 | 13.6 | 11.0 | 13.5 |
| TurboVLA | 32.9 | 37.9 | 32.9 | 38.1 | 32.1 | 38.5 | 31.7 | 38.3 |
| VLA-JEPA | 94.8 | 95.6 | 94.7 | 95.2 | 94.9 | 95.7 | 94.8 | 96.0 |
| VLA-Adapter | 124.7 | 125.3 | 124.5 | 124.0 | 125.0 | 124.3 | 124.5 | 124.6 |
| GR00T N1.5 | 134.9 | 136.6 | 134.5 | 136.3 | 134.4 | 137.1 | 135.2 | 137.1 |
| GR00T N1.7 | 145.6 | 145.2 | 146.2 | 145.2 | 146.2 | 145.0 | 146.0 | 145.3 |
| SmolVLA | 155.9 | 155.9 | 158.6 | 155.3 | 155.8 | 156.1 | 156.6 | 155.3 |
| GR00T N1.6 | 161.8 | 163.6 | 162.5 | 163.5 | 162.0 | 163.7 | 162.6 | 163.6 |
| Evo-1 | 254.4 | 254.3 | 254.9 | 254.1 | 255.0 | 255.3 | 254.4 | 255.0 |
| OpenVLA-OFT | 409.5 | 410.6 | 407.3 | 406.5 | 407.5 | 407.1 | 407.6 | 408.2 |
| π0.5 | 413.6 | 412.2 | 413.9 | 415.1 | 413.0 | 412.4 | 421.1 | 412.1 |
| π0 | 416.9 | 419.6 | 416.2 | 420.4 | 418.0 | 419.6 | 419.2 | 419.9 |
| Cosmos3 Policy | 3475.3 | 3493.4 | 3486.4 | 3469.1 | 3478.2 | 3476.3 | 3478.0 | 3483.1 |

</details>

## Latency and memory: OpenVINO CPU plugin

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 1 | 640 x 480 | 79.4 | 81.9 | 81.6 | 84.8 | - | 553 |
| TurboVLA | 2 | 256 | 233.9 | 237.2 | 236.8 | 239.7 | - | 1813 |
| VLA-JEPA | 1 | 256 | 1301.7 | 1330.2 | 1327.5 | 1352.2 | 460.9 | 11689 |
| SmolVLA | 2 | 512 | 1626.6 | 1662.1 | 1654.6 | 1704.1 | 1096.0 | 4183 |
| VLA-Adapter | 1 | 224 | 1701.0 | 1749.7 | 1749.5 | 1767.7 | 1046.9 | 7891 |
| GR00T N1.7 | 1 | 256 | 1891.6 | 1937.0 | 1935.7 | 1958.1 | 458.6 | 14924 |
| GR00T N1.6 | 1 | 224 | 2115.4 | 2197.8 | 2205.9 | 2220.5 | 531.9 | 13829 |
| GR00T N1.5 | 1 | 224 | 2271.8 | 2339.4 | 2346.5 | 2377.8 | 595.3 | 10634 |
| Evo-1 | 1 | 448 | 4185.6 | 4320.4 | 4320.1 | 4384.1 | 1904.8 | 4762 |
| π0 | 2 | 224 | 7008.7 | 7157.3 | 7173.8 | 7225.9 | 1185.9 | 15826 |
| π0.5 | 2 | 224 | 7043.5 | 7158.2 | 7154.5 | 7203.0 | 1187.0 | 16604 |
| MolmoAct2 | 2 | 256 | 10075.8 | 10474.0 | 10506.7 | 10749.8 | 3.0 | 28427 |
| OpenVLA-OFT | 1 | 224 | 11157.3 | 11279.1 | 11265.1 | 11342.6 | 1105.6 | 43075 |
| Cosmos3 Policy | 2 | 256 | 54396.9 | 55687.7 | 55980.6 | 56168.0 | 117.6 | 17697 |

### Fastest configuration: OpenVINO CPU plugin

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| ACT | `--flash-attn --mm-prec default` | 72.3 | 74.9 | 73.4 | 77.6 | - | 547 | -9% |
| TurboVLA | *(defaults)* | 233.9 | 237.2 | 236.8 | 239.7 | - | 1813 | - |
| VLA-JEPA | *(defaults)* | 1301.7 | 1330.2 | 1327.5 | 1352.2 | 460.9 | 11689 | - |
| SmolVLA | *(defaults)* | 1626.6 | 1662.1 | 1654.6 | 1704.1 | 1096.0 | 4183 | - |
| VLA-Adapter | *(defaults)* | 1701.0 | 1749.7 | 1749.5 | 1767.7 | 1046.9 | 7891 | - |
| GR00T N1.7 | *(defaults)* | 1891.6 | 1937.0 | 1935.7 | 1958.1 | 458.6 | 14924 | - |
| GR00T N1.6 | *(defaults)* | 2115.4 | 2197.8 | 2205.9 | 2220.5 | 531.9 | 13829 | - |
| GR00T N1.5 | `--flash-attn --mm-prec default` | 2219.1 | 2267.3 | 2269.6 | 2299.6 | 527.5 | 10655 | -3% |
| Evo-1 | *(defaults)* | 4185.6 | 4320.4 | 4320.1 | 4384.1 | 1904.8 | 4762 | - |
| π0 | *(defaults)* | 7008.7 | 7157.3 | 7173.8 | 7225.9 | 1185.9 | 15826 | - |
| π0.5 | *(defaults)* | 7043.5 | 7158.2 | 7154.5 | 7203.0 | 1187.0 | 16604 | - |
| MolmoAct2 | *(defaults)* | 10075.8 | 10474.0 | 10506.7 | 10749.8 | 3.0 | 28427 | - |
| OpenVLA-OFT | *(defaults)* | 11157.3 | 11279.1 | 11265.1 | 11342.6 | 1105.6 | 43075 | - |
| Cosmos3 Policy | *(defaults)* | 54396.9 | 55687.7 | 55980.6 | 56168.0 | 117.6 | 17697 | - |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 80.3 | 76.3 | 80.3 | 75.4 | 76.4 | 78.4 | 76.3 | 80.1 |
| TurboVLA | 238.6 | 236.6 | 236.5 | 234.6 | 244.5 | 243.5 | 243.3 | 242.6 |
| VLA-JEPA | 1338.5 | 1321.0 | 1326.6 | 1316.5 | 1329.5 | 1316.7 | 1308.9 | 1313.2 |
| SmolVLA | 1677.1 | 1654.1 | 1701.6 | 1652.4 | 1694.5 | 1657.4 | 1675.4 | 1649.2 |
| VLA-Adapter | 1755.6 | 1779.0 | 1745.3 | 1743.0 | 1728.2 | 1732.4 | 1726.4 | 1713.4 |
| GR00T N1.7 | 1936.9 | 1939.4 | 1934.7 | 1925.2 | 1937.1 | 1896.5 | 1896.6 | 1890.1 |
| GR00T N1.6 | 2167.0 | 2153.0 | 2143.6 | 2132.7 | 2138.7 | 2142.6 | 2148.6 | 2137.0 |
| GR00T N1.5 | 2332.3 | 2288.2 | 2323.1 | 2256.5 | 2324.3 | 2277.2 | 2324.2 | 2290.6 |
| Evo-1 | 4373.0 | 4294.6 | 4327.1 | 4313.6 | 4318.7 | 4260.8 | 4300.1 | 4282.4 |
| π0 | 7241.0 | 7143.8 | 7188.5 | 7151.1 | 7192.6 | 7097.6 | 7165.0 | 7107.0 |
| π0.5 | 7135.4 | 7130.7 | 7140.0 | 7119.8 | 7106.3 | 7073.7 | 7088.0 | 7059.2 |
| MolmoAct2 | 10234.0 | 10245.7 | 10080.6 | 10201.5 | 10220.3 | 10264.7 | 10215.4 | 10270.2 |
| OpenVLA-OFT | 11229.0 | 11224.0 | 11179.8 | 11137.2 | 11105.5 | 11085.2 | 11067.1 | 11025.6 |
| Cosmos3 Policy | 56096.7 | 55941.7 | 56043.8 | 55983.3 | 56083.7 | 55942.8 | 56010.4 | 55931.8 |

</details>

## Latency and memory: ggml CPU backend

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 47.7 | 52.2 | 52.6 | 53.8 | 6.0 | 622 |
| ACT | 1 | 640 x 480 | 79.2 | 80.5 | 80.1 | 82.7 | - | 220 |
| TurboVLA | 2 | 256 | 165.8 | 168.1 | 167.7 | 171.7 | - | 855 |
| VLA-JEPA | 1 | 256 | 982.9 | 1040.4 | 1047.3 | 1061.1 | 345.8 | 3822 |
| SmolVLA | 2 | 512 | 1299.9 | 1366.7 | 1365.6 | 1368.0 | 803.1 | 1101 |
| GR00T N1.7 | 1 | 256 | 1312.9 | 1335.2 | 1335.9 | 1347.8 | 359.2 | 4884 |
| VLA-Adapter | 1 | 224 | 1401.0 | 1415.1 | 1415.5 | 1423.5 | 826.7 | 2707 |
| GR00T N1.6 | 1 | 224 | 1452.9 | 1481.3 | 1476.3 | 1503.6 | 433.5 | 4525 |
| GR00T N1.5 | 1 | 224 | 1634.5 | 1677.9 | 1679.9 | 1691.7 | 432.5 | 3500 |
| Evo-1 | 1 | 448 | 3301.4 | 3390.8 | 3372.8 | 3480.4 | 1661.8 | 1432 |
| π0 | 2 | 224 | 4912.2 | 5045.5 | 5023.6 | 5173.8 | 848.6 | 5354 |
| π0.5 | 2 | 224 | 4941.7 | 5056.7 | 5072.3 | 5112.6 | 867.0 | 5657 |
| MolmoAct2 | 2 | 256 | 7637.5 | 7717.2 | 7704.8 | 7798.1 | 3.6 | 8700 |
| OpenVLA-OFT | 1 | 224 | 7661.1 | 8079.7 | 8056.3 | 8328.8 | 831.1 | 14797 |
| Cosmos3 Policy | 2 | 256 | 41351.4 | 41576.2 | 41563.7 | 41780.1 | 182.0 | 6290 |

### Fastest configuration: ggml CPU backend

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 47.7 | 52.2 | 52.6 | 53.8 | 6.0 | 622 | - |
| ACT | *(defaults)* | 79.2 | 80.5 | 80.1 | 82.7 | - | 220 | - |
| TurboVLA | *(defaults)* | 165.8 | 168.1 | 167.7 | 171.7 | - | 855 | - |
| VLA-JEPA | `--weight-dtype f16 --flash-attn` | 672.2 | 711.3 | 708.9 | 728.4 | 224.8 | 3821 | -32% |
| GR00T N1.7 | `--weight-dtype f16 --flash-attn` | 893.9 | 918.1 | 917.6 | 937.4 | 228.6 | 4883 | -31% |
| SmolVLA | `--weight-dtype f16 --flash-attn` | 976.4 | 1000.0 | 1002.3 | 1013.8 | 559.8 | 1046 | -27% |
| GR00T N1.6 | `--weight-dtype f16 --flash-attn` | 1015.1 | 1036.9 | 1030.2 | 1074.7 | 285.2 | 4524 | -30% |
| VLA-Adapter | `--weight-dtype f16 --flash-attn` | 1038.6 | 1071.5 | 1073.8 | 1085.1 | 629.6 | 2703 | -24% |
| GR00T N1.5 | `--weight-dtype f16` | 1189.7 | 1233.0 | 1221.6 | 1276.3 | 317.8 | 3495 | -27% |
| Evo-1 | `--weight-dtype f16 --flash-attn` | 2526.7 | 2595.0 | 2589.6 | 2677.4 | 1206.1 | 1368 | -23% |
| π0 | `--weight-dtype f16` | 3771.1 | 3983.5 | 3988.5 | 4025.0 | 639.3 | 5345 | -21% |
| π0.5 | `--weight-dtype f16 --flash-attn` | 3888.2 | 3912.1 | 3905.9 | 3926.3 | 641.5 | 5658 | -23% |
| OpenVLA-OFT | `--weight-dtype f16 --flash-attn` | 5423.9 | 5811.0 | 5856.0 | 6015.0 | 618.2 | 14797 | -28% |
| MolmoAct2 | `--weight-dtype f16 --flash-attn` | 5891.3 | 6052.6 | 6041.8 | 6199.5 | 3.8 | 8688 | -22% |
| Cosmos3 Policy | `--weight-dtype f16` | 30954.8 | 31347.1 | 31368.9 | 31482.0 | 187.6 | 6285 | -25% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 52.1 | 51.1 | 51.5 | 51.4 | 49.7 | 51.5 | 50.9 | 51.9 |
| ACT | 79.1 | 81.1 | 80.0 | 79.7 | 87.7 | 85.5 | 81.0 | 80.7 |
| TurboVLA | 180.7 | 171.0 | 179.7 | 170.0 | 254.3 | 240.7 | 196.1 | 182.4 |
| VLA-JEPA | 1043.1 | 1016.3 | 1045.8 | 990.5 | 1045.8 | 999.7 | 759.0 | 705.9 |
| SmolVLA | 1384.9 | 1305.3 | 1394.4 | 1311.3 | 1401.4 | 1343.0 | 1094.8 | 1016.1 |
| GR00T N1.7 | 1331.4 | 1272.6 | 1319.5 | 1280.1 | 1320.2 | 1284.6 | 945.1 | 905.8 |
| VLA-Adapter | 1428.8 | 1413.1 | 1413.6 | 1412.7 | 1410.2 | 1414.0 | 1094.4 | 1077.2 |
| GR00T N1.6 | 1482.2 | 1454.5 | 1471.3 | 1433.5 | 1478.1 | 1438.1 | 1104.8 | 1040.8 |
| GR00T N1.5 | 1669.0 | 1651.6 | 1689.2 | 1644.7 | 1660.2 | 1621.8 | 1191.1 | 1234.5 |
| Evo-1 | 3532.8 | 3356.9 | 3460.4 | 3313.5 | 3484.8 | 3292.8 | 2786.8 | 2630.9 |
| π0 | 5181.8 | 5276.0 | 5137.5 | 5194.9 | 5156.2 | 5148.2 | 4018.5 | 4059.3 |
| π0.5 | 5140.1 | 5085.7 | 5041.5 | 5075.6 | 5072.7 | 5046.7 | 4013.1 | 3924.4 |
| MolmoAct2 | 8295.2 | 8092.8 | 8224.2 | 7991.6 | 8176.4 | 7945.0 | 6212.8 | 5875.7 |
| OpenVLA-OFT | 8042.6 | 7872.2 | 7861.0 | 7785.3 | 7788.3 | 7756.1 | 5768.8 | 5620.6 |
| Cosmos3 Policy | 42200.0 | 42352.2 | 41726.8 | 42374.4 | 41827.1 | 42189.1 | 30834.4 | 31552.9 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20). Before each process the package cools to 50 °C and then idles for 10 s. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. The processes start cool, so on the CPU sections they can run faster than the full protocol's rows, which ran back to back.

**Package W** is the CPU package's RAPL power as `turbostat` reports it (`PkgWatt`, every 0.5 s): the CPU cores, the iGPU, the NPU and the rest of the SoC, but not the DRAM or the rest of the laptop. **GPU W** is `turbostat`'s `GFXWatt`, a part of Package W. **Max °C** is the hottest package temperature (`PkgTmp`). **GPU MHz** is the median of the xe driver's `act_freq` (every 0.25 s) while the process kept the GPU busy, and **GPU busy %** is the process's busiest engine from the `fdinfo` `drm-cycles` counters. **NPU MHz** and **NPU busy %** come from the intel_vpu driver's `npu_current_frequency_mhz` and `npu_busy_time_us`. **P-core MHz** and **E-core MHz** are busy-weighted means of `turbostat`'s per-CPU `Bzy_MHz`, and **P / E busy %** is the mean `Busy%` over the 4 P-cores and the 8 E-cores (the 4 low-power E-cores stay idle). **PL1 W** is the long-term power limit, which `thermald` lowers when the package runs hot: its mean over the timed calls, and its lowest reading when it dropped. **Limit** is the core performance-limit reason (MSR `0x64F`) that was set for more than half of the samples.

**Package idle:** 2.2 W (the mean of the 10 s idle windows).

### Arc B390 iGPU (OpenVINO GPU plugin)

| Model | mean ms | Package W | p95 W | J / call | GPU W | Max °C | GPU MHz | GPU busy % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 7.5 | 35.0 | 35.1 | 0.26 | 25.9 | 72 | 2500 | 99 |
| TurboVLA | 27.8 | 32.9 | 33.1 | 0.91 | 24.0 | 70 | 2500 | 100 |
| GR00T N1.5 | 106.8 | 29.1 | 30.5 | 3.11 | 18.4 | 100 | 2500 | 99 |
| VLA-JEPA | 110.4 | 29.1 | 29.5 | 3.22 | 18.3 | 69 | 2500 | 99 |
| GR00T N1.6 | 111.8 | 24.7 | 25.4 | 2.76 | 13.0 | 100 | 2500 | 98 |
| GR00T N1.7 | 114.4 | 24.0 | 24.2 | 2.74 | 12.2 | 100 | 2500 | 97 |
| VLA-Adapter | 163.2 | 31.9 | 32.5 | 5.21 | 22.4 | 71 | 2500 | 99 |
| SmolVLA | 169.0 | 27.6 | 27.8 | 4.66 | 17.4 | 80 | 2500 | 98 |
| π0.5 | 180.4 | 30.7 | 31.9 | 5.55 | 19.4 | 100 | 2500 | 97 |
| Evo-1 | 539.2 | 28.3 | 29.1 | 15.26 | 18.7 | 76 | 2500 | 99 |
| π0 | 586.7 | 33.2 | 35.0 | 19.48 | 23.8 | 82 | 2500 | 97 |
| MolmoAct2 | 1216.6 | 30.6 | 34.7 | 37.17 | 21.3 | 100 | 2500 | 97 |
| OpenVLA-OFT | 1237.3 | 29.9 | 32.4 | 37.04 | 20.7 | 96 | 2500 | 98 |
| Cosmos3 Policy | 2743.4 | 20.7 | 30.2 | 56.92 | 12.0 | 100 | 2500 | 99 |

### Arc B390 iGPU (SYCL)

| Model | mean ms | Package W | p95 W | J / call | GPU W | Max °C | GPU MHz | GPU busy % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 15.8 | 25.4 | 25.5 | 0.40 | 15.9 | 78 | 2500 | 100 |
| ACT | 21.3 | 29.4 | 29.6 | 0.63 | 20.8 | 69 | 2500 | 100 |
| TurboVLA | 24.8 | 30.4 | 30.5 | 0.75 | 21.6 | 76 | 2500 | 100 |
| SmolVLA | 61.2 | 28.2 | 28.6 | 1.73 | 17.1 | 87 | 2500 | 100 |
| VLA-Adapter | 62.0 | 29.3 | 29.6 | 1.82 | 18.9 | 87 | 2500 | 100 |
| GR00T N1.5 | 99.8 | 27.1 | 27.3 | 2.70 | 16.8 | 82 | 2500 | 100 |
| VLA-JEPA | 100.4 | 26.7 | 26.8 | 2.68 | 15.4 | 92 | 2500 | 100 |
| GR00T N1.6 | 104.9 | 25.2 | 25.4 | 2.65 | 13.9 | 84 | 2500 | 100 |
| GR00T N1.7 | 175.3 | 25.5 | 25.8 | 4.48 | 13.1 | 99 | 2500 | 100 |
| π0 | 266.5 | 28.3 | 28.8 | 7.54 | 18.1 | 92 | 2500 | 100 |
| Evo-1 | 266.6 | 27.1 | 27.4 | 7.24 | 17.3 | 93 | 2500 | 100 |
| π0.5 | 272.0 | 29.9 | 30.6 | 8.14 | 19.8 | 85 | 2500 | 100 |
| OpenVLA-OFT | 434.7 | 28.0 | 28.4 | 12.16 | 18.4 | 86 | 2500 | 98 |
| MolmoAct2 | 878.0 | 26.0 | 28.2 | 22.84 | 15.3 | 100 | 2500 | 100 |
| Cosmos3 Policy | 2661.8 | 28.2 | 28.4 | 75.03 | 18.9 | 83 | 2500 | 99 |

Both GPU paths run the B390 at its 2500 MHz maximum for every model, with the GPU busy 97-100% of the time, and the package draws 24-35 W (21 W for Cosmos3 Policy on the OpenVINO GPU plugin, below). SYCL costs less energy per call than the OpenVINO GPU plugin for every model but π0.5, GR00T N1.7, ACT and Cosmos3 Policy, mostly because it is faster.

### AI Boost NPU (OpenVINO NPU plugin)

| Model | mean ms | Package W | p95 W | J / call | Max °C | NPU MHz | NPU busy % |
|---|--:|--:|--:|--:|--:|--:|--:|
| ACT | 6.2 | 17.4 | 18.9 | 0.11 | 60 | 2050 | 81 |
| TurboVLA | 23.7 | 15.8 | 15.9 | 0.37 | 58 | 2050 | 97 |
| VLA-JEPA | 93.0 | 19.1 | 19.2 | 1.77 | 61 | 2050 | 96 |
| VLA-Adapter | 124.4 | 17.7 | 17.9 | 2.20 | 61 | 2050 | 98 |
| GR00T N1.5 | 135.2 | 19.9 | 20.2 | 2.69 | 65 | 2050 | 97 |
| GR00T N1.7 | 146.3 | 17.9 | 18.1 | 2.61 | 100 | 2050 | 97 |
| SmolVLA | 157.0 | 16.1 | 16.5 | 2.53 | 62 | 2050 | 96 |
| GR00T N1.6 | 163.2 | 17.4 | 17.6 | 2.84 | 90 | 2050 | 98 |
| Evo-1 | 254.7 | 18.6 | 18.8 | 4.75 | 64 | 2050 | 98 |
| OpenVLA-OFT | 410.5 | 25.7 | 26.3 | 10.54 | 100 | 2050 | 97 |
| π0.5 | 413.6 | 19.9 | 20.3 | 8.22 | 97 | 2050 | 98 |
| π0 | 416.2 | 19.9 | 20.3 | 8.27 | 96 | 2050 | 98 |
| Cosmos3 Policy | 3482.3 | 18.8 | 19.0 | 65.43 | 100 | 2050 | 99 |

The NPU sits at 2050 MHz and is busy 96-98% of the time (81% for ACT, whose calls are too short to fill it). The package draws 16-26 W, and the NPU uses the least energy per call of the three accelerators for VLA-JEPA, Evo-1, GR00T N1.7, OpenVLA-OFT, TurboVLA and ACT. A few rows reach 90-100 °C on a short peak while their mean package power stays at 17-26 W.

### OpenVINO CPU plugin

| Model | mean ms | Package W | p95 W | J / call | Max °C | P-core MHz | E-core MHz | P / E busy % | PL1 W | Limit |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 79.7 | 33.6 | 34.2 | 2.68 | 98 | 4417 | 3161 | 96 / 1 | 41 (min 38.2) | - |
| TurboVLA | 231.4 | 34.6 | 36.3 | 8.00 | 99 | 4357 | 3389 | 98 / 0 | 36 (min 29.2) | PL1 |
| VLA-JEPA | 1249.8 | 34.7 | 36.9 | 43.40 | 100 | 4373 | 3390 | 99 / 0 | 35 (min 33.8) | PL1 |
| VLA-Adapter | 1643.1 | 33.3 | 36.0 | 54.78 | 99 | 4317 | 3424 | 98 / 0 | 33 (min 29.2) | PL1 |
| SmolVLA | 1659.0 | 33.9 | 36.4 | 56.22 | 100 | 4353 | 3418 | 98 / 0 | 35 (min 29.2) | PL1 |
| GR00T N1.7 | 1859.4 | 33.9 | 34.6 | 62.99 | 100 | 4440 | 3341 | 98 / 0 | 44 (min 38.2) | - |
| GR00T N1.6 | 2055.8 | 33.8 | 35.2 | 69.43 | 100 | 4438 | 3396 | 98 / 0 | 43 (min 33.8) | - |
| GR00T N1.5 | 2216.7 | 33.4 | 36.5 | 74.08 | 100 | 4328 | 3394 | 99 / 0 | 35 (min 29.2) | PL1 |
| Evo-1 | 4121.2 | 34.5 | 37.2 | 142.27 | 100 | 4388 | 3422 | 99 / 0 | 41 (min 33.8) | - |
| π0.5 | 6932.2 | 30.7 | 33.7 | 212.52 | 100 | 4159 | 3330 | 99 / 0 | 31 (min 24.8) | PL1 |
| π0 | 6972.6 | 30.7 | 33.8 | 214.38 | 100 | 4173 | 3361 | 99 / 0 | 31 (min 24.8) | PL1 |
| MolmoAct2 | 10514.4 | 30.6 | 35.7 | 321.90 | 100 | 4146 | 3354 | 98 / 0 | 31 (min 24.8) | PL1 |
| OpenVLA-OFT | 11000.1 | 29.9 | 33.1 | 328.65 | 100 | 4069 | 3318 | 99 / 0 | 30 (min 24.8) | PL1 |
| Cosmos3 Policy | 55440.9 | 26.8 | 29.2 | 1483.32 | 100 | 3954 | 2847 | 99 / 0 | 27 (min 22.5) | PL1 |

### ggml CPU backend

| Model | mean ms | Package W | p95 W | J / call | Max °C | P-core MHz | E-core MHz | P / E busy % | PL1 W | Limit |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 50.1 | 47.3 | 48.4 | 2.37 | 94 | 4426 | 3161 | 61 / 69 | 45 | - |
| ACT | 72.8 | 45.0 | 51.7 | 3.27 | 94 | 3837 | 3009 | 69 / 72 | 45 (min 42.8) | PL1 |
| TurboVLA | 168.4 | 44.3 | 45.1 | 7.47 | 88 | 3631 | 2708 | 82 / 89 | 45 | PL1 |
| VLA-JEPA | 984.9 | 44.3 | 47.1 | 43.66 | 90 | 3872 | 3166 | 89 / 84 | 45 | PL1 |
| GR00T N1.7 | 1226.0 | 44.8 | 52.6 | 54.96 | 98 | 3972 | 3206 | 88 / 81 | 45 (min 42.8) | PL1 |
| VLA-Adapter | 1272.3 | 44.7 | 45.7 | 56.86 | 89 | 3826 | 3143 | 89 / 89 | 45 | PL1 |
| GR00T N1.6 | 1364.6 | 44.2 | 46.5 | 60.33 | 90 | 3924 | 3197 | 88 / 83 | 45 | PL1 |
| SmolVLA | 1382.3 | 44.5 | 50.9 | 61.54 | 99 | 3862 | 3140 | 87 / 86 | 45 (min 42.8) | PL1 |
| GR00T N1.5 | 1539.3 | 44.7 | 46.5 | 68.77 | 95 | 3858 | 3157 | 90 / 88 | 45 | PL1 |
| Evo-1 | 3124.6 | 44.7 | 46.3 | 139.63 | 94 | 3803 | 3123 | 87 / 89 | 45 | PL1 |
| π0.5 | 4582.1 | 44.6 | 46.0 | 204.58 | 96 | 3763 | 3038 | 94 / 94 | 45 (min 42.8) | PL1 |
| π0 | 4673.2 | 44.6 | 46.6 | 208.25 | 98 | 3781 | 3053 | 94 / 92 | 45 (min 42.8) | PL1 |
| OpenVLA-OFT | 7511.8 | 43.6 | 45.7 | 327.31 | 100 | 3709 | 2945 | 96 / 97 | 44 (min 36) | PL1 |
| MolmoAct2 | 7904.4 | 42.3 | 46.0 | 334.57 | 100 | 3698 | 2935 | 92 / 93 | 43 (min 36) | PL1 |
| Cosmos3 Policy | 41727.1 | 34.2 | 37.8 | 1428.78 | 99 | 3325 | 2650 | 94 / 96 | 34 (min 29.2) | PL1 |

OpenVINO's CPU plugin runs on the 4 P-cores only and leaves the E-cores idle. Those 4 cores reach 98-100 °C within the 30 s, and `thermald` holds PL1 at 27-44 W on average, so the package draws 27-35 W. ggml's CPU backend uses the P- and E-cores together and runs at the 45 W limit (PL1 is the limit reason for every model but Octo-Small). Cosmos3 Policy's 42 s calls are the exception: `thermald` lowered PL1 to 34 W on average (29 W at its lowest). It is faster for every model, at about the same energy per call.

## Not run

### Arc B390 iGPU (OpenVINO GPU plugin)

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it:

  ```text
  vla(bitvla): int2-packed GGUF requires a CUDA build (VLA_BITVLA_CUDA_KERNELS); use the bf16 GGUF for CPU.
  ```
- **Octo-Small**: not supported on OpenVINO (the README's support matrix lists it as planned). The translator has no conversion for GroupNorm:

  ```text
  GGML OpenVINO backend ov::Exception: Check 'it != m_translator_map.end()' failed at openvino/translate_session.cpp:322:
  FrontEnd API failed with OpConversionFailure:
  Translation for operation type GGML_OP_GROUP_NORM is not implemented.
  vla(octo): obs tokenizer graph compute failed (-1)
  ```

### Arc B390 iGPU (SYCL)

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it.

### AI Boost NPU (OpenVINO NPU plugin)

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it.
- **Octo-Small**: not supported on OpenVINO. It fails on the NPU with the same GroupNorm error as on the GPU.
- **MolmoAct2**: did not finish compiling. A single-call trial was stopped after an hour, still in the NPU compiler.

### OpenVINO CPU plugin

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it.
- **Octo-Small**: not supported on OpenVINO. It fails on the CPU plugin with the same GroupNorm error as on the GPU.

### ggml CPU backend

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it.

## Notes

OpenVINO compiles each graph on the first predict. The warmup calls absorb it, so none of the latencies above include it, but a process waits for it before its first action. Process wall time minus the 23 calls gives an upper bound on load plus compile, since it also counts reading the GGUF:

| | GPU plugin | NPU plugin | ggml CPU build (no compile) |
|---|--:|--:|--:|
| ACT | 1-2 s | 2 s | under 1 s |
| TurboVLA | 3-4 s | 9-10 s | 1-2 s |
| VLA-JEPA, VLA-Adapter, GR00T N1.5-N1.7 | 12-31 s | 73-131 s | 3-14 s |
| Evo-1 | 27-29 s | 183-185 s | 1-2 s |
| SmolVLA | 34 s | 396-397 s | 1-2 s |
| π0, π0.5 | 39-76 s | 518-563 s | 9-19 s |
| OpenVLA-OFT | 66-115 s | 842-852 s | 44-86 s |
| Cosmos3 Policy | 20-27 s | 154-155 s | 10-12 s |
| MolmoAct2 | 749-754 s | over 1 h (not run) | 18-19 s |

Do not set `GGML_OPENVINO_CACHE_DIR` to skip the compile; [`docs/backend/ov.md`](../backend/ov.md) explains why.

π0's F32 default on the GPU cost 2.5x in the previous round (`a83bcad`, llama.cpp `b11223`, PL1 25 W). With `GGML_OPENVINO_GPU_PRECISION=f16`, π0 ran at 254.6 ms mean (min 253.6) against 625.1 ms, with 15556 MiB of device buffers against 25056, but its gripper then flips early on some inputs (below). [`docs/backend/ov.md`](../backend/ov.md) explains why π0 needs F32 there.

A latency is not a correctness check. π0 is the one arch [`docs/backend/ov.md`](../backend/ov.md) lists as wrong on the NPU, so in the previous round we compared its actions on 48 fixed inputs (2 views, 16-token prompts) with the ggml CPU build at F32 weights. On the GPU, at its F32 default, dims 0-5 are within 7.3e-4 and the gripper changes sign at the same step as the reference in all 48 chunks. On the NPU, dims 0-5 are within 3.7e-2 (median 8.3e-3), and in 1 of the 48 chunks the gripper flips one step early, a max|Δ| of 2.0. The GPU at F16 does the same: 2.8e-2 on dims 0-5 and one chunk in 48 with an early flip. The NPU has no F32 mode, so π0 is still not one to run there.

MolmoAct2 and Cosmos3 Policy were checked in this round on 16 inputs (2 views, 16-token prompts) against the ggml CPU build at F32 weights. The table gives the largest error over the real action dims (MolmoAct2's first 7 of 32; all 10 of Cosmos3 Policy's), across the 16 action chunks. None has a flipped gripper, and all are in line with CUDA (3.5e-3 and 5.3e-3 on the RTX 3090):

| | SYCL | GPU plugin | NPU plugin | OpenVINO CPU plugin | ggml CPU (bf16) |
|---|--:|--:|--:|--:|--:|
| MolmoAct2 | 5.3e-3 | 5.4e-5 | not run | 5.3e-5 | 2.5e-3 |
| Cosmos3 Policy | 7.9e-3 | 1.5e-2 | 1.9e-2 | 5.7e-6 | 5.9e-3 |

The chip runs under a 45 W long-term power limit, and `thermald --adaptive` lowers it when the package runs hot. A reading every 10 s found PL1 at 45 W for 87% of the SYCL section, 96% of the OpenVINO GPU section and 90% of the NPU section (whose long compiles load the CPU), but only 26% of the OpenVINO CPU section and 14% of the ggml CPU section. There the package's median temperature was 94-95 °C and PL1 dropped as low as 22 W. At the end of the SYCL, ggml CPU and OpenVINO CPU sections it read 42.75, 33.75 and 38.25 W over a 1 s window. The first timed calls of a process can run at boost power, so on the CPU sections read `mean` or `p50` for sustained latency.

Against llama.cpp `b11223` at the same 45 W limit (a full round at `a83bcad` on 10-11 November 2026, not published), only the OpenVINO GPU plugin moved by more than run-to-run noise. Its default means are lower by 22% for SmolVLA (215.8 to 169.1 ms), 21% for π0.5 (228.4 to 180.1 ms), 11-12% for GR00T N1.6 and N1.7, 4-5% for GR00T N1.5, VLA-JEPA and VLA-Adapter, and 2-3% for π0, Evo-1 and TurboVLA; OpenVLA-OFT is unchanged. SYCL, the NPU and the OpenVINO CPU plugin stay within 2.2%, either way. The ggml CPU backend moves between -6% and +4% with no pattern (TurboVLA -9%), as its processes do from run to run (below). Against this report's previous version, which ran at PL1 25 W, the two CPU sections gain mostly from the higher power limit.

On the ggml CPU backend, Octo-Small and TurboVLA run at one of two speeds, set by the machine's state rather than by the code. In the previous round, an alternating A/B against `450992c`, the commit of the September 2026 report, gave 49.9 ms and 160.8 ms in `450992c`'s first round, and 58.5-59.3 ms and 227.6-228.6 ms in every later round of either commit. This round's TurboVLA processes gave 168.1, 170.9 and 179.8 ms.

The 2D im2col fold costs VLA-Adapter about 7% on the OpenVINO CPU plugin. In the previous round, the same binary with `GGML_OPENVINO_FUSE_CONV2D=0` ran in 1703.9 ms (vision 973.9 ms), against 1827.8 and 1099.8 ms with the fold. Since llama.cpp `v1.0.0` the fold is upstream's `FuseToConv`, which has no off switch. VLA-Adapter's 1749.7 ms here matches the 45 W `b11223` round's 1748.6 ms, so the cost is likely still there; it was not re-measured.

Some rows have more than 2% spread between processes. The reported row is always the process with the lowest mean:

- SYCL and the NPU stayed within 2% for every row.
- Cosmos3 Policy on the OpenVINO GPU plugin changes speed from call to call, between 1.5 s and 4.8 s, in every process and with every flag set. Its three processes gave means of 2369.1, 2322.6 and 2517.3 ms with the same 1.50 s minimum, and the re-run of `--weight-dtype f16` 2645.1, 1954.7 and 2940.3 ms. Its row and its `vs defaults` figure are therefore noisy; the minimum is the stable number. In its power run the package drew 21 W at 99% GPU busy, less than for any other GPU row.
- On the OpenVINO GPU plugin, π0's processes gave 756.8, 586.9 and 586.5 ms, and OpenVLA-OFT's 1238.6, 1207.4 and 1705.6 ms. These two hold 25055 and 42611 MiB of device buffers out of 62 GiB of shared RAM. GR00T N1.5 runs at one of two speeds: its processes gave 100.0, 121.8 and 145.1 ms, and its screen 175.2 ms at the defaults against 98.1 ms with `--flash-attn`, but the re-run of `--flash-attn` gave 183.6, 180.9 and 176.5 ms. GR00T N1.6 gave 116.7, 119.1 and 110.3 ms, and Evo-1 555.4, 549.5 and 567.4 ms. Of the re-runs, Evo-1 with `--flash-attn` gave 464.9, 466.3 and 442.6 ms, and OpenVLA-OFT 1487.2, 1107.4 and 1263.4 ms.
- On the OpenVINO CPU plugin, SmolVLA gave 1662.1, 1707.3 and 1719.6 ms, π0.5 7158.2, 7576.1 and 7210.9 ms, and ACT 81.9, 86.6 and 84.7 ms.
- On the ggml CPU backend, most rows spread 1-3% between processes, TurboVLA 7% (above), and MolmoAct2 8% (7717.2, 8061.5 and 8318.3 ms, slower with each of the back-to-back processes). Of the re-runs, VLA-JEPA with `--weight-dtype f16 --flash-attn` gave 711.3, 741.0 and 758.2 ms, and OpenVLA-OFT 5811.0, 5942.1 and 5984.4 ms.

Three SYCL opt-ins, switched on by environment variable, are not in the tables above. They were measured in the previous round (`a83bcad`, llama.cpp `b11223`, PL1 25 W) with the report's protocol:

- GR00T N1.7 with `VLA_GR00T_N17_FUSE=1` runs at 114.0 ms mean (min 113.6), against 179.4 ms on the default graph. With `--weight-dtype bf16 --flash-attn` it runs at 111.6 ms.
- SmolVLA's W8A8 path, `VLA_SMOLVLA_W8A8=all` on its fused graph, runs at 52.3 ms mean (min 51.8), against 62.3 ms.
- π0.5 with `--act-dtype bf16` and `VLA_PI05_W8A8=all` runs at 99.6 ms mean (min 99.2), against 165.3 ms with bf16 activations alone. With `VLA_PI05_W4=expert` added it runs at 91.6 ms (min 91.0), with 2949 MiB of device buffers against 5669. At 48-token prompts the two are 101.2 and 92.6 ms.

SYCL's fused graphs are not bit-identical to the per-op graph that the escape hatches restore. We measured each model's error against the ggml CPU build at F32 on 48 paired inputs. The fused graph's error was larger by a factor of 1.45 for VLA-Adapter, 1.49 for SmolVLA, 1.86 for GR00T N1.6 and 2.79 for GR00T N1.5 (geometric mean of the per-input ratios). The largest single error was 4.4e-2, on GR00T N1.5, against 8.0e-3 on the per-op graph. These were measured on the same machine at PR #73's head.

`vla_core` links with `-fsycl-device-code-split=per_kernel` and the JIT option `-cl-fp32-correctly-rounded-divide-sqrt` (PR #33). Both are link options, so they also apply to ggml-sycl's kernels in the same binary.

## Reproducing

```bash
# OpenVINO build: iGPU, NPU and OpenVINO CPU plugin
source <openvino 2026.4>/setupvars.sh
cmake -S . -B build-ov -G Ninja -DGGML_OPENVINO=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-ov -j

# one row, for example SmolVLA
GGML_OPENVINO_DEVICE=GPU ./build-ov/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
ZE_ENABLE_ALT_DRIVERS=/lib/x86_64-linux-gnu/libze_intel_npu.so.1 GGML_OPENVINO_DEVICE=NPU \
  ./build-ov/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
GGML_OPENVINO_DEVICE=CPU ./build-ov/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# SYCL build: Arc B390 iGPU
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl -G Ninja -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build-sycl -j
# compute runtime 26.22 + Level Zero loader 1.16.1: Level Zero crashes, use OpenCL
export UR_ADAPTERS_FORCE_LOAD=/opt/intel/oneapi/compiler/2026.1/lib/libur_adapter_opencl.so.0
export ONEAPI_DEVICE_SELECTOR=opencl:gpu
./build-sycl/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
# GR00T and Octo also need their env (see Model configuration), for example:
VLA_GR00T_EMBODIMENT=libero_sim ./build-sycl/vla-bench --ckpt gr00tn1d7-libero-object.gguf --images 1 --size 256 --warmup 3 --reps 20

# ggml CPU backend
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpu -j
./build-cpu/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
