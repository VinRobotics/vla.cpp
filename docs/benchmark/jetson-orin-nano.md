# Jetson Orin Nano Super (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | NVIDIA Jetson Orin Nano Developer Kit (Super), 1024-core Ampere GPU (sm_87), 8 GB LPDDR5 unified (7.4 GiB visible) |
| Host CPU | 6-core Arm Cortex-A78AE |
| Power mode | `MAXN_SUPER` (nvpmodel 2) with `jetson_clocks` on (GPU locked at 1020 MHz, EMC at 3199 MHz, CPU at 1728 MHz), CPU governor `performance` |
| OS | JetPack 6.2.2 (L4T R36.5), Ubuntu 22.04.5 |
| Toolkit | CUDA 12.6, GCC 11.4 |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:41 to 2026-12-06 00:28 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 18:58 to 18:58 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

Memory is unified, and `nvidia-smi` reports no per-process usage on Jetson. The CUDA buffers are mapped into the process, so **Peak RSS** (`getrusage`) counts them together with host memory, and it is the process's whole footprint. VLA-JEPA, for example, peaks at 4403 MiB here. On the RTX 3090 the same model takes 4138 MiB of VRAM plus 634 MiB of host RSS.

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
| BitVLA | `bitvla-libero-gguf` (int2`) | 1 | 224 | 16 | 8 | 7 | parallel decoding | 1 |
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

## Latency and memory

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 25.3 | 25.3 | 25.3 | 25.4 | 3.1 | 1004 |
| ACT | 1 | 640 x 480 | 28.6 | 28.6 | 28.6 | 28.6 | - | 487 |
| TurboVLA | 2 | 256 | 66.1 | 67.0 | 66.7 | 67.7 | - | 1290 |
| VLA-JEPA | 1 | 256 | 113.2 | 114.2 | 114.0 | 115.1 | 36.6 | 4403 |
| BitVLA | 1 | 224 | 164.2 | 164.2 | 164.3 | 164.3 | 31.5 | 2200 |
| VLA-Adapter | 1 | 224 | 174.8 | 175.5 | 175.4 | 176.2 | 89.5 | 3735 |
| GR00T N1.7 | 1 | 256 | 176.9 | 177.2 | 177.1 | 177.5 | - | 5445 |
| GR00T N1.6 | 1 | 224 | 194.8 | 194.9 | 194.9 | 195.1 | 45.2 | 5110 |
| GR00T N1.5 | 1 | 224 | 210.2 | 210.9 | 210.7 | 211.7 | 45.1 | 4131 |
| SmolVLA | 2 | 512 | 320.0 | 320.5 | 320.5 | 321.0 | 156.4 | 2558 |
| π0 | 2 | 224 | 617.5 | 619.7 | 619.7 | 620.5 | 89.6 | 6101 |
| π0.5 | 2 | 224 | 622.9 | 624.0 | 623.9 | 624.5 | 89.2 | 6088 |
| Evo-1 | 1 | 448 | 659.1 | 660.0 | 660.0 | 660.7 | 301.0 | 2061 |

### Fastest configuration

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`;
- `--act-dtype bf16 --flash-attn`, for π0 and Evo-1 on CUDA only.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention, bf16 activations and lower-precision weights can move the
action chunk. Success rates measured at the defaults therefore do not carry over
to these rows.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| ACT | `--weight-dtype f16 --flash-attn` | 24.8 | 24.9 | 24.9 | 24.9 | - | 421 | -13% |
| Octo-Small | *(defaults)* | 25.3 | 25.3 | 25.3 | 25.4 | 3.1 | 1004 | - |
| TurboVLA | `--weight-dtype bf16` | 46.6 | 46.7 | 46.6 | 46.7 | - | 1015 | -30% |
| VLA-JEPA | `--flash-attn` | 108.9 | 109.2 | 109.2 | 109.5 | 34.2 | 4388 | -4% |
| BitVLA | *(defaults)* | 164.2 | 164.2 | 164.3 | 164.3 | 31.5 | 2200 | - |
| VLA-Adapter | *(defaults)* | 174.8 | 175.5 | 175.4 | 176.2 | 89.5 | 3735 | - |
| GR00T N1.7 | *(defaults)* | 176.9 | 177.2 | 177.1 | 177.5 | - | 5445 | - |
| GR00T N1.6 | *(defaults)* | 194.8 | 194.9 | 194.9 | 195.1 | 45.2 | 5110 | - |
| GR00T N1.5 | `--weight-dtype bf16 --flash-attn` | 199.9 | 200.2 | 200.1 | 200.3 | 42.1 | 4119 | -5% |
| SmolVLA | `--mm-prec default` | 270.0 | 270.7 | 270.4 | 271.6 | 157.1 | 1810 | -16% |
| π0 | *(defaults)* | 617.5 | 619.7 | 619.7 | 620.5 | 89.6 | 6101 | - |
| π0.5 | *(defaults)* | 622.9 | 624.0 | 623.9 | 624.5 | 89.2 | 6088 | - |
| Evo-1 | `--flash-attn` | 631.1 | 632.1 | 631.9 | 633.0 | 273.0 | 2092 | -4% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--act-dtype bf16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 25.5 | 25.4 | 25.4 | 25.4 | 25.4 | 25.4 | 25.4 | 25.3 |  |
| ACT | 28.6 | 26.3 | 28.6 | 26.3 | 27.4 | 25.1 | 27.2 | 24.9 |  |
| TurboVLA | 68.0 | 72.9 | 68.3 | 72.6 | 47.0 | 51.3 | 49.4 | 53.8 |  |
| VLA-JEPA | 114.1 | 110.2 | 113.8 | 110.9 | 113.0 | 110.7 | 133.3 | 131.2 |  |
| BitVLA | 164.2 | 164.5 | 164.1 | 164.3 | 164.2 | 164.4 | 164.3 | 164.5 |  |
| VLA-Adapter | 179.8 | 180.3 | 179.1 | 180.4 | 179.3 | 179.9 | 263.2 | 263.7 |  |
| GR00T N1.7 | 178.7 | 176.6 | 177.6 | 176.2 | 178.2 | 174.0 | 201.2 | 198.4 |  |
| GR00T N1.6 | 195.7 | 192.5 | 195.8 | 191.9 | 195.7 | 192.6 | 222.3 | 218.8 |  |
| GR00T N1.5 | 213.1 | 204.4 | 211.2 | 203.3 | 213.5 | 202.9 | 242.5 | 229.2 |  |
| SmolVLA | 320.8 | 337.1 | 270.6 | 286.0 | 389.3 | 405.7 | 411.5 | 407.9 |  |
| π0 | 625.1 | 698.5 | 623.3 | 698.3 | 624.7 | 698.3 | 696.5 | 659.6 | 695.7 |
| π0.5 | 626.7 | 625.7 | 624.3 | 625.3 | 625.3 | 625.3 | 701.2 | 701.0 |  |
| Evo-1 | 660.9 | 633.5 | 660.8 | 634.0 | 662.3 | 634.3 | 714.1 | 669.1 | 724.1 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**Board W** is the module's input rail (`VDD_IN` from `tegrastats`, every 0.1 s; the INA3221 averages over about 1 s), so it includes the CPU, memory and SoC as well as the GPU. **CPU+GPU+CV W** and **SoC W** are the `VDD_CPU_GPU_CV` and `VDD_SOC` rails within it. **Max Tj** is the hottest junction temperature `tegrastats` reports, and **GPU MHz** the median GPU clock from devfreq.

**Device idle:** 6.5 W.

| Model | mean ms | Board W | p95 W | J / call | CPU+GPU+CV W | SoC W | Max Tj °C | GPU MHz | GPU util % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 25.4 | 17.2 | 17.3 | 0.44 | 7.8 | 4.4 | 61 | 1020 | 95 |
| ACT | 28.6 | 16.1 | 16.2 | 0.46 | 7.8 | 3.8 | 64 | 1020 | 96 |
| TurboVLA | 67.4 | 20.6 | 20.7 | 1.39 | 9.5 | 5.1 | 67 | 1020 | 97 |
| VLA-JEPA | 113.0 | 20.7 | 20.8 | 2.34 | 9.4 | 5.1 | 67 | 1020 | 96 |
| BitVLA | 164.3 | 16.4 | 16.4 | 2.69 | 8.6 | 3.4 | 66 | 1020 | 97 |
| VLA-Adapter | 175.8 | 19.9 | 20.0 | 3.49 | 9.8 | 4.5 | 69 | 1020 | 98 |
| GR00T N1.7 | 178.3 | 20.7 | 20.8 | 3.69 | 8.7 | 5.4 | 68 | 1020 | 98 |
| GR00T N1.6 | 195.5 | 20.3 | 20.4 | 3.96 | 8.7 | 5.1 | 68 | 1020 | 98 |
| GR00T N1.5 | 213.2 | 20.3 | 20.4 | 4.33 | 9.5 | 4.8 | 69 | 1020 | 97 |
| SmolVLA | 320.9 | 19.7 | 20.0 | 6.33 | 8.8 | 5.0 | 69 | 1020 | 98 |
| π0 | 627.2 | 19.2 | 19.4 | 12.07 | 8.9 | 4.6 | 69 | 1020 | 98 |
| π0.5 | 625.0 | 19.3 | 19.5 | 12.09 | 9.1 | 4.6 | 68 | 1020 | 98 |
| Evo-1 | 660.6 | 20.1 | 20.4 | 13.25 | 9.2 | 5.0 | 70 | 1020 | 99 |

## Not run

- **OpenVLA-OFT**: not attempted. Its 15.1 GB of weights do not fit in 8 GB of memory.
- **MolmoAct2**: not attempted. Its 10.1 GB of weights do not fit in 8 GB of memory.
- **Cosmos3 Policy**: does not fit. Its 6.3 GB of weights leave too little of the 7.4 GiB the board
  reports, and the kernel's out-of-memory killer ends the process while it loads (no swap).

## Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one row, for example SmolVLA
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
