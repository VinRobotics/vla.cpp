# Jetson AGX Orin 64GB (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | NVIDIA Jetson AGX Orin Developer Kit, 2048-core Ampere GPU (sm_87), 64 GB LPDDR5 unified |
| Host CPU | 12-core Arm Cortex-A78AE |
| Power mode | `MAXN` (nvpmodel 0) with `jetson_clocks` on (GPU locked at 1300 MHz, EMC at 3199 MHz, CPU at 2202 MHz), CPU governor `performance` |
| OS | JetPack 6.2 (L4T R36.4.3), Ubuntu 22.04.5 |
| Toolkit | CUDA 12.6, GCC 11.4 |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:43 to 2026-12-06 01:50 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 19:18 to 19:44 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags per model are under [Fastest configuration](#fastest-configuration) |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

The defaults run the bit-exact CUDA path
([backend/cuda.md](../backend/cuda.md#the-bit-exact-fast-path)): the actions are the same
bits as the plain ggml graph, so success rates measured at the defaults carry
over. The [comparison below](#against-1012c05), from the previous round,
re-measured `1012c05`, the commit before that path, with the same protocol.

Memory is unified, and `nvidia-smi` reports no per-process usage on Jetson.
The CUDA buffers are mapped into the process, so **Peak RSS** (`getrusage`)
counts them together with host memory, and it is the process's whole
footprint. (In the previous round, before the board was reinstalled,
`getrusage` did not count them, and the report used an `LD_PRELOAD` count of
`cudaMalloc` and `cuMemCreate` instead; those figures are in the comparison
below.)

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

## Latency

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately. GR00T N1.7 runs its vision tower inside the main graph
on this path, so it has no separate vision time either.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 11.5 | 11.5 | 11.5 | 11.5 | 1.6 | 1036 |
| ACT | 1 | 640 x 480 | 12.1 | 12.2 | 12.2 | 12.2 | - | 383 |
| TurboVLA | 2 | 256 | 25.8 | 25.8 | 25.8 | 25.9 | - | 1315 |
| VLA-JEPA | 1 | 256 | 55.8 | 55.8 | 55.8 | 55.9 | 17.2 | 4432 |
| BitVLA | 1 | 224 | 72.2 | 72.3 | 72.3 | 72.4 | 14.3 | 2232 |
| VLA-Adapter | 1 | 224 | 77.3 | 77.3 | 77.3 | 77.4 | 38.3 | 3764 |
| GR00T N1.7 | 1 | 256 | 91.9 | 92.0 | 92.0 | 92.0 | - | 5482 |
| GR00T N1.5 | 1 | 224 | 93.7 | 93.7 | 93.7 | 93.8 | 20.3 | 4172 |
| GR00T N1.6 | 1 | 224 | 99.0 | 99.0 | 99.0 | 99.1 | 20.4 | 5138 |
| SmolVLA | 2 | 512 | 157.2 | 157.6 | 157.4 | 158.5 | 68.3 | 2623 |
| π0.5 | 2 | 224 | 261.8 | 261.9 | 261.8 | 262.0 | 40.3 | 6125 |
| π0 | 2 | 224 | 263.2 | 263.4 | 263.3 | 263.5 | 40.1 | 6001 |
| Evo-1 | 1 | 448 | 289.9 | 290.0 | 290.0 | 290.1 | 119.3 | 2089 |
| OpenVLA-OFT | 1 | 224 | 294.9 | 295.0 | 295.0 | 295.0 | 39.8 | 15454 |
| MolmoAct2 | 2 | 256 | 692.8 | 693.0 | 693.0 | 693.1 | 6.7 | 9474 |
| Cosmos3 Policy | 2 | 256 | 6113.8 | 6116.2 | 6116.2 | 6117.0 | 32.4 | 7798 |

### Against `1012c05`

From the previous round (2026-10-22/23, `e6653e8`, llama.cpp `b11223`; not
re-measured here). The same protocol on `1012c05` (upstream `main` before the
bit-exact path), same board and build flags: mean latency at the defaults, and
the CUDA memory counted through `cudaMalloc` and `cuMemCreate`.
The fast path adds 0 to 207 MiB; the most relative to the model is Evo-1's
167 MiB (+12%).

| Model | `1012c05` ms | this branch ms | change | `1012c05` CUDA MiB | this branch CUDA MiB |
|---|--:|--:|--:|--:|--:|
| Octo-Small | 21.2-24.9 | 18.7-21.6 | noise | 545 | 554 |
| TurboVLA | 41.0 | 29.9 | -27% | 847 | 863 |
| VLA-JEPA | 97.7 | 61.4 | -37% | 3805 | 3890 |
| BitVLA | 134.2 | 80.0 | -40% | 1035 | 1037 |
| VLA-Adapter | 126.6 | 79.7 | -37% | 2692 | 2792 |
| GR00T N1.7 | 133.8 | 94.0 | -30% | 4860 | 4953 |
| GR00T N1.5 | 131.2 | 98.0 | -25% | 3470 | 3578 |
| GR00T N1.6 | 133.1 | 102.1 | -23% | 4505 | 4570 |
| SmolVLA | 216.3 | 165.2 | -24% | 1846 | 1896 |
| π0.5 | 353.2 | 267.1 | -24% | 5630 | 5630 |
| π0 | 349.6 | 269.4 | -23% | 5338 | 5521 |
| OpenVLA-OFT | 385.0 | 297.7 | -23% | 14441 | 14648 |
| Evo-1 | 434.3 | 299.0 | -31% | 1399 | 1566 |

Octo-Small is bound by the host: its graphs are small, and the time goes to
launching them, not to the kernels. Its mean moves by 15% between runs of the
same build, so its row gives the range over four runs of upstream and five of
this branch, some taken before the rebase onto `1012c05` (no Octo code changed
in it).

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
| ACT | `--weight-dtype bf16 --flash-attn` | 10.6 | 10.6 | 10.6 | 10.7 | - | 473 | -13% |
| Octo-Small | *(defaults)* | 11.5 | 11.5 | 11.5 | 11.5 | 1.6 | 1036 | - |
| TurboVLA | `--weight-dtype bf16` | 20.5 | 20.5 | 20.5 | 20.5 | - | 1056 | -21% |
| VLA-JEPA | *(defaults)* | 55.8 | 55.8 | 55.8 | 55.9 | 17.2 | 4432 | - |
| BitVLA | *(defaults)* | 72.2 | 72.3 | 72.3 | 72.4 | 14.3 | 2232 | - |
| VLA-Adapter | *(defaults)* | 77.3 | 77.3 | 77.3 | 77.4 | 38.3 | 3764 | - |
| GR00T N1.5 | `--flash-attn` | 89.7 | 89.8 | 89.8 | 90.1 | 19.3 | 4157 | -4% |
| GR00T N1.7 | *(defaults)* | 91.9 | 92.0 | 92.0 | 92.0 | - | 5482 | - |
| GR00T N1.6 | *(defaults)* | 99.0 | 99.0 | 99.0 | 99.1 | 20.4 | 5138 | - |
| SmolVLA | `--mm-prec default` | 133.7 | 133.8 | 133.8 | 133.9 | 68.0 | 1841 | -15% |
| π0.5 | *(defaults)* | 261.8 | 261.9 | 261.8 | 262.0 | 40.3 | 6125 | - |
| π0 | *(defaults)* | 263.2 | 263.4 | 263.3 | 263.5 | 40.1 | 6001 | - |
| Evo-1 | `--flash-attn --mm-prec default` | 278.3 | 278.4 | 278.3 | 278.4 | 108.3 | 2124 | -4% |
| OpenVLA-OFT | *(defaults)* | 294.9 | 295.0 | 295.0 | 295.0 | 39.8 | 15454 | - |
| MolmoAct2 | `--flash-attn` | 528.4 | 528.9 | 529.0 | 529.2 | 6.7 | 9471 | -24% |
| Cosmos3 Policy | `--flash-attn --mm-prec default` | 2423.8 | 2424.3 | 2424.2 | 2424.8 | 32.5 | 7798 | -60% |

The flags that change numerics leave the bit-exact path, so on most models they
are level with or slower than the defaults. The exceptions are TurboVLA with BF16
weights (-21%), SmolVLA with `--mm-prec default` (-15%), ACT (-13%), and the two
models measured on 2026-12-07: MolmoAct2 with flash attention (-24%) and Cosmos3
Policy with `--flash-attn --mm-prec default` (-60%). At the defaults Cosmos3
Policy's linear layers ask for F32 accumulation, which `--mm-prec default` drops.

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--act-dtype bf16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 11.6 | 11.5 | 11.6 | 11.6 | 11.6 | 11.6 | 11.5 | 11.6 |  |
| ACT | 12.1 | 11.2 | 12.2 | 11.2 | 11.6 | 10.7 | 11.7 | 10.8 |  |
| TurboVLA | 26.2 | 27.4 | 25.9 | 27.4 | 20.5 | 22.1 | 21.5 | 23.0 |  |
| VLA-JEPA | 56.0 | 54.9 | 56.0 | 55.1 | 56.0 | 55.0 | 64.1 | 62.6 |  |
| BitVLA | 72.9 | 72.3 | 72.5 | 72.3 | 72.2 | 72.3 | 72.2 | 72.3 |  |
| VLA-Adapter | 77.7 | 77.6 | 79.0 | 77.7 | 77.7 | 77.7 | 114.2 | 114.2 |  |
| GR00T N1.7 | 92.1 | 91.2 | 92.2 | 91.3 | 92.2 | 91.8 | 100.9 | 99.8 |  |
| GR00T N1.5 | 94.0 | 89.8 | 93.8 | 90.2 | 93.9 | 90.2 | 104.9 | 100.8 |  |
| GR00T N1.6 | 99.2 | 98.9 | 99.1 | 98.8 | 99.4 | 98.4 | 110.9 | 109.9 |  |
| SmolVLA | 158.6 | 160.0 | 135.3 | 136.8 | 187.8 | 189.5 | 196.4 | 191.7 |  |
| π0.5 | 262.5 | 262.4 | 262.8 | 262.6 | 262.3 | 263.1 | 332.6 | 332.9 |  |
| π0 | 263.3 | 301.3 | 263.5 | 300.5 | 263.6 | 301.5 | 330.7 | 317.9 | 293.7 |
| Evo-1 | 291.0 | 281.4 | 291.6 | 279.6 | 290.5 | 280.0 | 315.0 | 296.5 | 308.6 |
| OpenVLA-OFT | 298.9 | 298.8 | 295.0 | 297.0 | 297.2 | 297.7 | 346.1 | 345.4 |  |
| MolmoAct2 | 695.0 | 529.1 | 694.7 | 529.9 | 694.7 | 529.4 | 706.0 | 540.0 |  |
| Cosmos3 Policy | 6433.6 | 5861.3 | 2673.0 | 2436.8 | 6125.5 | 5867.0 | 6161.3 | 5901.5 |  |

</details>

## FoldQuant checkpoints

The calibrated FoldQuant LIBERO models (`vrfai/pi05-libero-w4a4`,
`vrfai/GR00T-N1.5-LIBERO-4suite-combined-w4a4`, `vrfai/GR00T-N1.6-LIBERO-w4a4`,
`vrfai/GR00T-N1.7-LIBERO-w4a4` (`libero_object`), and their `-res8` variants),
converted with `scripts/convert_quantized_model_to_gguf.py`
([QUANTIZATION.md](../QUANTIZATION.md)). `w4a4-res8` keeps the LLM's o and down
sites at INT8 (`site_bits = "o:8,down:8"`). Integer sums are exact in any
order, and the fused nodes keep ggml's rounding, so the actions are the same
bits as on `1012c05`; the action md5 of every file matched at one and two views.

Measured on 2026-10-26 with `jetson_clocks` on (GPU at 1.3 GHz), at `1d0b925`
(this branch before the rebase onto `5499b77`, which brought only SYCL and
OpenVINO changes) and `1012c05`, same build flags. Method as above, with the two
builds alternating inside each round. GR00T N1.6's quantized files take
252 px views (81 image tokens), from their config; the BF16 GGUF takes 224.

| Model | Config | Views | Input | `1012c05` ms | this branch ms | change |
|---|---|--:|--:|--:|--:|--:|
| GR00T N1.7 | w4a4 | 1 | 256 | 84.3 | 55.5 | -34% |
| GR00T N1.7 | w4a4-res8 | 1 | 256 | 85.3 | 56.4 | -34% |
| GR00T N1.5 | w4a4 | 1 | 224 | 96.9 | 67.4 | -30% |
| GR00T N1.5 | w4a4-res8 | 1 | 224 | 98.7 | 69.2 | -30% |
| GR00T N1.6 | w4a4 | 1 | 252 | 106.7 | 71.9 | -33% |
| GR00T N1.6 | w4a4-res8 | 1 | 252 | 108.1 | 72.8 | -33% |
| π0.5 | w4a4 | 2 | 224 | 216.0 | 142.9 | -34% |
| π0.5 | w4a4-res8 | 2 | 224 | 234.7 | 152.0 | -35% |

## Notes

- **Cosmos3 Policy's actions are wrong on this board.** Its rows are a latency
  only. On 16 fixed inputs against the x86 CPU build with F32 weights, Cosmos3 Policy's actions match to within 2e-2 (max error over the 10 action dims) on every x86 host: CUDA, ROCm, SYCL, the three OpenVINO devices and the CPU. On every Arm host they are off by 0.2 to 0.4: the Apple M4 (Metal, and a build without Metal), the Jetson AGX Orin (CUDA and CPU), and the Snapdragon X (Hexagon NPU and Oryon CPU). Each host's backends agree with each other to about 1e-3, so the difference comes from host-side code, not from a backend. Part of it is known: the video noise is drawn with `std::normal_distribution`, whose algorithm is left to the C++ library, and libc++ (macOS) draws different numbers than libstdc++ (Linux). The Jetson draws the same noise as x86 and still differs, so there is a second cause, not yet found.

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

The developer kit has no `VDD_IN` rail, so **Module W** is the sum of the three rails `tegrastats` reports (every 0.1 s; the INA3221 averages over about 1 s): **GPU+SoC W** (`VDD_GPU_SOC`), **CPU+CV W** (`VDD_CPU_CV`) and the 5 V system rail (`VIN_SYS_5V0`, memory and I/O). It leaves out the carrier board's own converters. **Max Tj** is the hottest junction temperature `tegrastats` reports, and **GPU MHz** the median GPU clock from devfreq.

**Device idle:** 9.8 W.

| Model | mean ms | Module W | p95 W | J / call | GPU+SoC W | CPU+CV W | Max Tj °C | GPU MHz | GPU util % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 11.5 | 35.0 | 35.2 | 0.40 | 25.4 | 1.6 | 53 | 1300 | 91 |
| ACT | 12.1 | 37.3 | 37.4 | 0.45 | 27.7 | 1.6 | 55 | 1300 | 93 |
| TurboVLA | 25.9 | 47.8 | 48.1 | 1.24 | 36.2 | 1.5 | 59 | 1300 | 95 |
| VLA-JEPA | 56.0 | 45.0 | 45.3 | 2.52 | 33.3 | 1.3 | 56 | 1300 | 94 |
| BitVLA | 72.5 | 38.7 | 38.8 | 2.81 | 29.5 | 1.6 | 60 | 1300 | 96 |
| VLA-Adapter | 77.6 | 45.8 | 47.0 | 3.55 | 34.5 | 1.8 | 60 | 1300 | 98 |
| GR00T N1.7 | 92.3 | 43.5 | 43.8 | 4.02 | 30.9 | 1.4 | 60 | 1300 | 98 |
| GR00T N1.5 | 93.7 | 46.3 | 46.7 | 4.34 | 34.6 | 1.3 | 59 | 1300 | 97 |
| GR00T N1.6 | 99.0 | 42.3 | 42.5 | 4.19 | 30.3 | 1.3 | 60 | 1300 | 98 |
| SmolVLA | 157.8 | 39.3 | 39.7 | 6.20 | 29.2 | 1.5 | 60 | 1300 | 97 |
| π0.5 | 262.0 | 45.9 | 46.5 | 12.04 | 34.4 | 1.3 | 61 | 1300 | 99 |
| π0 | 263.4 | 45.2 | 45.6 | 11.90 | 33.6 | 1.4 | 61 | 1300 | 99 |
| Evo-1 | 290.0 | 45.8 | 46.7 | 13.29 | 34.1 | 1.6 | 63 | 1300 | 98 |
| OpenVLA-OFT | 294.8 | 56.3 | 56.9 | 16.59 | 43.8 | 1.4 | 63 | 1300 | 98 |
| MolmoAct2 | 695.7 | 43.0 | 45.7 | 29.95 | 32.2 | 1.3 | 62 | 1300 | 97 |
| Cosmos3 Policy | 6165.5 | 43.4 | 43.6 | 267.34 | 30.8 | 1.4 | 69 | 1300 | 99 |

## Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one row, for example SmolVLA
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# a FoldQuant row, for example GR00T N1.7 w4a4
python scripts/convert_quantized_model_to_gguf.py --quantized-model GR00T-N1.7-LIBERO-w4a4/libero_object \
    --out gr00tn1d7-libero-object-w4a4.gguf
VLA_GR00T_EMBODIMENT=libero_sim ./build-cuda/vla-bench --ckpt gr00tn1d7-libero-object-w4a4.gguf \
    --images 1 --size 256 --warmup 3 --reps 20
```
