# Jetson AGX Thor (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | NVIDIA Jetson AGX Thor Developer Kit, 2560-core Blackwell GPU (sm_110), 128 GB LPDDR5X unified (122.8 GiB visible) |
| Host CPU | 14-core Arm Neoverse-V3AE |
| Power mode | `MAXN` with `jetson_clocks` on (GPU locked at 1575 MHz, EMC at 4266 MHz, CPU at 2601 MHz), CPU governor `performance` |
| OS | JetPack 7.1 (L4T R38.4.0), Ubuntu 24.04.5, kernel 6.8.12-rt-tegra |
| Driver / toolkit | 580.00 / CUDA 13.0.48, GCC 13.3, CMake 3.28.3 |
| Commit | `91f7369` (main, v1.0.0) with the CUDA build and fused-norm fix that came with this report (see [Notes](#notes)) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-15 23:09 to 2026-12-16 00:18 (UTC+07) |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DCMAKE_BUILD_TYPE=Release -DVLA_BUILD_SERVER=OFF -DVLA_SPM=OFF` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags per model are under [Fastest configuration](#fastest-configuration) |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

The defaults run the bit-exact CUDA path
([backend/cuda.md](../backend/cuda.md#the-bit-exact-fast-path)): the actions are
the same bits as the plain ggml graph, so success rates measured at the defaults
carry over. The [comparison below](#against-the-plain-ggml-graph) times the
plain graph with the same protocol.

Memory is unified, but unlike on the Orin boards, `getrusage` on Thor does not
count the CUDA buffers, and `nvidia-smi` lists them per process. **GPU MiB** is
the process's device memory from `nvidia-smi --query-compute-apps`, sampled
every 0.5 s, and **Peak RSS** (`getrusage`) its host memory, as on a discrete
GPU.

## Model configuration

Each model runs at its native view count and input size, with weights as
shipped. Checkpoints are the `vrfai/*` GGUFs; where a repo ships several, we use
the `libero_object` variant. Settings not listed are the defaults. Each file's
sha256 matched the one Hugging Face lists.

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
  views. Its action expert predicts a 10-step chunk of the 7 LIBERO dims, padded
  to 32.
- **Cosmos3 Policy** runs its bf16 GGUF. It packs the two 256 px views into one
  320 x 192 canvas and denoises 4 latent video frames together with a 16 x 10
  action chunk (position delta, 6D rotation, gripper) over 30 UniPC steps.

## Latency

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately. GR00T N1.7 runs its vision tower inside the main graph
on this path, so it has no separate vision time either.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | GPU MiB | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 6.3 | 6.3 | 6.3 | 6.3 | 1.0 | 624 | 556 |
| ACT | 1 | 640 x 480 | 7.5 | 7.5 | 7.5 | 7.5 | - | 354 | 447 |
| TurboVLA | 2 | 256 | 11.1 | 11.2 | 11.3 | 11.3 | - | 1044 | 560 |
| VLA-JEPA | 1 | 256 | 35.6 | 35.8 | 35.7 | 36.0 | 8.7 | 4150 | 701 |
| BitVLA | 1 | 224 | 38.7 | 38.9 | 38.9 | 38.9 | 7.0 | 1472 | 1180 |
| VLA-Adapter | 1 | 224 | 42.8 | 42.9 | 42.8 | 42.9 | 20.4 | 3066 | 1116 |
| GR00T N1.5 | 1 | 224 | 56.5 | 56.7 | 56.6 | 56.9 | 10.0 | 3874 | 735 |
| GR00T N1.6 | 1 | 224 | 79.3 | 79.5 | 79.4 | 79.9 | 10.9 | 4852 | 713 |
| GR00T N1.7 | 1 | 256 | 82.2 | 82.6 | 82.4 | 83.1 | - | 5220 | 712 |
| SmolVLA | 2 | 512 | 96.4 | 96.6 | 96.5 | 96.9 | 36.0 | 2212 | 804 |
| π0.5 | 2 | 224 | 103.4 | 103.5 | 103.4 | 103.8 | 17.8 | 5806 | 759 |
| OpenVLA-OFT | 1 | 224 | 107.6 | 107.8 | 107.8 | 108.2 | 18.0 | 14924 | 1088 |
| π0 | 2 | 224 | 124.5 | 124.8 | 124.7 | 125.0 | 21.0 | 5812 | 750 |
| Evo-1 | 1 | 448 | 149.3 | 149.8 | 149.5 | 150.5 | 54.7 | 1794 | 770 |
| MolmoAct2 | 2 | 256 | 393.0 | 395.6 | 396.0 | 396.4 | 5.0 | 8940 | 745 |
| Cosmos3 Policy | 2 | 256 | 2396.5 | 2406.2 | 2400.4 | 2425.9 | 20.3 | 6366 | 1785 |

The three processes of every model agree to within 3%, except OpenVLA-OFT and
Cosmos3 Policy; see [Notes](#notes).

### Against the plain ggml graph

The same protocol with `VLA_FUSED_OPS=0 VLA_GEMM_EXACT=0 VLA_ATTN_EXACT=0`,
which runs the plain ggml graph, against the defaults. Both return the same
bits. The fused path takes 10-42% off every arch it covers and adds at most 262
MiB of device memory. ACT has no fused path, BitVLA runs its own CUDA pipeline
either way, and MolmoAct2 and Cosmos3 Policy are not in the fused coverage
([backend/cuda.md](../backend/cuda.md#coverage)), so their rows do not move.

| Model | ggml graph ms | defaults ms | change | ggml graph GPU MiB | defaults GPU MiB |
|---|--:|--:|--:|--:|--:|
| Octo-Small | 7.7 | 6.3 | -18% | 624 | 624 |
| ACT | 7.5 | 7.5 | 0% | 354 | 354 |
| TurboVLA | 16.3 | 11.2 | -31% | 1048 | 1044 |
| VLA-JEPA | 50.2 | 35.8 | -29% | 4032 | 4150 |
| BitVLA | 38.8 | 38.9 | 0% | 1472 | 1472 |
| VLA-Adapter | 59.6 | 42.9 | -28% | 2920 | 3066 |
| GR00T N1.5 | 69.7 | 56.7 | -19% | 3700 | 3874 |
| GR00T N1.6 | 88.5 | 79.5 | -10% | 4738 | 4852 |
| GR00T N1.7 | 95.2 | 82.6 | -13% | 5092 | 5220 |
| SmolVLA | 131.0 | 96.6 | -26% | 2098 | 2212 |
| π0.5 | 166.3 | 103.5 | -38% | 5570 | 5806 |
| OpenVLA-OFT | 186.9 | 107.8 | -42% | 14662 | 14924 |
| π0 | 168.3 | 124.8 | -26% | 5572 | 5812 |
| Evo-1 | 247.3 | 149.8 | -39% | 1644 | 1794 |
| MolmoAct2 | 393.4 | 395.6 | +1% | 8940 | 8940 |
| Cosmos3 Policy | 2419.6 | 2406.2 | -1% | 6366 | 6366 |

OpenVLA-OFT's -42% compares against its fastest process; against the other
two (131.6 and 133.4 ms) it is -29%.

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

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | GPU MiB | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 6.3 | 6.3 | 6.3 | 6.3 | 1.0 | 624 | 556 | - |
| ACT | `--weight-dtype bf16 --flash-attn` | 6.5 | 6.5 | 6.5 | 6.6 | - | 114 | 430 | -13% |
| TurboVLA | `--weight-dtype bf16` | 9.3 | 9.3 | 9.3 | 9.3 | - | 560 | 665 | -17% |
| VLA-JEPA | *(defaults)* | 35.6 | 35.8 | 35.7 | 36.0 | 8.7 | 4150 | 701 | - |
| BitVLA | *(defaults)* | 38.7 | 38.9 | 38.9 | 38.9 | 7.0 | 1472 | 1180 | - |
| VLA-Adapter | *(defaults)* | 42.8 | 42.9 | 42.8 | 42.9 | 20.4 | 3066 | 1116 | - |
| GR00T N1.5 | *(defaults)* | 56.5 | 56.7 | 56.6 | 56.9 | 10.0 | 3874 | 735 | - |
| SmolVLA | `--flash-attn --mm-prec default` | 68.4 | 68.5 | 68.4 | 68.7 | 28.8 | 1268 | 786 | -29% |
| GR00T N1.7 | `--weight-dtype f16 --flash-attn` | 71.1 | 72.5 | 72.9 | 73.5 | - | 5198 | 672 | -12% |
| GR00T N1.6 | `--weight-dtype f16` | 74.2 | 74.7 | 74.3 | 75.8 | 11.2 | 4852 | 666 | -6% |
| π0.5 | *(defaults)* | 103.4 | 103.5 | 103.4 | 103.8 | 17.8 | 5806 | 759 | - |
| OpenVLA-OFT | *(defaults)* | 107.6 | 107.8 | 107.8 | 108.2 | 18.0 | 14924 | 1088 | - |
| π0 | *(defaults)* | 124.5 | 124.8 | 124.7 | 125.0 | 21.0 | 5812 | 750 | - |
| Evo-1 | `--flash-attn` | 141.6 | 142.0 | 141.8 | 142.7 | 44.3 | 1800 | 778 | -5% |
| MolmoAct2 | `--flash-attn` | 281.1 | 282.4 | 281.8 | 284.3 | 5.1 | 8936 | 751 | -29% |
| Cosmos3 Policy | `--flash-attn --mm-prec default` | 959.9 | 960.5 | 960.3 | 960.6 | 20.3 | 6300 | 1785 | -60% |

As on the Orin, the flags that change numerics leave the bit-exact path, so on
most models they are level with or slower than the defaults. The exceptions
are the same models as there (ACT, TurboVLA, SmolVLA, MolmoAct2, Cosmos3
Policy, and Evo-1 with flash attention), plus GR00T N1.6 and N1.7 with F16
weights, which on the Orin were 12% and 10% slower than the defaults.

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--act-dtype bf16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 6.3 | 6.4 | 6.4 | 6.4 | 6.4 | 6.4 | 6.4 | 6.3 |  |
| ACT | 7.5 | 6.9 | 7.5 | 6.9 | 7.2 | 6.5 | 7.3 | 6.7 |  |
| TurboVLA | 11.2 | 12.0 | 11.2 | 12.0 | 9.3 | 10.2 | 10.1 | 11.1 |  |
| VLA-JEPA | 37.1 | 38.0 | 36.9 | 37.8 | 37.2 | 38.2 | 38.6 | 38.9 |  |
| BitVLA | 39.1 | 39.2 | 39.1 | 39.2 | 38.9 | 38.8 | 39.0 | 38.9 |  |
| VLA-Adapter | 43.0 | 43.2 | 43.7 | 42.8 | 43.6 | 43.1 | 60.4 | 60.6 |  |
| GR00T N1.5 | 56.7 | 56.5 | 57.9 | 56.2 | 57.1 | 55.5 | 61.5 | 57.3 |  |
| GR00T N1.6 | 80.1 | 80.7 | 79.7 | 80.1 | 79.3 | 79.6 | 76.4 | 77.2 |  |
| GR00T N1.7 | 84.4 | 82.6 | 84.0 | 82.6 | 84.7 | 82.2 | 74.0 | 73.6 |  |
| SmolVLA | 97.6 | 89.9 | 76.6 | 69.1 | 100.8 | 93.0 | 105.7 | 94.5 |  |
| π0.5 | 103.6 | 104.2 | 104.2 | 103.7 | 104.7 | 104.2 | 183.1 | 183.0 |  |
| OpenVLA-OFT | 131.6 | 134.2 | 133.2 | 132.1 | 131.8 | 132.2 | 176.5 | 179.4 |  |
| π0 | 126.6 | 152.8 | 127.4 | 152.0 | 127.3 | 151.4 | 183.9 | 179.9 | 150.8 |
| Evo-1 | 153.6 | 141.4 | 154.3 | 143.9 | 152.2 | 142.1 | 167.7 | 148.1 | 176.0 |
| MolmoAct2 | 400.8 | 284.6 | 393.8 | 285.6 | 391.5 | 285.8 | 407.3 | 296.4 |  |
| Cosmos3 Policy | 2439.4 | 2253.0 | 1140.8 | 961.3 | 2415.7 | 2254.0 | 2418.7 | 2249.0 |  |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed
calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a
sampler running from 5 s before it starts. The figures cover only the timed
calls (the last `reps x mean` ms before the process exits, less their first
10%). **J / call** is the mean power times the mean latency. **Device idle** is
the mean over 30 s with nothing running, after 60 s at rest.

**Module W** is the module's input rail, `VIN`, as `tegrastats` reports it
(every 0.1 s); **GPU W** is `VDD_GPU` and **CPU+SoC W** `VDD_CPU_SOC_MSS`. It
leaves out the carrier board's own converters. **Max Tj** is the hottest
junction temperature `tegrastats` reports, **GPU MHz** the median GPU clock from
devfreq (`gpu-gpc-0`), and **GPU util %** the mean of `nvidia-smi`'s
`utilization.gpu`. The GPU clock held at 1575 MHz in every run.

**Device idle:** 23.4 W (GPU 4.0 W, CPU+SoC 7.5 W).

| Model | mean ms | Module W | p95 W | J / call | GPU W | CPU+SoC W | Max Tj °C | GPU MHz | GPU util % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 6.3 | 56.3 | 64.6 | 0.35 | 31.4 | 9.4 | 49 | 1575 | 86 |
| ACT | 7.5 | 59.6 | 62.7 | 0.45 | 32.7 | 9.8 | 51 | 1575 | 91 |
| TurboVLA | 11.2 | 78.9 | 94.0 | 0.88 | 44.2 | 13.0 | 57 | 1575 | 91 |
| VLA-JEPA | 36.5 | 68.8 | 84.2 | 2.51 | 30.1 | 15.1 | 53 | 1575 | 92 |
| BitVLA | 39.0 | 71.0 | 76.8 | 2.77 | 41.8 | 10.9 | 57 | 1575 | 90 |
| VLA-Adapter | 42.8 | 73.4 | 79.7 | 3.14 | 38.5 | 13.4 | 57 | 1575 | 95 |
| GR00T N1.5 | 58.9 | 71.4 | 85.5 | 4.20 | 32.9 | 14.9 | 56 | 1575 | 94 |
| GR00T N1.6 | 78.9 | 64.2 | 79.2 | 5.07 | 25.3 | 15.0 | 51 | 1575 | 96 |
| GR00T N1.7 | 83.6 | 61.8 | 78.0 | 5.17 | 23.0 | 14.9 | 50 | 1575 | 95 |
| SmolVLA | 98.0 | 67.9 | 89.3 | 6.66 | 31.1 | 14.3 | 55 | 1575 | 95 |
| π0.5 | 117.0 | 81.7 | 115.1 | 9.56 | 41.4 | 15.5 | 64 | 1575 | 96 |
| π0 | 128.4 | 76.8 | 97.3 | 9.86 | 36.9 | 15.1 | 58 | 1575 | 96 |
| OpenVLA-OFT | 133.4 | 93.0 | 102.1 | 12.41 | 50.3 | 16.5 | 63 | 1575 | 96 |
| Evo-1 | 142.5 | 84.4 | 106.2 | 12.02 | 40.3 | 17.3 | 61 | 1575 | 96 |
| MolmoAct2 | 398.9 | 67.8 | 82.7 | 27.05 | 33.4 | 13.5 | 56 | 1575 | 95 |
| Cosmos3 Policy | 2435.6 | 82.4 | 87.0 | 200.60 | 39.2 | 17.6 | 65 | 1575 | 96 |

## Notes

- **The CUDA path is bit-exact only with the fix that came with this report.**
  Built from `main` with CMake 3.25 or newer (JetPack 7.1 ships 3.28),
  `fused_cuda_ops` and `foldquant_cuda_op` fail, and on `vla_predict_check`'s
  fixed inputs the actions of Octo-Small, TurboVLA, SmolVLA, Evo-1, VLA-Adapter
  and VLA-JEPA differ from the plain ggml graph by up to 1.1e-2. Two causes.
  CMake applies the Release LTO to the CUDA archives, and their device link does
  not get `-use_fast_math` or `-fmad=false`; the v1.0.0 aarch64 CUDA release
  tarball shows it too (fused against plain differ by up to 3.4e-3 with
  `vla-cli`). And on Blackwell, ggml-cuda's float4 RMSNorm rounds `sum / n`
  before adding eps, which the fused kernels did not. With the fix, all 19 tests
  pass and the fused and plain actions of all 15 LIBERO models are identical.
  For the six above, the plain graph's actions are the same bits as on `main`.
- **BitVLA's actions move with the build fix.** Its kernels compile with
  `-use_fast_math`, which the LTO device link dropped, so they differ from a
  `main` build by up to 5.6e-2. The fixed build compiles them as their target
  asks, as builds with CMake older than 3.25 do.
- **Some weight-heavy models run at one of two speeds per process.** One
  OpenVLA-OFT process ran at 107.8 ms, its vision stage included; the other two,
  and eight more run afterwards, at 130.7 to 133.4 ms. Cosmos3 Policy's
  processes ran at 2406, 2409 and 2704 ms, and π0.5 ran at 104 ms in the three
  timed processes but at 117 ms in the power run. GR00T N1.6 had one process at
  60 ms in a trial round, on an earlier build and while other jobs ran, which
  six later processes (82 to 84 ms) did not repeat. The GPU held 1575 MHz and Tj
  stayed at or below 65 °C in every case, and for GR00T N1.6 the GEMM and attention
  choices (`VLA_EXACT_TRACE=1`) change between processes without changing the
  speed, so neither explains it. The table reports the protocol's lowest-mean
  process.
- **Cosmos3 Policy's actions are not checked here.** On the other Arm hosts they
  are off by 0.2 to 0.4 from the x86 CPU reference ([the AGX Orin
  report](jetson-agx-orin.md#notes) has the details); Thor is an Arm host too,
  and its row is a latency only.

## Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one row, for example SmolVLA
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# the same row on the plain ggml graph
VLA_FUSED_OPS=0 VLA_GEMM_EXACT=0 VLA_ATTN_EXACT=0 \
    ./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
