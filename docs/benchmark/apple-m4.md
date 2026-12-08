# Apple M4 (Metal)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | Apple M4, 10-core GPU, 24 GB unified memory |
| Host CPU | Apple M4, 4 performance + 6 efficiency cores |
| Power | Mac mini (Mac16,10) on AC power, Low Power Mode off |
| OS | macOS 26.5.1 (25F80) |
| Toolchain | Apple clang 21.0.0, CMake 4.3.3 |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:38 to 2026-12-06 00:16 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 19:46 to 20:32 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `-DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release` |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

Memory is unified, so there is no separate device pool. **Peak RSS** is the process's peak resident set (`getrusage`), which includes the Metal buffers.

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
| Octo-Small | 2 | 256 + 128 | 21.4 | 21.5 | 21.5 | 21.7 | 4.2 | 857 |
| ACT | 1 | 640 x 480 | 45.0 | 45.4 | 45.4 | 45.6 | - | 265 |
| TurboVLA | 2 | 256 | 64.6 | 65.6 | 65.7 | 65.9 | - | 1141 |
| VLA-JEPA | 1 | 256 | 242.1 | 244.1 | 244.2 | 244.5 | 86.7 | 4051 |
| VLA-Adapter | 1 | 224 | 309.6 | 314.9 | 315.1 | 315.4 | 174.6 | 3723 |
| GR00T N1.7 | 1 | 256 | 320.3 | 328.1 | 329.0 | 329.6 | 86.6 | 5088 |
| GR00T N1.6 | 1 | 224 | 330.7 | 334.5 | 334.5 | 336.1 | 100.8 | 4755 |
| SmolVLA | 2 | 512 | 353.9 | 359.1 | 359.4 | 359.8 | 216.2 | 1218 |
| GR00T N1.5 | 1 | 224 | 364.8 | 366.5 | 366.7 | 367.0 | 99.7 | 3734 |
| Evo-1 | 1 | 448 | 813.0 | 820.8 | 822.0 | 822.9 | 383.4 | 1647 |
| π0.5 | 2 | 224 | 1142.0 | 1159.1 | 1153.0 | 1179.0 | 199.7 | 5933 |
| π0 | 2 | 224 | 1142.3 | 1154.2 | 1153.8 | 1165.2 | 200.1 | 5518 |
| OpenVLA-OFT | 1 | 224 | 1653.2 | 1679.0 | 1659.6 | 1731.6 | 179.7 | 15435 |
| MolmoAct2 | 2 | 256 | 1879.6 | 1890.2 | 1891.1 | 1892.2 | 1.4 | 9026 |
| Cosmos3 Policy | 2 | 256 | 9848.2 | 9869.2 | 9873.3 | 9879.7 | 115.8 | 7942 |

### Fastest configuration

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention, bf16 activations and lower-precision weights can move the
action chunk. Success rates measured at the defaults therefore do not carry over
to these rows.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 21.4 | 21.5 | 21.5 | 21.7 | 4.2 | 857 | - |
| ACT | *(defaults)* | 45.0 | 45.4 | 45.4 | 45.6 | - | 265 | - |
| TurboVLA | `--weight-dtype f16 --flash-attn` | 54.0 | 54.8 | 54.9 | 55.1 | - | 757 | -16% |
| VLA-JEPA | *(defaults)* | 242.1 | 244.1 | 244.2 | 244.5 | 86.7 | 4051 | - |
| VLA-Adapter | *(defaults)* | 309.6 | 314.9 | 315.1 | 315.4 | 174.6 | 3723 | - |
| GR00T N1.7 | *(defaults)* | 320.3 | 328.1 | 329.0 | 329.6 | 86.6 | 5088 | - |
| SmolVLA | `--flash-attn` | 323.9 | 328.9 | 329.4 | 330.4 | 187.0 | 1218 | -8% |
| GR00T N1.6 | *(defaults)* | 330.7 | 334.5 | 334.5 | 336.1 | 100.8 | 4755 | - |
| GR00T N1.5 | *(defaults)* | 364.8 | 366.5 | 366.7 | 367.0 | 99.7 | 3734 | - |
| Evo-1 | *(defaults)* | 813.0 | 820.8 | 822.0 | 822.9 | 383.4 | 1647 | - |
| π0.5 | *(defaults)* | 1142.0 | 1159.1 | 1153.0 | 1179.0 | 199.7 | 5933 | - |
| π0 | *(defaults)* | 1142.3 | 1154.2 | 1153.8 | 1165.2 | 200.1 | 5518 | - |
| OpenVLA-OFT | *(defaults)* | 1653.2 | 1679.0 | 1659.6 | 1731.6 | 179.7 | 15435 | - |
| MolmoAct2 | *(defaults)* | 1879.6 | 1890.2 | 1891.1 | 1892.2 | 1.4 | 9026 | - |
| Cosmos3 Policy | `--weight-dtype f16 --flash-attn` | 9435.5 | 9465.6 | 9467.5 | 9481.0 | 114.3 | 7944 | -4% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 24.1 | 21.4 | 21.9 | 21.7 | 21.7 | 22.0 | 21.8 | 21.7 |
| ACT | 45.6 | 44.5 | 45.4 | 44.6 | 45.1 | 43.9 | 45.1 | 44.3 |
| TurboVLA | 66.0 | 59.3 | 65.8 | 59.5 | 61.8 | 55.8 | 61.2 | 55.1 |
| VLA-JEPA | 244.2 | 245.8 | 244.1 | 245.4 | 244.0 | 245.5 | 242.1 | 243.5 |
| VLA-Adapter | 316.6 | 315.2 | 315.4 | 316.7 | 314.8 | 316.3 | 315.2 | 313.3 |
| GR00T N1.7 | 327.3 | 330.0 | 327.8 | 329.5 | 328.7 | 330.7 | 323.4 | 325.9 |
| GR00T N1.6 | 334.6 | 336.8 | 334.5 | 335.5 | 334.3 | 335.8 | 329.4 | 331.5 |
| SmolVLA | 360.6 | 328.6 | 359.9 | 330.0 | 359.0 | 330.2 | 357.2 | 329.4 |
| GR00T N1.5 | 366.7 | 366.6 | 366.0 | 367.1 | 366.6 | 366.8 | 363.1 | 363.0 |
| Evo-1 | 831.1 | 794.3 | 843.5 | 800.1 | 842.9 | 800.5 | 846.1 | 801.8 |
| π0.5 | 1147.5 | 1145.6 | 1146.1 | 1148.0 | 1148.6 | 1146.4 | 1126.5 | 1123.9 |
| π0 | 1151.8 | 1135.1 | 1150.8 | 1130.5 | 1147.3 | 1134.0 | 1124.8 | 1110.0 |
| OpenVLA-OFT | 1656.9 | 1657.9 | 1654.5 | 1652.4 | 1655.0 | 1653.5 | 1637.0 | 1640.4 |
| MolmoAct2 | 1900.9 | 1822.7 | 1894.5 | 1821.9 | 1892.2 | 1819.4 | 1875.9 | 1808.6 |
| Cosmos3 Policy | 9801.2 | 9632.3 | 9786.5 | 9644.8 | 9790.2 | 9622.8 | 9819.2 | 9503.1 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**Power** is `powermetrics`' combined CPU + GPU + ANE power (`cpu_power,gpu_power,ane_power` samplers, every 0.1 s). It leaves out DRAM and the rest of the system, so it is lower than wall power. **GPU MHz** is the median active GPU frequency. macOS reports no die temperature without extra tools; **Thermal pressure** is the level `powermetrics` reports (Nominal means no throttling).

**Device idle:** 0.2 W.

| Model | mean ms | CPU+GPU+ANE W | p95 W | J / call | GPU W | CPU W | GPU MHz | GPU active % | Thermal pressure |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 21.4 | 11.9 | 13.2 | 0.25 | 11.1 | 0.8 | 1578 | 100 | Nominal |
| ACT | 45.4 | 14.8 | 16.5 | 0.67 | 14.4 | 0.5 | 1578 | 100 | Nominal |
| TurboVLA | 65.7 | 15.8 | 17.8 | 1.04 | 15.4 | 0.4 | 1578 | 100 | Nominal |
| VLA-JEPA | 243.9 | 16.3 | 19.4 | 3.98 | 15.9 | 0.4 | 1578 | 100 | Nominal |
| VLA-Adapter | 314.3 | 16.6 | 18.8 | 5.23 | 16.2 | 0.4 | 1578 | 100 | Nominal |
| GR00T N1.7 | 327.7 | 16.3 | 18.4 | 5.34 | 15.9 | 0.4 | 1578 | 100 | Nominal |
| GR00T N1.6 | 334.0 | 16.5 | 18.8 | 5.51 | 16.0 | 0.5 | 1578 | 100 | Nominal |
| SmolVLA | 357.9 | 15.2 | 17.9 | 5.45 | 14.8 | 0.4 | 1578 | 100 | Nominal |
| GR00T N1.5 | 366.6 | 17.7 | 20.7 | 6.48 | 17.3 | 0.4 | 1578 | 100 | Nominal |
| Evo-1 | 829.8 | 15.7 | 19.0 | 13.05 | 15.3 | 0.4 | 1567 | 100 | Nominal |
| π0.5 | 1156.9 | 17.6 | 21.1 | 20.33 | 17.2 | 0.4 | 1578 | 100 | Nominal |
| π0 | 1169.1 | 16.9 | 20.9 | 19.81 | 16.5 | 0.4 | 1542 | 100 | Nominal |
| OpenVLA-OFT | 1716.6 | 17.4 | 21.5 | 29.91 | 17.0 | 0.4 | 1473 | 100 | Nominal |
| MolmoAct2 | 1934.6 | 16.8 | 20.7 | 32.45 | 16.5 | 0.3 | 1524 | 100 | Nominal |
| Cosmos3 Policy | 9836.7 | 15.8 | 17.7 | 155.64 | 15.6 | 0.2 | 1499 | 100 | Nominal |

## Not run

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it:

  ```text
  vla(bitvla): int2-packed GGUF requires a CUDA build (VLA_BITVLA_CUDA_KERNELS); use the bf16 GGUF for CPU.
  ```

## Notes

- **Cosmos3 Policy's actions are wrong on this machine, on Metal and on the
  CPU alike.** Its row is a latency only. On 16 fixed inputs against the x86 CPU build with F32 weights, Cosmos3 Policy's actions match to within 2e-2 (max error over the 10 action dims) on every x86 host: CUDA, ROCm, SYCL, the three OpenVINO devices and the CPU. On every Arm host they are off by 0.2 to 0.4: the Apple M4 (Metal, and a build without Metal), the Jetson AGX Orin (CUDA and CPU), and the Snapdragon X (Hexagon NPU and Oryon CPU). Each host's backends agree with each other to about 1e-3, so the difference comes from host-side code, not from a backend. Part of it is known: the video noise is drawn with `std::normal_distribution`, whose algorithm is left to the C++ library, and libc++ (macOS) draws different numbers than libstdc++ (Linux). The Jetson draws the same noise as x86 and still differs, so there is a second cause, not yet found. MolmoAct2 matches the
  reference to 2.8e-3 on Metal, as on CUDA.

## Reproducing

```bash
cmake -S . -B build-metal -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j

# one row, for example SmolVLA
./build-metal/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
