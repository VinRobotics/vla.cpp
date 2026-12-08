# RTX 5070 Laptop GPU (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | NVIDIA GeForce RTX 5070 Laptop GPU, 8 GB GDDR7, Blackwell (sm_120) |
| Host | Intel Core i9-14900HX (24 cores, 32 threads), 31 GiB RAM; laptop on AC power, platform profile `performance` |
| Power | 115 W maximum board power (the laptop sets the limit itself; `nvidia-smi` cannot read or set it), persistence mode on, CPU governor `performance` |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 |
| Driver / toolkit | 595.112.07 / CUDA 12.8, GCC 11.4 |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:41 to 2026-12-06 00:49 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 19:49 to 19:59 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**Peak VRAM** is the process's device memory from `nvidia-smi --query-compute-apps`, sampled every 0.1 s. **Peak host RSS** is the process's peak resident set (`getrusage`).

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

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 4.4 | 4.4 | 4.4 | 4.5 | 0.6 | 778 | 736 |
| ACT | 1 | 640 x 480 | 4.9 | 5.0 | 4.9 | 5.3 | - | 320 | 636 |
| TurboVLA | 2 | 256 | 12.0 | 12.1 | 12.0 | 12.1 | - | 1078 | 728 |
| BitVLA | 1 | 224 | 28.6 | 28.7 | 28.7 | 28.8 | 5.0 | 1328 | 1259 |
| VLA-JEPA | 1 | 256 | 32.3 | 32.4 | 32.4 | 32.6 | 9.6 | 4078 | 848 |
| VLA-Adapter | 1 | 224 | 46.0 | 46.5 | 46.1 | 47.6 | 24.4 | 2982 | 1214 |
| GR00T N1.7 | 1 | 256 | 51.5 | 51.6 | 51.6 | 51.7 | - | 5130 | 855 |
| GR00T N1.6 | 1 | 224 | 58.4 | 58.5 | 58.5 | 58.6 | 15.0 | 4766 | 862 |
| GR00T N1.5 | 1 | 224 | 62.4 | 62.6 | 62.6 | 62.8 | 15.0 | 3788 | 900 |
| SmolVLA | 2 | 512 | 73.1 | 73.2 | 73.2 | 73.3 | 33.6 | 2112 | 947 |
| Evo-1 | 1 | 448 | 129.7 | 131.9 | 131.0 | 135.2 | 52.6 | 1700 | 901 |
| π0.5 | 2 | 224 | 145.1 | 145.3 | 145.2 | 145.5 | 29.6 | 5762 | 901 |
| π0 | 2 | 224 | 145.2 | 145.4 | 145.4 | 145.4 | 29.5 | 5720 | 897 |
| Cosmos3 Policy | 2 | 256 | 2497.4 | 2498.0 | 2498.1 | 2498.4 | 10.4 | 6336 | 1894 |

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

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | `--weight-dtype f16 --flash-attn` | 4.1 | 4.1 | 4.1 | 4.2 | - | 288 | 570 | -18% |
| Octo-Small | *(defaults)* | 4.4 | 4.4 | 4.4 | 4.5 | 0.6 | 778 | 736 | - |
| TurboVLA | `--weight-dtype f16` | 8.4 | 8.5 | 8.4 | 8.6 | - | 716 | 783 | -30% |
| VLA-JEPA | `--weight-dtype f16 --flash-attn` | 26.5 | 26.7 | 26.7 | 27.1 | 7.5 | 4052 | 814 | -18% |
| BitVLA | *(defaults)* | 28.6 | 28.7 | 28.7 | 28.8 | 5.0 | 1328 | 1259 | - |
| GR00T N1.5 | `--weight-dtype f16 --flash-attn` | 40.8 | 41.1 | 41.0 | 41.4 | 8.1 | 3720 | 816 | -34% |
| VLA-Adapter | `--weight-dtype f16` | 41.1 | 41.3 | 41.3 | 41.4 | 21.3 | 2892 | 1145 | -11% |
| GR00T N1.7 | `--weight-dtype f16` | 45.2 | 45.3 | 45.3 | 45.3 | - | 5100 | 822 | -12% |
| GR00T N1.6 | `--weight-dtype f16` | 47.3 | 47.4 | 47.5 | 47.5 | 8.6 | 4762 | 828 | -19% |
| SmolVLA | `--flash-attn --mm-prec default` | 60.5 | 60.6 | 60.6 | 60.7 | 27.3 | 1236 | 945 | -17% |
| Evo-1 | `--weight-dtype f16 --flash-attn` | 104.8 | 104.9 | 104.9 | 105.0 | 30.7 | 1654 | 838 | -20% |
| π0 | `--weight-dtype f16 --flash-attn` | 110.1 | 113.7 | 113.9 | 115.9 | 20.0 | 5554 | 849 | -22% |
| π0.5 | `--weight-dtype f16 --flash-attn` | 119.0 | 121.0 | 121.1 | 122.4 | 16.4 | 5752 | 866 | -17% |
| Cosmos3 Policy | `--flash-attn --mm-prec default` | 1484.5 | 1484.8 | 1484.8 | 1485.0 | 10.5 | 6274 | 1894 | -41% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--act-dtype bf16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 4.5 | 4.5 | 4.5 | 4.5 | 4.5 | 4.5 | 4.5 | 4.6 |  |
| ACT | 4.9 | 4.6 | 4.9 | 4.7 | 4.6 | 4.2 | 4.5 | 4.1 |  |
| TurboVLA | 12.1 | 12.9 | 12.1 | 12.9 | 10.2 | 11.0 | 8.6 | 9.4 |  |
| BitVLA | 28.7 | 28.8 | 28.7 | 28.8 | 28.7 | 28.8 | 28.7 | 28.9 |  |
| VLA-JEPA | 32.5 | 32.0 | 32.4 | 31.9 | 32.4 | 32.0 | 28.0 | 27.5 |  |
| VLA-Adapter | 46.2 | 46.2 | 46.2 | 46.2 | 46.2 | 46.2 | 41.4 | 41.4 |  |
| GR00T N1.7 | 51.6 | 51.5 | 51.6 | 51.3 | 51.7 | 51.3 | 45.5 | 45.6 |  |
| GR00T N1.6 | 58.9 | 58.7 | 58.9 | 58.6 | 58.9 | 58.6 | 47.5 | 47.7 |  |
| GR00T N1.5 | 62.6 | 60.9 | 62.6 | 61.1 | 62.6 | 60.9 | 43.3 | 41.3 |  |
| SmolVLA | 73.4 | 67.0 | 67.1 | 61.0 | 79.6 | 73.4 | 74.7 | 66.2 |  |
| Evo-1 | 129.6 | 117.9 | 131.1 | 117.9 | 131.4 | 117.8 | 119.1 | 105.1 | 134.2 |
| π0.5 | 145.6 | 145.8 | 146.0 | 145.6 | 145.7 | 145.7 | 120.0 | 119.9 |  |
| π0 | 145.9 | 153.1 | 145.8 | 153.1 | 145.8 | 153.2 | 119.2 | 111.7 | 156.0 |
| Cosmos3 Policy | 2498.8 | 2388.1 | 1579.8 | 1485.0 | 2498.8 | 2388.0 | 2498.8 | 2388.3 |  |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**Power** is the board power `nvidia-smi` reports (`power.draw`, sampled every 0.1 s): the GPU board only, not the host CPU or RAM. **SM MHz** and **Mem MHz** are the medians of `clocks.sm` and `clocks.mem`. **Throttle** is the most frequent active clock-throttle reason during the timed calls: "power cap" means the GPU sat at its power limit.

**Device idle:** 7.0 W.

| Model | mean ms | Power W | p95 W | J / call | Max GPU °C | SM MHz | Mem MHz | GPU util % | Throttle |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 4.4 | 55.3 | 55.8 | 0.24 | 62 | 2145 | 12001 | 93 | power cap |
| ACT | 4.9 | 57.4 | 57.9 | 0.28 | 67 | 2160 | 12001 | 95 | power cap |
| TurboVLA | 12.0 | 70.7 | 71.2 | 0.85 | 71 | 2152 | 12001 | 96 | power cap |
| BitVLA | 28.7 | 65.1 | 65.4 | 1.87 | 71 | 2167 | 12001 | 97 | power cap |
| VLA-JEPA | 32.3 | 66.1 | 66.9 | 2.14 | 67 | 2122 | 12001 | 96 | power cap |
| VLA-Adapter | 46.1 | 77.2 | 77.7 | 3.56 | 74 | 2152 | 12001 | 99 | power cap |
| GR00T N1.7 | 51.6 | 72.4 | 72.8 | 3.73 | 69 | 2115 | 12001 | 99 | power cap |
| GR00T N1.6 | 58.7 | 74.5 | 75.3 | 4.38 | 69 | 2115 | 12001 | 99 | power cap |
| GR00T N1.5 | 62.7 | 74.8 | 75.3 | 4.69 | 70 | 2152 | 12001 | 98 | power cap |
| SmolVLA | 73.2 | 71.1 | 71.8 | 5.21 | 73 | 2175 | 12001 | 98 | power cap |
| Evo-1 | 131.9 | 78.1 | 80.8 | 10.31 | 76 | 2092 | 12001 | 99 | power cap |
| π0.5 | 145.2 | 72.7 | 73.2 | 10.56 | 72 | 2152 | 12001 | 99 | power cap |
| π0 | 145.3 | 73.2 | 73.8 | 10.63 | 72 | 2160 | 12001 | 99 | power cap |
| Cosmos3 Policy | 2498.5 | 76.4 | 76.9 | 190.99 | 80 | 2182 | 12001 | 100 | power cap |

## Not run

- **OpenVLA-OFT**: does not fit. Loading the weights runs out of memory:

  ```text
  ggml_backend_cuda_buffer_type_alloc_buffer: allocating 14377.07 MiB on device 0: cudaMalloc failed: out of memory
  ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA0 buffer of size 15075447168
  vla(openvla_oft): alloc_weights failed (OOM?)
  vla-bench: model_load failed
  ```
- **MolmoAct2**: not attempted. Its 10.1 GB of weights do not fit in the card's 8 GB.

## Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one row, for example SmolVLA
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
