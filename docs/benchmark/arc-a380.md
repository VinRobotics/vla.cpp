# Intel Arc A380 (SYCL)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

## Test setup

| | |
|---|---|
| Device | Intel Arc A380, 6 GB GDDR6 (Alchemist, DG2) |
| Host | AMD Ryzen 5 5500 (6 cores, 12 threads), 15.5 GiB RAM |
| Power | card power limit (`power1_max`) raised from 43 W to 75 W, the card's rated board power (set back afterwards); CPU governor `performance` |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 (i915) |
| Driver / toolkit | Intel compute runtime 24.39.31294.20, Level Zero 1.17.44 / oneAPI 2025.3 (icx/icpx) |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-06 11:00 to 12:40 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 18:52 to 18:54 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `-DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -G Ninja`, after `source /opt/intel/oneapi/setvars.sh`; llama.cpp patched with `scripts/patch_ggml_sycl_ext_hook.py` |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**Peak VRAM** is the process's device-local memory from the i915 DRM `fdinfo` counters (`drm-total-local0`), sampled every 0.25 s. **Peak host RSS** is the process's peak resident set (`getrusage`).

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
| ACT | 1 | 640 x 480 | 39.0 | 39.3 | 39.3 | 39.5 | - | 245 | 479 |
| Octo-Small | 2 | 256 + 128 | 62.9 | 63.6 | 63.4 | 64.0 | 4.6 | 588 | 550 |
| TurboVLA | 2 | 256 | 94.1 | 94.3 | 94.3 | 94.5 | - | 568 | 599 |
| VLA-Adapter | 1 | 224 | 220.5 | 221.1 | 221.1 | 221.6 | 66.2 | 2741 | 977 |
| GR00T N1.5 | 1 | 224 | 222.2 | 222.7 | 222.7 | 223.1 | 37.2 | 3522 | 526 |
| SmolVLA | 2 | 512 | 227.8 | 228.5 | 228.4 | 229.2 | 60.2 | 1097 | 561 |
| GR00T N1.6 | 1 | 224 | 244.1 | 244.6 | 244.5 | 245.1 | 37.6 | 4551 | 502 |
| VLA-JEPA | 1 | 256 | 356.4 | 357.2 | 357.3 | 357.8 | 109.3 | 3858 | 468 |
| GR00T N1.7 | 1 | 256 | 616.0 | 619.0 | 618.4 | 619.4 | 109.7 | 4916 | 493 |
| π0.5 | 2 | 224 | 635.5 | 636.9 | 637.0 | 638.1 | 171.9 | 5668 | 510 |
| π0 | 2 | 224 | 709.2 | 711.9 | 711.6 | 713.7 | 172.2 | 5411 | 550 |
| Evo-1 | 1 | 448 | 723.2 | 724.1 | 724.0 | 724.4 | 175.5 | 1422 | 563 |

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

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | `--flash-attn --mm-prec default` | 35.8 | 36.2 | 36.2 | 36.3 | - | 248 | 487 | -8% |
| Octo-Small | *(defaults)* | 62.9 | 63.6 | 63.4 | 64.0 | 4.6 | 588 | 550 | - |
| TurboVLA | *(defaults)* | 94.1 | 94.3 | 94.3 | 94.5 | - | 568 | 599 | - |
| GR00T N1.5 | `--flash-attn` | 199.1 | 199.6 | 199.5 | 200.1 | 37.1 | 3527 | 505 | -10% |
| VLA-Adapter | *(defaults)* | 220.5 | 221.1 | 221.1 | 221.6 | 66.2 | 2741 | 977 | - |
| SmolVLA | *(defaults)* | 227.8 | 228.5 | 228.4 | 229.2 | 60.2 | 1097 | 561 | - |
| GR00T N1.6 | `--flash-attn` | 234.0 | 234.6 | 234.6 | 235.1 | 37.6 | 4554 | 484 | -4% |
| VLA-JEPA | `--weight-dtype bf16 --flash-attn` | 321.8 | 322.9 | 322.9 | 323.7 | 89.1 | 3859 | 480 | -10% |
| GR00T N1.7 | `--weight-dtype bf16 --flash-attn` | 580.2 | 584.5 | 583.0 | 587.5 | 89.3 | 4918 | 506 | -6% |
| π0.5 | *(defaults)* | 635.5 | 636.9 | 637.0 | 638.1 | 171.9 | 5668 | 510 | - |
| π0 | *(defaults)* | 709.2 | 711.9 | 711.6 | 713.7 | 172.2 | 5411 | 550 | - |
| Evo-1 | *(defaults)* | 723.2 | 724.1 | 724.0 | 724.4 | 175.5 | 1422 | 563 | - |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ACT | 39.2 | 36.0 | 39.3 | 35.7 | 39.2 | 36.0 | 41.3 | 38.0 |
| Octo-Small | 64.0 | 63.6 | 68.2 | 63.3 | 63.4 | 63.9 | 63.4 | 74.0 |
| TurboVLA | 94.3 | 94.4 | 94.5 | 94.4 | 104.3 | 104.1 | 94.3 | 94.6 |
| VLA-Adapter | 221.1 | 220.7 | 221.4 | 221.3 | 221.2 | 220.9 | 568.3 | 568.1 |
| GR00T N1.5 | 223.4 | 199.9 | 223.0 | 199.9 | 222.6 | 200.1 | 812.0 | 758.0 |
| SmolVLA | 229.1 | 229.7 | 228.5 | 228.5 | 228.6 | 228.2 | 662.8 | 662.2 |
| GR00T N1.6 | 244.7 | 234.4 | 245.1 | 234.5 | 244.6 | 234.5 | 1032.3 | 1000.2 |
| VLA-JEPA | 358.3 | 326.7 | 358.0 | 337.5 | 357.4 | 322.5 | 557.0 | 519.1 |
| GR00T N1.7 | 616.2 | 586.3 | 625.4 | 587.0 | 615.0 | 581.1 | 1050.2 | 1004.2 |
| π0.5 | 635.7 | 636.4 | 636.3 | 636.7 | 636.8 | 636.8 | 1656.6 | 1655.1 |
| π0 | 711.1 | 711.9 | 711.5 | 711.4 | 714.5 | 710.7 | 1677.2 | 1677.7 |
| Evo-1 | 722.8 | 724.0 | 724.1 | 724.5 | 724.2 | 724.1 | 1058.0 | 1057.9 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**GPU W** is the card's power from the i915 hwmon energy counter (`energy1_input`, read every 0.1 s and differenced): the GPU board only, not the host CPU or RAM. **GPU MHz** is the median of `rps_act_freq_mhz`, **GPU busy %** is 100 minus the share of time in RC6, and **Throttle** is the `throttle_reason_*` flag set for most of the timed calls (PL1 and PL2 are the long- and short-term power limits). i915 exposes no temperature sensor for this card, so there is no temperature column.

**Device idle:** 16.4 W.

| Model | mean ms | GPU W | p95 W | J / call | GPU MHz | GPU busy % | Throttle |
|---|--:|--:|--:|--:|--:|--:|--:|
| ACT | 39.5 | 42.9 | 43.7 | 1.70 | 2200 | 100 | PL2 |
| Octo-Small | 64.1 | 34.5 | 36.6 | 2.21 | 2450 | 100 | - |
| TurboVLA | 94.5 | 40.4 | 40.8 | 3.82 | 2450 | 100 | - |
| VLA-Adapter | 221.7 | 31.8 | 33.3 | 7.04 | 2000 | 100 | - |
| GR00T N1.5 | 223.5 | 35.6 | 39.3 | 7.95 | 2000 | 100 | - |
| SmolVLA | 229.8 | 30.1 | 33.8 | 6.92 | 2000 | 100 | - |
| GR00T N1.6 | 244.5 | 31.0 | 31.9 | 7.58 | 2000 | 100 | - |
| VLA-JEPA | 370.2 | 30.7 | 35.4 | 11.36 | 2400 | 100 | - |
| GR00T N1.7 | 625.3 | 30.0 | 34.8 | 18.73 | 2400 | 100 | - |
| π0.5 | 636.8 | 36.4 | 43.7 | 23.16 | 2000 | 100 | - |
| π0 | 712.6 | 33.7 | 40.3 | 24.00 | 2000 | 100 | - |
| Evo-1 | 724.5 | 34.2 | 41.8 | 24.79 | 2000 | 100 | - |

The card seldom reaches its limit: it draws 30 to 43 W against the 75 W limit, and only ACT, the shortest graph, shows the short-term limit (PL2) for most of its calls. The GPU clock sits at 2000 to 2450 MHz (2450 MHz is its maximum), and the GPU is never idle during the timed calls.

## Not run

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it:

  ```text
  vla(bitvla): int2-packed GGUF requires a CUDA build (VLA_BITVLA_CUDA_KERNELS); use the bf16 GGUF for CPU.
  ```
- **OpenVLA-OFT**: does not fit. Not retried this round: the host has 15 GB of RAM, and an earlier out-of-memory run on this host took it off the network. In the previous round the weights loaded, but the first predict ran out of memory:

  ```text
  level_zero backend failed with error: 38 (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY) exception caught at ggml/src/ggml-sycl/ggml-sycl.cpp, line:5835
  Error OP CONCAT
  ```
- **MolmoAct2**: not attempted. Its 10.1 GB of weights do not fit in the card's 6 GB.
- **Cosmos3 Policy**: does not fit. Its weights alone take 6114 MiB, more than the card's 6064 MiB:

  ```text
  level_zero backend failed with error: 38 (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY)Exception caught at file:ggml/src/ggml-sycl/ggml-sycl.cpp, line:6458
  Error OP IM2COL
  ```

## Notes

SmolVLA, VLA-Adapter, GR00T N1.5 and GR00T N1.6 are 46% to 69% faster than at `c93ca0a`. Most of that is PR #73's fused SYCL graphs for exactly those four models, which landed after that round and are on by default. π0, π0.5 and Evo-1 are 23% to 33% faster. Octo-Small, VLA-JEPA and GR00T N1.7 are unchanged.

`--weight-dtype f16` is 1.5x to 4x slower than the defaults on this card for every model but ACT, Octo-Small and TurboVLA. Flash attention helps ACT, VLA-JEPA and the GR00T models by 4% to 10%.

## Reproducing

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl -G Ninja -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build-sycl -j

# one row, for example SmolVLA
./build-sycl/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
