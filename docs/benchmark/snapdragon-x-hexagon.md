# Snapdragon X: Hexagon NPU and Oryon CPU

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

One `build-wos-htp` binary covers both sections. By default the graph runs on the Hexagon NPU, and
ops the NPU rejects run on the CPU through vla.cpp's fallback wrapper. `VLA_DEVICE=cpu` skips the
NPU, so the same binary gives the CPU numbers.

## Test setup

| | |
|---|---|
| Device | ASUS Vivobook 14 X1407QA laptop: Snapdragon X X1-26-100 (8 Oryon cores), Hexagon v73 NPU (driver 30.0.220.3000), 16 GB RAM (15.6 GiB visible) |
| Threads | 8 (the default: all hardware threads), for the CPU runs and the NPU's CPU fallback |
| Power | on AC power with the battery full, Windows power plan `Balanced` with the `Best performance` power mode overlay |
| OS | Windows 11 Home, build 26300 (26H2) |
| Toolchain | Visual Studio clang 22.1.3, Hexagon SDK 6.7.0.0 (tools 21.0.04) |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-06 00:01 to 04:40 (UTC+07) |
| MolmoAct2, Cosmos3 Policy | 2026-12-07 19:41 to 2026-12-08 04:16 (UTC+07) at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO files; same build |
| Build | `scripts/build_windows_snapdragon.ps1 -Backend htp -HtpCert <cert.pfx> -LlamaDir <llama.cpp v1.0.0>` (servers included) |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. Power from one extra ~30 s process per model (see below). |

**Peak working set** is the process's peak working set from `GetProcessMemoryInfo`. On the NPU the weights live in FastRPC shared memory, which counts toward the working set. **Peak private** is the process's peak private commit (`PeakPagefileUsage`).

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

### How the fastest configuration is picked

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`;
- `--flash-attn 0`, because flash attention is on by default in Hexagon builds.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention, bf16 activations and lower-precision weights can move the
action chunk. Success rates measured at the defaults therefore do not carry over
to these rows.

## Latency and memory: Hexagon NPU (with CPU fallback)

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak working set MiB | Peak private MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 93.8 | 103.9 | 103.3 | 112.5 | 18.9 | 647 | 219 |
| ACT | 1 | 640 x 480 | 127.6 | 140.5 | 137.4 | 146.3 | - | 384 | 143 |
| TurboVLA | 2 | 256 | 196.6 | 221.3 | 224.4 | 239.5 | - | 904 | 209 |
| GR00T N1.5 | 1 | 224 | 523.6 | 539.9 | 536.3 | 547.6 | 140.5 | 3534 | 168 |
| VLA-JEPA | 1 | 256 | 516.8 | 575.8 | 568.8 | 617.1 | 289.5 | 3865 | 1119 |
| SmolVLA | 2 | 512 | 656.8 | 657.9 | 657.8 | 659.0 | 306.9 | 1075 | 331 |
| VLA-Adapter | 1 | 224 | 687.8 | 724.7 | 718.1 | 757.6 | 319.8 | 2776 | 862 |
| GR00T N1.6 | 1 | 224 | 717.6 | 745.0 | 742.6 | 777.6 | 306.9 | 5575 | 369 |
| GR00T N1.7 | 1 | 256 | 698.7 | 753.3 | 753.3 | 785.6 | 295.2 | 4951 | 654 |
| π0.5 | 2 | 224 | 1112.0 | 1118.4 | 1118.6 | 1121.2 | 281.9 | 5669 | 245 |
| π0 | 2 | 224 | 1122.5 | 1138.3 | 1139.3 | 1145.1 | 284.2 | 5393 | 245 |
| Evo-1 | 1 | 448 | 1660.5 | 1683.0 | 1683.4 | 1700.3 | 725.3 | 1524 | 276 |
| Cosmos3 Policy | 2 | 256 | 14017.6 | 14460.0 | 14429.7 | 14668.0 | 359.1 | 6671 | 1579 |

### Fastest configuration: Hexagon NPU (with CPU fallback)

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak working set MiB | Peak private MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 93.8 | 103.9 | 103.3 | 112.5 | 18.9 | 647 | 219 | - |
| ACT | `--flash-attn --mm-prec default` | 116.5 | 128.1 | 125.7 | 137.8 | - | 384 | 143 | -9% |
| TurboVLA | *(defaults)* | 196.6 | 221.3 | 224.4 | 239.5 | - | 904 | 209 | - (re-run of `--mm-prec default`: 221.9, not >3% faster) |
| VLA-JEPA | `--weight-dtype bf16 --flash-attn` | 402.9 | 480.8 | 470.3 | 552.7 | 268.9 | 3865 | 1119 | -16% |
| GR00T N1.5 | *(defaults)* | 523.6 | 539.9 | 536.3 | 547.6 | 140.5 | 3534 | 168 | - |
| GR00T N1.6 | `--weight-dtype f16 --flash-attn` | 579.5 | 591.0 | 589.2 | 602.9 | 146.6 | 4573 | 178 | -21% |
| SmolVLA | *(defaults)* | 656.8 | 657.9 | 657.8 | 659.0 | 306.9 | 1075 | 331 | - |
| GR00T N1.7 | `--weight-dtype f16 --flash-attn` | 634.7 | 704.8 | 703.5 | 751.2 | 271.6 | 4949 | 653 | -6% |
| VLA-Adapter | *(defaults)* | 687.8 | 724.7 | 718.1 | 757.6 | 319.8 | 2776 | 862 | - |
| π0.5 | *(defaults)* | 1112.0 | 1118.4 | 1118.6 | 1121.2 | 281.9 | 5669 | 245 | - |
| π0 | *(defaults)* | 1122.5 | 1138.3 | 1139.3 | 1145.1 | 284.2 | 5393 | 245 | - |
| Evo-1 | *(defaults)* | 1660.5 | 1683.0 | 1683.4 | 1700.3 | 725.3 | 1524 | 276 | - |
| Cosmos3 Policy | *(defaults)* | 14017.6 | 14460.0 | 14429.7 | 14668.0 | 359.1 | 6671 | 1579 | - |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--flash-attn 0` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 103.2 | 106.1 | 104.3 | 106.4 | 104.7 | 103.0 | 108.3 | 113.4 | 106.0 |
| ACT | 149.9 | 176.7 | 137.0 | 135.5 | 177.6 | 140.5 | 186.4 | 143.9 | 194.7 |
| TurboVLA | 232.4 | 227.4 | 222.2 | 230.0 | 229.5 | 226.3 | 225.1 | 229.2 | 331.5 |
| GR00T N1.5 | 537.8 | 538.5 | 536.1 | 542.5 | 540.7 | 540.8 | 541.6 | 536.5 | 1097.4 |
| VLA-JEPA | 591.6 | 509.8 | 586.2 | 529.3 | 617.8 | 487.4 | 583.0 | 523.2 | 628.8 |
| SmolVLA | 660.0 | 659.9 | 658.5 | 659.5 | 659.8 | 661.4 | 661.4 | 660.0 | 974.8 |
| VLA-Adapter | 744.0 | 740.0 | 739.1 | 750.0 | 746.5 | 741.3 | 736.2 | 737.2 | 1266.5 |
| GR00T N1.6 | 716.8 | 727.0 | 726.4 | 723.4 | 588.6 | 593.7 | 586.5 | 583.1 | 1129.6 |
| GR00T N1.7 | 749.5 | 770.6 | 775.2 | 743.1 | 756.0 | 730.0 | 760.1 | 718.9 | 759.5 |
| π0.5 | 1120.7 | 1117.8 | 1117.9 | 1120.0 | 1119.5 | 1119.2 | 1117.6 | 1118.3 | 2718.4 |
| π0 | 1135.9 | 1142.7 | 1132.1 | 1138.6 | 1136.5 | 1141.7 | 1133.1 | 1144.4 | 2700.7 |
| Evo-1 | 1690.2 | 1679.5 | 1678.1 | 1686.5 | 1699.1 | 1691.2 | 1678.5 | 1676.6 | 2901.2 |
| Cosmos3 Policy | 14528.9 | 14416.5 | 14643.8 | 14443.4 | 14955.7 | 14338.3 | 14527.5 | 14645.2 | 25568.9 |

</details>

## Latency and memory: Oryon CPU (`VLA_DEVICE=cpu`)

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak working set MiB | Peak private MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 128.0 | 134.4 | 131.4 | 140.5 | 14.4 | 623 | 730 |
| ACT | 1 | 640 x 480 | 257.2 | 286.6 | 283.3 | 308.9 | - | 239 | 239 |
| TurboVLA | 2 | 256 | 539.0 | 590.4 | 608.0 | 630.7 | - | 852 | 1020 |
| VLA-JEPA | 1 | 256 | 2397.7 | 2555.8 | 2467.4 | 2853.7 | 846.5 | 3818 | 4881 |
| GR00T N1.7 | 1 | 256 | 2871.1 | 3047.4 | 2908.4 | 3288.8 | 845.2 | 4878 | 5453 |
| SmolVLA | 2 | 512 | 3032.2 | 3118.8 | 3079.6 | 3228.0 | 1888.9 | 1049 | 1337 |
| VLA-Adapter | 1 | 224 | 3104.5 | 3281.4 | 3195.8 | 3546.7 | 1858.0 | 2730 | 3510 |
| GR00T N1.6 | 1 | 224 | 3544.7 | 3776.1 | 3611.5 | 4036.7 | 1425.6 | 5330 | 5457 |
| GR00T N1.5 | 1 | 224 | 3823.5 | 4157.5 | 4288.6 | 4327.0 | 1064.0 | 3477 | 3588 |
| Evo-1 | 1 | 448 | 7360.7 | 8197.9 | 8264.3 | 8525.8 | 3610.5 | 1354 | 1494 |
| π0 | 2 | 224 | 13077.2 | 15109.3 | 14966.0 | 15847.8 | 2283.5 | 5302 | 5454 |
| π0.5 | 2 | 224 | 13561.8 | 15201.7 | 15205.9 | 16016.6 | 2293.0 | 5644 | 5676 |
| MolmoAct2 | 2 | 256 | 26483.1 | 27811.6 | 27721.1 | 28522.9 | 5.6 | 8685 | 8738 |
| Cosmos3 Policy | 2 | 256 | 126406.0 | 130371.8 | 128890.1 | 132749.1 | 1074.8 | 6284 | 7684 |

### Fastest configuration: Oryon CPU (`VLA_DEVICE=cpu`)

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak working set MiB | Peak private MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 128.0 | 134.4 | 131.4 | 140.5 | 14.4 | 623 | 730 | - (re-run of `--weight-dtype bf16 --flash-attn`: 152.2, not >3% faster) |
| ACT | *(defaults)* | 257.2 | 286.6 | 283.3 | 308.9 | - | 239 | 239 | - (re-run of `--weight-dtype f16`: 288.4, not >3% faster) |
| TurboVLA | `--weight-dtype f16 --flash-attn` | 496.2 | 508.4 | 505.8 | 519.7 | - | 487 | 655 | -14% |
| VLA-JEPA | *(defaults)* | 2397.7 | 2555.8 | 2467.4 | 2853.7 | 846.5 | 3818 | 4881 | - (re-run of `--weight-dtype f16`: 2679.8, not >3% faster) |
| GR00T N1.7 | *(defaults)* | 2871.1 | 3047.4 | 2908.4 | 3288.8 | 845.2 | 4878 | 5453 | - |
| SmolVLA | *(defaults)* | 3032.2 | 3118.8 | 3079.6 | 3228.0 | 1888.9 | 1049 | 1337 | - (re-run of `--weight-dtype f16`: 3475.7, not >3% faster) |
| VLA-Adapter | *(defaults)* | 3104.5 | 3281.4 | 3195.8 | 3546.7 | 1858.0 | 2730 | 3510 | - (re-run of `--weight-dtype f16`: 3595.8, not >3% faster) |
| GR00T N1.6 | *(defaults)* | 3544.7 | 3776.1 | 3611.5 | 4036.7 | 1425.6 | 5330 | 5457 | - (re-run of `--weight-dtype f16`: 3703.7, not >3% faster) |
| GR00T N1.5 | *(defaults)* | 3823.5 | 4157.5 | 4288.6 | 4327.0 | 1064.0 | 3477 | 3588 | - |
| Evo-1 | *(defaults)* | 7360.7 | 8197.9 | 8264.3 | 8525.8 | 3610.5 | 1354 | 1494 | - (re-run of `--weight-dtype f16`: 8572.0, not >3% faster) |
| π0 | *(defaults)* | 13077.2 | 15109.3 | 14966.0 | 15847.8 | 2283.5 | 5302 | 5454 | - |
| π0.5 | *(defaults)* | 13561.8 | 15201.7 | 15205.9 | 16016.6 | 2293.0 | 5644 | 5676 | - |
| MolmoAct2 | *(defaults)* | 26483.1 | 27811.6 | 27721.1 | 28522.9 | 5.6 | 8685 | 8738 | - |
| Cosmos3 Policy | *(defaults)* | 126406.0 | 130371.8 | 128890.1 | 132749.1 | 1074.8 | 6284 | 7684 | - |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` | `--flash-attn 0` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 158.8 | 154.3 | 147.6 | 153.7 | 158.3 | 146.4 | 147.3 | 150.8 | 151.6 |
| ACT | 304.5 | 304.7 | 354.6 | 327.0 | 365.6 | 369.8 | 291.0 | 295.2 | 304.0 |
| TurboVLA | 682.6 | 699.0 | 627.8 | 618.8 | 1135.4 | 1135.8 | 543.0 | 506.7 | 643.2 |
| VLA-JEPA | 2734.4 | 2538.6 | 2694.8 | 2516.0 | 5938.2 | 5906.8 | 2406.8 | 2518.9 | 2750.7 |
| GR00T N1.7 | 3026.2 | 3006.9 | 3026.9 | 3111.7 | 7170.2 | 7320.7 | 3007.2 | 3011.6 | 3046.4 |
| SmolVLA | 3521.1 | 3535.0 | 3697.6 | 3488.2 | 6737.0 | 6709.4 | 3194.7 | 3472.8 | 3923.0 |
| VLA-Adapter | 3532.6 | 3557.1 | 3514.3 | 3548.7 | 7504.1 | 7545.2 | 3184.2 | 3557.8 | 3718.9 |
| GR00T N1.6 | 3805.7 | 3797.7 | 3713.1 | 3717.4 | 7855.1 | 7852.6 | 3217.7 | 3257.8 | 3786.7 |
| GR00T N1.5 | 4238.1 | 4744.9 | 4274.9 | 4332.0 | 10079.3 | 10018.9 | 4413.0 | 4657.4 | 4759.1 |
| Evo-1 | 8710.8 | 8863.9 | 8459.0 | 8439.4 | 16524.3 | 16325.3 | 8213.7 | 8260.5 | 9250.3 |
| π0 | 16089.2 | 16100.9 | 16258.8 | 16148.8 | 32070.8 | 31218.6 | 15882.0 | 16141.0 | 16336.8 |
| π0.5 | 16009.3 | 15891.8 | 16147.4 | 16108.9 | 31767.9 | 31216.7 | 15793.8 | 15667.7 | 15934.2 |
| MolmoAct2 | 28586.8 | 28002.6 | 28549.0 | 27785.8 | 53045.1 | 52649.1 | 28523.5 | 27966.3 | 29236.1 |
| Cosmos3 Policy | 134710.7 | 137935.5 | 138050.9 | 139595.1 | 278094.3 | 278377.2 | 139261.0 | 139642.6 | 141555.4 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**System W** comes from the Windows `Energy Meter` performance counters, read every 0.2 s: power is the change in the `sys` instance's energy counter over time. It is the whole laptop's draw. The laptop sat on AC power with the battery full, so the USB-C input meter (`psu_usb`) tracks it to within 0.1 W. **CPU W** is the sum of the two Oryon clusters' energy meters. **Max °C** is the hottest ACPI thermal zone. **CPU MHz** is the median `Processor Information` actual frequency, one figure when both clusters agree and cluster 0 / cluster 1 otherwise. Windows exposes no NPU power, clock or temperature counter, so the NPU shows up only in the system figure.

**Device idle:** 5.7 W (CPU clusters 1.2 W), sampled after the run. The 5 s before each model read 6 to 16 W, because the laptop's own background work (Defender, search indexing, an open browser) came and went during the run. So the NPU rows, which draw only 10 to 21 W, carry a few watts of that noise. The CPU rows, at 31 to 36 W, carry proportionally less.

### Hexagon NPU (with CPU fallback)

| Model | mean ms | System W | p95 W | J / call | CPU W | Max °C | CPU MHz | CPU util % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 111.5 | 15.2 | 19.0 | 1.69 | 5.0 | 54 | 2957 | 29 |
| ACT | 131.1 | 20.9 | 23.6 | 2.74 | 7.7 | 58 | 2957 | 53 |
| TurboVLA | 223.2 | 13.4 | 15.1 | 2.99 | 3.8 | 54 | 2957 | 31 |
| GR00T N1.5 | 536.8 | 17.4 | 18.5 | 9.35 | 3.2 | 56 | 2957 | 13 |
| VLA-JEPA | 564.4 | 14.9 | 16.7 | 8.39 | 3.6 | 54 | 2957 | 29 |
| SmolVLA | 660.5 | 10.1 | 12.0 | 6.64 | 0.9 | 51 | 2601 / 2540 | 4 |
| VLA-Adapter | 727.7 | 12.9 | 14.4 | 9.42 | 3.3 | 51 | 2952 | 24 |
| GR00T N1.6 | 738.1 | 17.4 | 22.4 | 12.81 | 6.7 | 60 | 2920 / 2951 | 13 |
| GR00T N1.7 | 750.7 | 18.1 | 19.4 | 13.55 | 4.3 | 56 | 2957 | 21 |
| π0.5 | 1111.3 | 18.2 | 20.3 | 20.19 | 3.2 | 56 | 2957 / 1479 | 9 |
| π0 | 1137.6 | 12.2 | 14.0 | 13.86 | 0.9 | 55 | 2558 / 2691 | 3 |
| Evo-1 | 1678.6 | 21.1 | 27.6 | 35.37 | 7.0 | 58 | 2954 | 19 |
| Cosmos3 Policy | 14646.2 | 18.3 | 21.8 | 268.17 | 5.3 | 62 | 2957 | 40 |

### Oryon CPU (`VLA_DEVICE=cpu`)

| Model | mean ms | System W | p95 W | J / call | CPU W | Max °C | CPU MHz | CPU util % |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 158.2 | 34.7 | 38.1 | 5.48 | 20.0 | 68 | 2611 | 88 |
| ACT | 311.0 | 33.5 | 35.8 | 10.42 | 19.0 | 69 | 2611 | 88 |
| TurboVLA | 663.7 | 36.1 | 40.7 | 23.96 | 21.3 | 72 | 2611 | 88 |
| VLA-JEPA | 2896.7 | 33.7 | 43.2 | 97.53 | 19.5 | 73 | 2381 | 81 |
| GR00T N1.7 | 3424.7 | 35.2 | 43.2 | 120.41 | 20.6 | 74 | 2381 | 81 |
| SmolVLA | 3610.5 | 32.8 | 38.2 | 118.53 | 19.6 | 72 | 2381 | 81 |
| VLA-Adapter | 3634.9 | 33.9 | 42.8 | 123.22 | 20.5 | 73 | 2381 | 81 |
| GR00T N1.6 | 4351.3 | 33.6 | 43.3 | 146.12 | 18.7 | 74 | 2381 | 81 |
| GR00T N1.5 | 4885.6 | 33.1 | 42.5 | 161.57 | 19.0 | 74 | 2189 | 74 |
| Evo-1 | 8630.9 | 31.7 | 35.4 | 273.94 | 18.9 | 72 | 2381 | 81 |
| π0 | 16183.8 | 31.0 | 34.6 | 501.70 | 18.1 | 75 | 2189 | 74 |
| π0.5 | 16190.3 | 31.2 | 37.5 | 505.46 | 18.2 | 75 | 2189 | 74 |
| MolmoAct2 | 28362.1 | 25.1 | 28.1 | 711.89 | 14.0 | 75 | 1920 | 65 |
| Cosmos3 Policy | 141906.4 | 25.5 | 30.0 | 3615.78 | 14.1 | 76 | 1920 | 65 |

## Not run

### Hexagon NPU (with CPU fallback)

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it:

  ```text
  vla(bitvla): int2-packed GGUF requires a CUDA build (VLA_BITVLA_CUDA_KERNELS); use the bf16 GGUF for CPU.
  ```
- **OpenVLA-OFT**: not attempted. Its 14 GiB of weights do not fit next to Windows in 16 GB of RAM.
- **MolmoAct2**: does not fit. The NPU session maps about 3 GB (`vmem 3137445888`), and its 10.1 GB of weights fail to map, also with `GGML_HEXAGON_MBUF=256,256`:

  ```text
  ggml-hex: HTP0 buffer mapping failed : domain_id 3 size 1059196928 fd 87 error 0x00000200
  ggml-hex: HTP0 possibly out of IOVA space, try --no-host
  ```

### Oryon CPU (`VLA_DEVICE=cpu`)

- **BitVLA**: N/A off CUDA. The only published GGUF is int2-packed, and only CUDA builds load it:

  ```text
  vla(bitvla): int2-packed GGUF requires a CUDA build (VLA_BITVLA_CUDA_KERNELS); use the bf16 GGUF for CPU.
  ```
- **OpenVLA-OFT**: not attempted. Its 14 GiB of weights do not fit next to Windows in 16 GB of RAM.

## Notes

`ADSP_LIBRARY_PATH` must be unset, or name the skels built with the binary. On this machine it pointed at the skels of an older llama.cpp build (b11201). With those loaded, every model aborted at its first graph with `ggml-hex: dspqueue_read failed: 0x00000072`. With it unset, the backend loads the skels next to the executable, and every model runs.

llama.cpp v1.0.0 needs Hexagon SDK 6.7 (tools 21) on Windows. It always builds the v85 skel as well as v73, and with SDK 6.6 (tools 19.0.07) that skel fails to compile: `hvx-copy.h:289: call to undeclared function 'Q6_Vw_equals_Vsf'`.

The NPU rows are 1.5x to 10x faster than at b11223 (`c93ca0a`, 2026-09-30): SmolVLA 1246.9 -> 657.9 ms mean, π0 5739.3 -> 1138.3, π0.5 9363.2 -> 1118.4, Evo-1 7292.2 -> 1683.0, TurboVLA 2292.7 -> 221.3. Most of it is llama.cpp v1.0.0's Hexagon backend taking ops that used to fall back to the CPU (GELU_ERF, POOL_2D, softmax and flash attention for TurboVLA), the same gains the VENTUNO Q showed with this build. The power mode differs too: this round ran with the `Best performance` overlay, the last one on plain `Balanced`.

The default weight dtype is F16. On the CPU, `--weight-dtype f16` tracks the defaults and `--weight-dtype bf16` is about 2x slower. On the NPU, `--weight-dtype bf16` now costs nothing, where at b11223 it was 3x to 10x slower. TurboVLA's checkpoint is F32 and stays F32 at the defaults. On the NPU that no longer matters (it was 4x slower than `--weight-dtype f16` at b11223); on the CPU, `--weight-dtype f16 --flash-attn` still saves 14%.

The CPU rows of the models that run F16 weights are 35% to 60% slower than at b11223, and most of that is the build, not the laptop. TurboVLA, whose checkpoint is F32, does not move (590.4 against 591.2 ms), and Octo-Small, also F32, is 20% slower, no more than the laptop alone accounts for (below). That points at the F16 matrix path. Back to back on 2026-12-06, the b11223 binary (`c93ca0a`) and this one ran SmolVLA on the CPU at 2304 and 2498 ms against 3086 and 3267 ms mean with 8 threads, and at 3904 and 4122 ms against 5769 and 5778 ms with `VLA_N_THREADS=4`. Both binaries have the same compiler flags (`-march=armv8.7a+fp16+dotprod+i8mm`). The same A/B on an x86 desktop CPU under Linux (i5-12400F, b11223 `297b9c9` against this branch) shows no change (2305 vs 2292 ms), so the slowdown is in the Arm CPU path. It is not yet pinned to a commit. The rest is the laptop: the b11223 binary itself ran Octo-Small at 133 ms against 112 ms in September, with Windows' background work running. The CPU rows also vary more than on the desktop hosts: π0.5's `min` is 13.6 s against a 15.2 s `mean`.

**Cosmos3 Policy's actions are wrong on this laptop**, on the NPU and the CPU alike; its rows are a latency only. On 16 fixed inputs against the x86 CPU build with F32 weights, Cosmos3 Policy's actions match to within 2e-2 (max error over the 10 action dims) on every x86 host: CUDA, ROCm, SYCL, the three OpenVINO devices and the CPU. On every Arm host they are off by 0.2 to 0.4: the Apple M4 (Metal, and a build without Metal), the Jetson AGX Orin (CUDA and CPU), and the Snapdragon X (Hexagon NPU and Oryon CPU). Each host's backends agree with each other to about 1e-3, so the difference comes from host-side code, not from a backend. Part of it is known: the video noise is drawn with `std::normal_distribution`, whose algorithm is left to the C++ library, and libc++ (macOS) draws different numbers than libstdc++ (Linux). The Jetson draws the same noise as x86 and still differs, so there is a second cause, not yet found. On 8 inputs through `vla_predict_check`, the NPU's largest error is 0.71, on a gripper dim.

The Hexagon NPU runs Cosmos3 Policy with flash attention on by default. With `--flash-attn 0` it takes 25.6 s instead of 14.4 s per call.

## Reproducing

```powershell
.\scripts\build_windows_snapdragon.ps1 -Backend htp -LlamaDir <llama.cpp v1.0.0> -HtpCert <cert.pfx>
Remove-Item Env:ADSP_LIBRARY_PATH -ErrorAction SilentlyContinue

# one row on the NPU, for example SmolVLA
.\build-wos-htp\bin\vla-bench.exe --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
# the same row on the CPU
$env:VLA_DEVICE = "cpu"; .\build-wos-htp\bin\vla-bench.exe --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
