# Benchmarks

Per-device latency and memory for every architecture, measured with `vla-bench` on
synthetic inputs. Most rows ran in December 2026 at `6b82699` (PR #88), llama.cpp
`v1.0.0`: RTX 3090, RTX 3060, RTX 5070 Laptop, Radeon RX 9060 XT, Jetson AGX Orin, Jetson
Orin Nano Super, Apple M4, Arc A380, the five Core Ultra X7 358H rows (Arc B390 SYCL and
OpenVINO, AI Boost NPU, OpenVINO CPU and ggml CPU), Snapdragon X (Hexagon NPU and
Oryon CPU) and Arduino VENTUNO Q. Each of those reports also gives power,
temperature and clocks per model, with the device at its maximum-performance
setting. MolmoAct2 and Cosmos3 Policy were added to those devices a few days later,
at `3f2e3ac` (main after PR #88), whose code differs from `6b82699` only in OpenVINO
files.

The Jetson AGX Thor ran on 2026-12-15 at `91f7369` (v1.0.0) with the CUDA
build and fused-norm fix that came with its report: from `main`, a CMake 3.25+
build such as JetPack 7.1's is not bit-exact on CUDA.

The Ascend A3 (910_9382, CANN) row ran on 2026-12-29 at `5874e60` (PR #95),
llama.cpp `v1.0.0`, on one die of the machine's eight 910_9382 NPUs; only
π0.5 and SmolVLA were on that machine, so its other cells are `n/r`.

The other rows are from earlier rounds at llama.cpp `b11223`. Most ran at `c93ca0a`
(PR #32). The Jetson Orin NX ran at `f7e0f7f`, which differs from `c93ca0a` only by
docs, release tooling and OpenVINO-only scripts. The Qualcomm Dragonwing IQ-10 row
ran at `f0b12ae`, and the Quadro T2000 row at `4a542ed` with the sm_75 changes of
PR #82. Each report lists the device, the build, each model's configuration,
latency and peak memory at the defaults, and the fastest runtime flags for that
device.

The table below gives the minimum latency in ms at the defaults, the one number
every report has. `N/A` means the arch does not run on that backend, and `-`
means the model does not fit or fails there; each report says which and why.
`n/r` means not run.

| Device | Octo-Small | ACT | TurboVLA | VLA-JEPA | VLA-Adapter | GR00T N1.5 | GR00T N1.6 | GR00T N1.7 | BitVLA | SmolVLA | π0 | π0.5 | OpenVLA-OFT | Evo-1 | MolmoAct2 | Cosmos3 Policy |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [RTX 5090 (CUDA), author's numbers](rtx-5090.md) | 2.69 | n/r | 4.88 | 14.3 | 16.0 | 16.1 | 19.4 | 19.5 | 20.8 | 38.2 | 28.8 | 29.2 | 34.5 | 49.1 | n/r | n/r |
| [RTX 3090 (CUDA)](rtx-3090.md) | 4.3 | 3.4 | 7.8 | 23.4 | 30.3 | 33.6 | 32.9 | 30.1 | 19.7 | 57.9 | 90.1 | 89.6 | 128.6 | 98.1 | 204.5 | 1641.3 |
| [RTX 3060 (CUDA)](rtx-3060.md) | 7.0 | 6.9 | 17.4 | 46.5 | 61.1 | 73.4 | 68.6 | 68.7 | 45.0 | 108.3 | 196.0 | 195.9 | - | 190.6 | 444.2 | 4079.3 |
| [RTX 5070 Laptop (CUDA)](rtx-5070-laptop.md) | 4.4 | 4.9 | 12.0 | 32.3 | 46.0 | 62.4 | 58.4 | 51.5 | 28.6 | 73.1 | 145.2 | 145.1 | - | 129.7 | - | 2497.4 |
| [Jetson AGX Thor (CUDA)](jetson-agx-thor.md) | 6.3 | 7.5 | 11.1 | 35.6 | 42.8 | 56.5 | 79.3 | 82.2 | 38.7 | 96.4 | 124.5 | 103.4 | 107.6 | 149.3 | 393.0 | 2396.5 |
| [Radeon RX 9060 XT (ROCm)](rx-9060-xt.md) | 14.1 | 12.9 | 33.9 | 65.8 | 70.2 | 79.2 | 95.0 | 97.3 | N/A | 205.8 | 216.5 | 218.5 | 179.8 | 233.1 | 557.8 | 5225.3 |
| [Jetson AGX Orin (CUDA)](jetson-agx-orin.md) | 11.5 | 12.1 | 25.8 | 55.8 | 77.3 | 93.7 | 99.0 | 91.9 | 72.2 | 157.2 | 263.2 | 261.8 | 294.9 | 289.9 | 692.8 | 6113.8 |
| [Jetson Orin NX 16 GB (CUDA)](jetson-orin-nx.md) | 27.4 | n/r | 79.7 | 176.7 | 270.7 | 260.8 | 252.1 | 251.4 | 269.1 | 411.2 | 739.6 | 742.9 | - | 893.2 | n/r | n/r |
| [Jetson Orin Nano Super (CUDA)](jetson-orin-nano.md) | 25.3 | 28.6 | 66.1 | 113.2 | 174.8 | 210.2 | 194.8 | 176.9 | 164.2 | 320.0 | 617.5 | 622.9 | - | 659.1 | - | - |
| [Apple M4 (Metal)](apple-m4.md) | 21.4 | 45.0 | 64.6 | 242.1 | 309.6 | 364.8 | 330.7 | 320.3 | N/A | 353.9 | 1142.3 | 1142.0 | 1653.2 | 813.0 | 1879.6 | 9848.2 |
| [Intel Arc B390 iGPU (SYCL)](core-ultra-x7-358h.md) | 15.6 | 21.1 | 24.8 | 100.2 | 61.7 | 99.5 | 104.6 | 174.9 | N/A | 60.3 | 265.9 | 271.1 | 433.1 | 264.8 | 877.0 | 2657.0 |
| [Intel Arc B390 iGPU (OpenVINO)](core-ultra-x7-358h.md) | N/A | 7.4 | 27.6 | 109.2 | 160.3 | 99.4 | 107.7 | 113.4 | N/A | 167.7 | 570.7 | 179.9 | 1188.8 | 520.5 | 1213.2 | 1495.4 |
| [Intel Arc A380 (SYCL)](arc-a380.md) | 62.9 | 39.0 | 94.1 | 356.4 | 220.5 | 222.2 | 244.1 | 616.0 | N/A | 227.8 | 709.2 | 635.5 | - | 723.2 | - | - |
| [Quadro T2000 (CUDA)](t2000.md) | 23.2 | 48.3 | 104.9 | 2330.4 | 513.2 | - | n/r | n/r | 1286.3 | 531.9 | n/r | n/r | n/r | 1114.8 | n/r | n/r |
| [Snapdragon X Hexagon NPU](snapdragon-x-hexagon.md) | 93.8 | 127.6 | 196.6 | 516.8 | 687.8 | 523.6 | 717.6 | 698.7 | N/A | 656.8 | 1122.5 | 1112.0 | - | 1660.5 | - | 14017.6 |
| [Qualcomm Dragonwing IQ-10 Hexagon NPU](qualcomm-iq10.md) | 81.2 | 147.7 | 184.0 | 490.2 | 662.0 | 524.7 | 731.7 | 739.2 | N/A | 583.5 | 1127.8 | 1103.9 | 1121.4 | 1650.2 | n/r | n/r |
| [Arduino VENTUNO Q Hexagon NPU](arduino-ventuno-q.md) | 150.1 | 305.2 | 294.3 | - | n/r | n/r | n/r | n/r | N/A | 720.3 | - | n/r | n/r | 3672.8 | - | - |
| [Ascend A3 910_9382 (CANN)](ascend-a3.md) | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | n/r | 330.9 | n/r | 135.2 | n/r | n/r | n/r | n/r |
| [Intel AI Boost NPU (OpenVINO)](core-ultra-x7-358h.md) | N/A | 6.9 | 23.4 | 91.5 | 123.1 | 133.8 | 161.3 | 145.5 | N/A | 153.9 | 413.3 | 409.6 | 408.6 | 253.0 | - | 3470.3 |
| [Intel Core i7-14700F (CPU)](core-i7-14700f.md) | 39.8 | n/r | 195.1 | 825.5 | 1140.6 | 1913.8 | 1627.9 | 1453.4 | N/A | 1689.2 | 6455.7 | 6068.1 | 9869.0 | 4159.6 | n/r | n/r |
| [Intel Core i9-14900HX (CPU)](core-i9-14900hx.md) | 67.0 | n/r | 314.7 | 1227.2 | 1659.3 | 1935.4 | 1688.9 | 1505.5 | N/A | 1822.6 | 6182.1 | 5735.0 | 9126.4 | 4118.2 | n/r | n/r |
| [Intel Core Ultra X7 358H (CPU)](core-ultra-x7-358h.md) | 47.7 | 79.2 | 165.8 | 982.9 | 1401.0 | 1634.5 | 1452.9 | 1312.9 | N/A | 1299.9 | 4912.2 | 4941.7 | 7661.1 | 3301.4 | 7637.5 | 41351.4 |
| [Intel Core Ultra X7 358H (OpenVINO CPU)](core-ultra-x7-358h.md) | N/A | 79.4 | 233.9 | 1301.7 | 1701.0 | 2271.8 | 2115.4 | 1891.6 | N/A | 1626.6 | 7008.7 | 7043.5 | 11157.3 | 4185.6 | 10075.8 | 54396.9 |
| [Intel Core i5-12400F (CPU)](core-i5-12400f.md) | 78.1 | n/r | 392.7 | 1668.5 | 2165.7 | 2681.4 | 2216.8 | 1973.6 | N/A | 2288.4 | 8953.5 | 8637.9 | - | 5435.0 | n/r | n/r |
| [AMD Ryzen 5 5500 (CPU)](ryzen-5-5500.md) | 96.6 | n/r | 475.7 | 2133.0 | 2781.7 | 3447.0 | 2826.0 | 2518.8 | N/A | 3124.3 | 11321.3 | 11225.6 | - | 7347.2 | n/r | n/r |
| [Snapdragon X Oryon (CPU)](snapdragon-x-hexagon.md) | 128.0 | 257.2 | 539.0 | 2397.7 | 3104.5 | 3823.5 | 3544.7 | 2871.1 | N/A | 3032.2 | 13077.2 | 13561.8 | - | 7360.7 | 26483.1 | 126406.0 |

Notes on the table:

- MolmoAct2 (10.1 GB of bf16 weights) and Cosmos3 Policy (6.3 GB) were measured
  only on the devices of the December round, so the earlier rows are `n/r`. They
  do not fit on the 6-8 GB devices, and on the VENTUNO Q they exceed the Hexagon
  NPU's mapping limit. MolmoAct2 did not finish compiling for the AI Boost NPU
  within an hour.
- Cosmos3 Policy's cells on Arm hosts (Apple M4, Jetson AGX Orin, Snapdragon X)
  are a latency only. There its actions are off by 0.2 to 0.4 from the x86 CPU
  reference on every backend, against 2e-2 or less on every x86 backend. The
  cause is in host-side code, not in a backend, and is not yet fully found; the
  M4 report has the details. MolmoAct2 matches on every backend checked.
- Cosmos3 Policy on the Arc B390 OpenVINO row changes speed from call to call,
  between 1.5 s and 4.8 s, so its mean (2.3 s) is well above the minimum in the
  table.
- ACT runs its ALOHA checkpoint on one 640x480 view. The rows from earlier
  rounds did not measure it (`n/r`), apart from the IQ-10 and the T2000.
- The IQ-10 row runs F16 weights, the default there. Its report also measures
  Q8_0 and Q4_0 files for each model, with their fidelity:
  [Q8_0 weights](qualcomm-iq10.md#q8_0-weights).
- The Quadro T2000 row is the default sm_75 build on a GPU without tensor cores.
  GR00T N1.5 does not fit at the defaults there.
- The Jetson AGX Thor's OpenVLA-OFT cell is the fastest of its three
  processes; the other two, and eight more, ran at 131-133 ms. Its report
  has the details.
- The RTX 5090 row comes from the PR #32 author and was not re-measured. Its
  numbers are a minimum over 5 alternating rounds, not the protocol the other
  reports use (3 warmups + 20 timed reps, best of 3 processes).
- On the i7-14700F, `min` for TurboVLA, VLA-JEPA and VLA-Adapter catches boost
  power at the start of a process and sits about 30% below `p50`. Its report
  explains this.
- The Core Ultra X7 358H rows ran at a 45 W long-term power limit (PL1), which
  `thermald` lowers when the package runs hot. On the two CPU rows PL1 stayed at
  45 W for only 14-26% of the time, and on the ggml CPU row `min` sits up to 6%
  below `p50`. On that row, Octo-Small and TurboVLA also run at one of two
  speeds, set by the machine's state rather than the code; the report has the
  details.
- On the Arc B390 SYCL row, the SYCL defaults include PR #73's fused graphs for
  SmolVLA, VLA-Adapter, GR00T N1.5 and GR00T N1.6. SYCL there goes through the
  OpenCL adapter, because the Level Zero adapter crashes with that machine's
  compute runtime (26.22) and loader (1.16.1).
- The OpenVINO rows have no Octo-Small, because OpenVINO cannot translate its
  GroupNorm yet.
- π0's AI Boost NPU cell is a latency only. On 48 inputs against the ggml CPU
  build at F32, its gripper flips one step early in 1 chunk in 48, as on the GPU
  at F16; the NPU has no F32 mode. The report and
  [`docs/backend/ov.md`](../backend/ov.md) have the numbers.
- The Ascend A3 row is one die of a 910_9382 machine, picked with
  `VLA_DEVICE`; the first process on a freshly idle die runs up to 28% slower
  than the best of its three, so its report gives the best, and the
  NPU-vs-CPU fidelity for its two models is in
  [`docs/backend/cann.md`](../backend/cann.md#fidelity).
- The Snapdragon X Oryon (CPU) row is slower than at `b11223` for every model
  with F16 weights, by 35% to 60%. The same binary's NPU row is 1.5x to 10x
  faster. An x86 CPU shows no such change. The report has the back-to-back A/B.
