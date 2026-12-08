# Arduino VENTUNO Q: Hexagon NPU

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

The graph runs on the Hexagon NPU, and ops the NPU rejects run on the CPU
through vla.cpp's fallback wrapper.

## Test setup

| | |
|---|---|
| Device | Arduino VENTUNO Q: Qualcomm QCS8275, 4 Cortex-A78C and 4 Cortex-A55 cores, Hexagon v75 NPU (one CDSP session in use; 4 HVX threads, HMX, 8 MB VTCM), 14 GiB RAM visible |
| Threads | 8 (the default: all hardware threads), for the NPU's CPU fallback; a second table pins 4 threads to the A78C cores |
| Power | CPU governor `performance` (the board boots with `schedutil` and `ondemand`); the NPU in ggml-hexagon's default `burst` power mode |
| OS | Ubuntu 24.04.4 LTS, kernel 6.8.0-1089-qcom, `qcom-fastrpc1` 1.0.15 |
| Toolchain | `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`: Hexagon SDK 6.7.0.0 (tools 21.0.04) |
| Commit | `6b82699` (PR #88 head, branch `chore/llama-v1.0.0`) |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-05 23:51 to 2026-12-06 00:33 (UTC+07) |
| Build | `scripts/build_linux_hexagon.sh` (servers included); HTP skels as built, loaded from the package through `ADSP_LIBRARY_PATH` |
| Runtime flags | defaults; the fastest flags per model are in the third table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**Peak RSS** is the process's peak resident set (`getrusage`, via
`/usr/bin/time`). It leaves out the weights, which live in FastRPC buffers
mapped for the NPU. **System RAM** is the largest drop in the system's
`MemAvailable` while the process ran, sampled every 0.25 s; it counts those
buffers. Nothing else ran on the board.

## Model configuration

Each model runs at its native view count and input size, with weights as
shipped. Checkpoints are the `vrfai/*` GGUFs, and ACT's is
`ravediamond/act-aloha-sim-transfer-cube-gguf`. Settings not listed are the
defaults. Only the models that ran are listed; the others are under
[Not run](#not-run).

| Model | Checkpoint | Views | Input | Lang tokens | Action chunk | Action dim | Action head | Steps |
|---|---|--:|--:|--:|--:|--:|---|--:|
| SmolVLA | `smolvla-libero-gguf` | 2 | 512 | 16 | 50 | 7 | flow matching | 10 |
| Evo-1 | `evo1-libero-gguf` | 1 | 448 | 16 | 50 | 7 | flow matching | 32 |
| Octo-Small | `octo-small-libero-gguf` | 2 | 256 + 128 | 16 | 4 | 7 | DDPM diffusion | 20 |
| TurboVLA | `turbovla-libero-gguf` | 2 | 256 | 16 | 12 | 7 | single-pass decoder | 1 |
| ACT | `act-aloha-sim-transfer-cube-gguf` | 1 | 640 x 480 | - | 100 | 14 | transformer decoder | 1 |
| MolmoAct2 | `molmoact2-libero-gguf` | 2 | 256 | 16 | 10 | 32 | flow matching (action expert) | 10 |
| Cosmos3 Policy | `cosmos3-policy-libero-gguf` | 2 | 256 | 16 | 16 | 10 | video-action diffusion (UniPC) | 30 |

- **Lang tokens** is the synthetic prompt length.
- **Action dim** is the checkpoint's padded width. LIBERO uses the first 7 dims.
- **Octo** needs `VLA_OCTO_UNNORM_DATASET=libero_object`, and takes a 256 px
  primary view and a 128 px wrist view.
- **ACT** is an ALOHA checkpoint (sim transfer cube): no language, a 14-dim
  bimanual state and action, run with `--images 1 --size 640 --height 480`.
- **Evo-1** needs `GGML_HEXAGON_MBUF=256,256` on this board
  (see [Notes](#notes)); every Evo-1 row below has it set.
- **MolmoAct2** (`allenai/MolmoAct2-LIBERO`) runs its bf16 GGUF on two 256 px
  views. Its action expert predicts a 10-step chunk of the 7 LIBERO dims, padded to 32.
- **Cosmos3 Policy** runs its bf16 GGUF. It packs the two 256 px views into one
  320 x 192 canvas and denoises 4 latent video frames together with a 16 x 10
  action chunk (position delta, 6D rotation, gripper) over 30 UniPC steps.

## Latency and memory

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | System RAM MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 150.1 | 168.7 | 168.3 | 177.1 | 61.6 | 198 | 769 |
| TurboVLA | 2 | 256 | 294.3 | 314.5 | 309.7 | 329.7 | - | 194 | 963 |
| ACT | 1 | 640 x 480 | 305.2 | 314.8 | 312.5 | 324.2 | - | 135 | 368 |
| SmolVLA | 2 | 512 | 720.3 | 721.9 | 721.9 | 722.5 | 351.8 | 90 | 1092 |
| Evo-1 | 1 | 448 | 3672.8 | 3714.7 | 3699.4 | 3729.0 | 2239.0 | 263 | 1526 |

### Four threads on the A78C cores

The same protocol with `VLA_N_THREADS=4 taskset -c 0-3`, which keeps the CPU
fallback off the A55 cores. It is faster on every model but SmolVLA, which
runs almost entirely on the NPU and is the same at both thread counts.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | System RAM MiB | vs 8 threads |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 2 | 256 + 128 | 131.3 | 146.4 | 145.9 | 156.9 | 45.7 | 198 | 758 | -13.2% |
| ACT | 1 | 640 x 480 | 209.9 | 221.1 | 221.5 | 232.8 | - | 135 | 345 | -29.8% |
| TurboVLA | 2 | 256 | 220.3 | 229.2 | 229.5 | 230.6 | - | 194 | 1013 | -27.1% |
| SmolVLA | 2 | 512 | 722.9 | 724.7 | 724.7 | 725.7 | 354.6 | 90 | 1147 | +0.4% |
| Evo-1 | 1 | 448 | 3283.5 | 3327.6 | 3320.5 | 3389.7 | 2170.0 | 263 | 1541 | -10.4% |

### Fastest configuration

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults (F16 weights, the Hexagon build's default);
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--flash-attn 0`, because flash attention is on by default in Hexagon builds.

The weight dtype stays F16 in every set, as on the
[IQ-10](qualcomm-iq10.md#fastest-configuration). The screen and the re-run use
four threads on the A78C cores, the faster thread setting above.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Only Evo-1 changes: `--flash-attn 0` moves its attention back to the CPU, which
is 6% faster on four threads. Flash attention stays on by default because it is
far faster for SmolVLA and TurboVLA.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak RSS MiB | System RAM MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | *(defaults)* | 131.3 | 146.4 | 145.9 | 156.9 | 45.7 | 198 | 758 | - |
| ACT | *(defaults)* | 209.9 | 221.1 | 221.5 | 232.8 | - | 135 | 345 | - |
| TurboVLA | *(defaults)* | 220.3 | 229.2 | 229.5 | 230.6 | - | 194 | 1013 | - |
| SmolVLA | *(defaults)* | 722.9 | 724.7 | 724.7 | 725.7 | 354.6 | 90 | 1147 | - |
| Evo-1 | `--flash-attn 0` | 3109.0 | 3122.5 | 3120.7 | 3133.9 | 1957.6 | 263 | 1589 | -6% |

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--flash-attn 0` |
|---|--:|--:|--:|--:|--:|
| Octo-Small | 146.8 | 146.3 | 147.8 | 145.7 | 154.9 |
| ACT | 225.5 | 288.9 | 223.3 | 222.7 | 237.9 |
| TurboVLA | 228.8 | 237.2 | 231.0 | 230.6 | 325.8 |
| SmolVLA | 723.7 | 721.0 | 725.7 | 724.1 | 1020.2 |
| Evo-1 | 3314.2 | 3335.9 | 3361.1 | 3314.2 | 3139.1 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a sampler running from 5 s before it starts. The figures cover only the timed calls (the last `reps x mean` ms before the process exits, less their first 10%). **J / call** is the mean power times the mean latency. **Device idle** is the mean over 30 s with nothing running, after 60 s at rest.

**Board W** is the board's input power from its INA232 monitor (`power1_input` under hwmon, every 0.1 s), so it covers the whole board: SoC, RAM, storage and fan. **Max NSP**, **Max CPU** and **Max DDR** are the hottest NPU, CPU and memory thermal zones, and **A78C MHz** the median clock of the big cores. The NPU's own clock is not exposed to Linux.

**Device idle:** 8.3 W, taken after a reboot (the board had been restarted to clear the leak below).

Measured at the defaults (8 threads).

| Model | mean ms | Board W | p95 W | J / call | Max NSP °C | Max CPU °C | Max DDR °C | A78C MHz |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Octo-Small | 185.2 | 13.7 | 15.4 | 2.54 | 40 | 40 | 38 | 2362 |
| TurboVLA | 324.6 | 14.4 | 15.5 | 4.67 | 42 | 42 | 39 | 2362 |
| ACT | 327.5 | 14.4 | 15.2 | 4.71 | 40 | 41 | 39 | 2362 |
| SmolVLA | 726.8 | 15.7 | 17.1 | 11.43 | 44 | 42 | 40 | 2362 |
| Evo-1 | 3745.4 | 15.3 | 17.2 | 57.37 | 45 | 44 | 41 | 2362 |

## Not run

- **VLA-JEPA**: fails. Right after an NPU restart its buffers now map (at
  `d1fe64b` they did not), but a run of 1 warmup and 2 reps had not finished
  after 10 minutes, with the board's load average near 50. Killing it left
  about 10 GB of memory held in the kernel until the board was rebooted. Not
  retried.
- **π0**: not retried in this round. At `d1fe64b` it failed to map, with the
  default buffer size and with 256 MiB chunks:

  ```text
  ggml-hex: HTP0 buffer mapping failed : domain_id 3 size 1066545152 fd 22 error 0x00000001
  terminate called after throwing an instance of 'std::runtime_error'
    what():  ggml-hex: fastrpc_mmap failed (see log for details)
  ```

- **VLA-Adapter, GR00T N1.5, GR00T N1.6, GR00T N1.7, π0.5**: no result. Each
  failed to map in this round, but only after earlier processes had leaked
  session mappings (see [Notes](#notes)), so this does not show that they
  cannot fit. They were not retried in a fresh session.
- **OpenVLA-OFT**: does not fit. Its 15.1 GB of weights exceed the board's
  14 GiB, and loading it pushed the board into swap until it had to be
  rebooted.
- **BitVLA**: N/A. Its only published GGUF is int2-packed, which only CUDA
  builds load.
- **MolmoAct2, Cosmos3 Policy**: do not fit. Tried on 2026-12-07 at `3f2e3ac`
  (main after PR #88; same package), each in a fresh session right after an NPU
  restart, with `GGML_HEXAGON_MBUF=256,256`. Their bf16 weights (10.1 and
  6.3 GB) are past the mapping limit, and each run aborts after 4 to 6 minutes:

  ```text
  ggml-hex: HTP0 buffer mapping failed : domain_id 3 size 264298496 fd 28 error 0x00000001
  terminate called after throwing an instance of 'std::runtime_error'
  ```

## Notes

**Setting up the board.** The package from `scripts/build_linux_hexagon.sh`
runs unchanged, with no skel processing and nothing installed as root, unlike
the [IQ-10](../backend/hexagon.md#installing-the-skel). The board ships
`libcdsprpc.so.1` without the unversioned name ggml-hexagon opens, and vla.cpp
sets `ADSP_LIBRARY_PATH` by default only on Windows, so:

```bash
ln -s /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 pkg/lib/libcdsprpc.so
export LD_LIBRARY_PATH=$PWD/pkg/lib ADSP_LIBRARY_PATH=$PWD/pkg/lib
```

Without `ADSP_LIBRARY_PATH` the session fails with
`failed to open session ... error 0x80000406`.

**The mapping limit.** ggml-hexagon maps every buffer of a model into the
session when the model loads, in chunks of up to 1 GiB (`GGML_HEXAGON_MBUF`, in
MiB). On this board the kernel refuses a mapping
(`qcom,fastrpc-cb ...: failed to map buffer`) once the total is large enough,
and smaller chunks reach a higher total. Measured with π0:

| Chunk size | Mapped before the first failure |
|---|--:|
| 1 GiB (default) | 1369 MiB |
| 256 MiB (`GGML_HEXAGON_MBUF=256`) | 3181 MiB |

These were measured with π0 at `d1fe64b` (llama.cpp `b11223`).
`GGML_HEXAGON_VMEM` does not move the limit: π0 failed at the same buffer with
it set to 2800, 2000 and 1500. SmolVLA, Octo-Small, TurboVLA and ACT fit at the
defaults, and Evo-1 only with 256 MiB chunks. Upstream reworked buffer
allocation and mapping after this pin
([llama.cpp #32144](https://github.com/ggml-org/llama.cpp/pull/32144)); that
change is later than the `v1.0.0` tag and was not tested here.

**`GGML_HEXAGON_MBUF` changed in `v1.0.0`.** It now takes up to three sizes,
`dynamic,static,total`: the chunk size for compute buffers (default 512 MiB),
for weight buffers (default 1 GiB) and a cap on the total (in MiB unless
suffixed). A single number sets only the compute chunk, so the old
`GGML_HEXAGON_MBUF=256` leaves the weights in 1 GiB chunks, and Evo-1 fails to
map with it. `GGML_HEXAGON_MBUF=256,256` gives the old behaviour.

**Mappings leak between processes.** On this round's software (llama.cpp
`v1.0.0`, kernel 6.8.0-1089-qcom), each process leaves part of the session's
address space mapped after it exits. After a dozen runs of Octo-Small, ACT and
TurboVLA, SmolVLA's 985 MiB buffer no longer maps, and every later process
fails the same way, minutes apart or not:

```text
qcom,fastrpc-cb 26300000.remoteproc:glink-edge:fastrpc:compute-cb@2: failed to map buffer, fd = 18
```

Restarting the CDSP clears it. Every process in this report ran right after
one:

```bash
# as root; remoteproc2 is the CDSP (26300000.remoteproc) on this board
echo stop > /sys/class/remoteproc/remoteproc2/state
echo start > /sys/class/remoteproc/remoteproc2/state
```

The previous round (`d1fe64b`, kernel 6.8.0-1078-qcom) ran the same protocol
without it. The leak comes with the kernel update, not the llama.cpp bump. On
kernel 6.8.0-1089-qcom, right after a CDSP restart, the `b11223` package
(main `297b9c9`) leaks too. It runs Octo-Small, ACT, TurboVLA, SmolVLA and
Evo-1 one process at a time, then every later SmolVLA process fails with the
same `HTP0 buffer mapping failed ... fastrpc_mmap failed`. The `v1.0.0` package
hits it sooner: SmolVLA already fails right after Octo-Small, ACT and TurboVLA,
which now map more of their graphs to the NPU.

**Fidelity**, measured at `d1fe64b`, before this round. `vla_predict_check` on fixed inputs at the Hexagon defaults,
against a CPU-only build (`-DGGML_HEXAGON=OFF`) of the same commit with
`--weight-dtype f32 --flash-attn 0`, as in
[backend/hexagon.md](../backend/hexagon.md#fidelity). The bar is 2.9e-3.

| Model | Views | max\|Δ\| | IQ-10 |
|---|--:|--:|--:|
| SmolVLA | 2 | 5.9e-4 | 7.4e-4 |
| Evo-1 | 1 | 8.1e-4 | 6.2e-4 |
| Octo-Small | 1 | 1.0e-3 | 5.0e-4 |
| TurboVLA | 2 | 4.4e-4 | 3.7e-4 |
| ACT | 1 | 6.1e-4 | 6.1e-4 |

**Against the board's CPU.** The NPU column is this round's four-thread mean.
The CPU columns are the CPU-only build at `d1fe64b`, one process per cell, 2
warmups and 5 reps at its defaults, or 1 warmup and 3 reps where marked F32;
they are not under the protocol above.

| Model | NPU, 4 threads, mean ms | CPU, 4 threads, mean ms | CPU, 8 threads, mean ms |
|---|--:|--:|--:|
| Octo-Small | 146.4 | 266.4 | 336.5 |
| ACT | 221.1 | 498.2 | 616.7 |
| TurboVLA | 229.2 | 1292.6 | 1585.6 |
| SmolVLA | 724.7 | 7416.4 (F32) | 51363.3 |
| Evo-1 | 3327.6 | 19837.4 (F32) | - |

SmolVLA's 51 s is the CPU-only build's default BF16 weights, for which these
cores have no fast matmul; its and Evo-1's four-thread cells use
`--weight-dtype f32`, and Evo-1 was not timed at the default.

**Idle gaps.** `vla-bench --gap-ms` leaves the NPU idle between calls, as a
policy server does. Octo-Small ran 2000 reps with 100 ms gaps (mean 184.5 ms)
and SmolVLA 400 reps with 500 ms gaps (mean 1041.0 ms), both on four threads,
without an error or a stall. The host hang reported on this board upstream
([llama.cpp #30309](https://github.com/ggml-org/llama.cpp/issues/30309)) was
seen with two sessions under `llama-server`; one session in one process is the
only shape tested here, and `vla-server` was not soaked.

## Reproducing

```bash
# on an x86-64 host with Docker
scripts/build_linux_hexagon.sh
# copy build-lnx-htp/pkg to the board, then on the board:
ln -s /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 pkg/lib/libcdsprpc.so
export LD_LIBRARY_PATH=$PWD/pkg/lib ADSP_LIBRARY_PATH=$PWD/pkg/lib

# one row, for example SmolVLA
./pkg/bin/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# the same row on four threads
VLA_N_THREADS=4 taskset -c 0-3 ./pkg/bin/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
