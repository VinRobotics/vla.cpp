# Ascend A3 / 910_9382 (CANN)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

One build covers two backends: the NPU through ggml-cann, and ggml's CPU
backend for the ops CANN rejects. Every run below selects the NPU with
`VLA_DEVICE=13`, one die of the machine's eight 910_9382 NPUs (two dies each).
`docs/backend/cann.md` describes the backend, its op coverage and the
fidelity check.

## Test setup

| | |
|---|---|
| Device | Ascend 910_9382 die (Atlas A3), 24 AI cores, 64 GiB HBM, rated AI-core clock 1800 MHz; one die of 16 on the machine |
| Host | Kunpeng 920 7285Z, aarch64, 640 cores, 3.0 TiB RAM; the CPU fallback uses 16 threads (the default cap) |
| Power | Defaults: no fixed power or clock mode is exposed; the die ramps its AI-core clock between 800 and 1800 MHz with load |
| OS | Ubuntu 22.04.5 LTS, kernel 5.10.0 (aarch64 host kernel) |
| Driver / toolkit | NPU driver and npu-smi 26.0.rc1, CANN toolkit 9.0.0, gcc 11.4.0, CMake 3.22.1 |
| Commit | `19ded60` (`cann-ascend-backend`, PR #95); the π0.5 rows were measured at `5874e60` — `19ded60` touches only SmolVLA and π0.5's output is re-verified bit-identical |
| llama.cpp | `v1.0.0` |
| Date | 2026-12-30 (SmolVLA rows, at `19ded60`); 2026-12-29 03:16 to 03:32 (UTC, π0.5 rows) |
| Build | `-DCMAKE_BUILD_TYPE=Release -DGGML_CANN=ON -DVLA_BUILD_TESTS=ON` |
| Runtime flags | defaults; the fastest flags per model are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**NPU HBM** is the GEMM weight buffer the engine keeps resident on the die,
printed at load; it is constant through the run. **Peak RSS** is
`getrusage`'s `ru_maxrss` of the `vla-bench` process, which covers the host
side. `npu-smi` reports HBM usage only per die, not per process, so the
activations in HBM are not attributed to a process.

## Model configuration

Each model runs at its native view count and input size, with weights as
shipped. Checkpoints are the `vrfai/*` GGUFs; the machine has no external
network, so they came from a local mirror and their sha256 could not be
checked against Hugging Face. Settings not listed are the defaults.

| Model | Checkpoint | Views | Input | Lang tokens | Action chunk | Action dim | Action head | Steps |
|---|---|--:|--:|--:|--:|--:|---|--:|
| SmolVLA | `smolvla-libero-gguf` | 2 | 512 | 16 | 50 | 7 | flow matching | 10 |
| π0.5 | `pi05-libero-gguf` | 2 | 224 | 16 | 50 | 7 | flow matching | 10 |

Only these two checkpoints were on the machine (see [Not run](#not-run)).

## Latency and memory

Rows are sorted by latency. `vision ms` is `-` for archs that do not time their
vision stage separately.

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | NPU HBM MiB | Peak RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| π0.5 | 2 | 224 | 135.2 | 135.6 | 135.6 | 135.8 | 29.3 | 5171 | 1726 |
| SmolVLA | 2 | 512 | 140.5 | 140.9 | 140.9 | 141.3 | 21.3 | 985 | 1740 |

π0.5's resident weights are 5.05 GiB (the engine keeps GEMM weights in BF16 in
HBM, against 10.09 GiB of F32 on the CPU-only build); SmolVLA's weight buffer
is 985 MiB.

> **Caution**: at `19ded60` SmolVLA fails the fidelity bar (max|Δ| 2.0 against
> 2.9e-3, [backend/cann.md](../backend/cann.md#fidelity)); its latency rows
> describe the speed of that failing path. π0.5 passes unchanged.

### Fastest configuration

We screen each model over these runtime flag sets, then re-run the fastest set
under the full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the
screen and in the full re-run.

Flash attention, bf16 activations and lower-precision weights can move the
action chunk. Success rates measured at the defaults therefore do not carry over
to these rows.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | NPU HBM MiB | Peak RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| π0.5 | `--weight-dtype f16 --flash-attn` | 122.8 | 123.0 | 123.0 | 123.2 | 29.0 | 5171 | 1805 | -9% |
| SmolVLA | *(defaults)* | 140.5 | 140.9 | 140.9 | 141.3 | 21.3 | 985 | 1740 | - |

SmolVLA's `--weight-dtype f16` won its screen (132.7 against 142.9 ms) but the
full 3-process re-run came out at 142.1 ms, above the defaults' 140.9, so the
defaults stand. Its `--flash-attn` rows sit back near 370 ms: the flag only
fuses the SigLIP tower, whose F32 `FLASH_ATTN_EXT` CANN rejects, so the tower
falls back to the CPU (vision ~250 ms).

<details><summary>Screen means (ms) per flag set</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| π0.5 | 142.0 | 143.5 | 155.8 | 143.9 | 143.0 | 135.6 | 125.0 | 122.7 |
| SmolVLA | 142.9 | 370.3 | 143.8 | 379.4 | 145.3 | 379.9 | 132.7 | 369.1 |

</details>

## Power, temperature and clocks

Each model runs one more process at the defaults, sized to about 30 s of timed
calls (3 warmups, then `ceil(30000 / mean ms)` reps, at least 20), with a
sampler running from 5 s before it starts. The figures cover only the timed
calls (the last `reps x mean` ms before the process exits, less their first
10%). **J / call** is the mean power times the mean latency. **Device idle** is
the mean over 30 s with nothing running, after 60 s at rest.

**Power** is the die's `NPU Real-time Power(W)` from `npu-smi info -t common`,
sampled every 0.5 s; it covers the chip only, not the board. The AI-core clock
is `Aicore curFreq(MHZ)`, utilization `Aicore Usage Rate(%)`, both from the
same query.

**Device idle**: 158.7 W (clock parked at 800 MHz, 25 °C).

| Model | mean ms | Power W | p95 W | J / call | Max temp °C | AI-core clock MHz | AI-core util % | Throttle |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| π0.5 | 141.8 | 200.7 | 255.4 | 28.5 | 28 | 1514 | 47 | - |
| SmolVLA | 137.8 | 203.0 | 221.1 | 28.0 | 34 | 1695 | 53 | - |

No throttling was observed; the die stayed at 26-34 °C, far below any limit.
The power round's own process ran slower than the best defaults process (π0.5
141.8 against 135.6 ms), while SmolVLA's ran faster (137.8 against 140.9 ms,
one long run that keeps the die's clock up); the `npu-smi` sampler competes
with the run for the driver's attention. The idle power of a die is high
(158.7 W) because the chip's HBM and interconnect stay up.

## Not run

- **The other archs** (π0, GR00T N1.5/N1.6/N1.7, VLA-JEPA, Evo-1, BitVLA,
  VLA-Adapter, OpenVLA-OFT, Octo-Small, TurboVLA, MolmoAct2, Cosmos3 Policy):
  Not attempted: only the π0.5 and SmolVLA checkpoints were on the machine,
  which has no external network to fetch the others.

## Notes

- `VLA_DEVICE` indexes *dies*, while `npu-smi` addresses *NPUs*. Die 13 of 16
  is NPU 6, chip 1, on this machine.
- Process-to-process variance is large on a freshly idle die: π0.5's three
  defaults processes ran means of 173.7, 135.6 and 144.1 ms, the first process
  on the die the slowest. The protocol's best of three reports the second.
  The die's clock ramps from 800 MHz to 1800 MHz with load, and `min` can sit a
  few percent below `p90` even in the best process.
- The engine keeps GEMM weights in BF16 in HBM by default
  (`--weight-dtype` overrides), so π0.5's `NPU HBM` is 5.05 GiB against
  10.09 GiB of F32 on the CPU-only build. Its fidelity against that build is
  in [backend/cann.md](../backend/cann.md#fidelity).

## Reproducing

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CANN=ON -DVLA_BUILD_TESTS=ON
cmake --build build -j

# one row, for example SmolVLA
VLA_DEVICE=13 ./build/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20
```
