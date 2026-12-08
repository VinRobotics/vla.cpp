# Asynchronous inference

A synchronous robot loop sends an observation, waits for the chunk, executes it, and only
then sends the next observation: the arm pauses for one round trip per chunk. Running
asynchronously means the next prediction is computed while the current chunk is still being
executed. That takes two pieces:

- **Latency hiding**, on the server and the client: `vla-server` keeps receiving while the
  model runs, and the client keeps executing its queue while a request is in flight. Every
  architecture gets this.
- **Smooth chunk boundaries**: the new chunk was predicted from an observation that is
  already a few steps old, so it need not line up with the actions executed meanwhile.
  [Real-Time Chunking](#real-time-chunking) (RTC) makes the model continue the previous
  chunk. The flow-matching architectures support it; see the [support matrix](#support-matrix).

## Running it

An SO-101 arm driven by SmolVLA, with the model on a GPU host and the
[LeRobot fork](https://github.com/khanhnd61-vr/lerobot/tree/vla-simd)'s `lerobot-vla-cpp` on
the machine wired to the arm.

**Server** (GPU host). Nothing async-specific to set: the queue is `--queue latest` by default,
and RTC is decided per request.

```bash
./build/vla-server smolvla-so101.gguf --bind "tcp://*:5555"
# vla-server: bound to tcp://*:5555. ready.
```

**Client** (robot host). Install the fork and define `FOLLOWER_PORT`, `ARM_ID`, `CAMS` and
`ROBOT` as its README's
[wiring section](https://github.com/khanhnd61-vr/lerobot/tree/vla-simd#wiring---paste-once-per-shell)
shows (`pip install -e ".[impact,async,vla-cpp]"`; `--rtc` needs `vla-simd` at or after
[khanhnd61-vr/lerobot#4](https://github.com/khanhnd61-vr/lerobot/pull/4)). Check the server
first without moving the arm; this replays recorded frames and prints the round trip:

```bash
lerobot-vla-cpp --server_address=tcp://gpu-host:5555 --arch=smolvla \
  --replay.repo_id=khanhnd61/so101-multi-task-clean --replay.steps=10
```

Async, without RTC: overlapping actions of the old and new chunk are blended.

```bash
lerobot-vla-cpp --mode=async --server_address=tcp://gpu-host:5555 --arch=smolvla "${ROBOT[@]}" \
  --task="Put the tape into the box" --fps=30 --duration=60 \
  --actions_per_chunk=50 --chunk_size_threshold=0.5 --aggregate_fn_name=weighted_average
```

Async with RTC: the plan still being executed goes with each request, and the new chunk
replaces the old one where they overlap (`--aggregate_fn_name` defaults to `latest_only`).

```bash
lerobot-vla-cpp --mode=async --rtc=true --server_address=tcp://gpu-host:5555 --arch=smolvla "${ROBOT[@]}" \
  --task="Put the tape into the box" --fps=30 --duration=60 \
  --actions_per_chunk=50 --chunk_size_threshold=0.5
```

- **Sizing the queue:** the next observation goes out when `actions_per_chunk ×
  chunk_size_threshold` actions are left (25 here), and they must outlast a round trip: at
  ~107 ms and 30 fps that is 4 steps. A log line `action queue empty` means the threshold is
  too low for the host.
- **What the client logs:** one line per query with the round trip, the steps elapsed during it
  and what the merge dropped, blended and appended. With RTC it ends in `rtc <rows> rows,
  delay <d>`: the plan sent (the 25 queued actions plus the one just executed) and the rows held
  to it, by default one plus the steps the slowest of the last 8 round trips lasted (5 at
  ~107 ms).
- **RTC knobs:** `--rtc_inference_delay` fixes the held rows instead; `--rtc_execution_horizon`,
  `--rtc_max_guidance_weight` and `--rtc_schedule` set the [fields](#real-time-chunking) the
  request carries (LeRobot's defaults otherwise).
- **Other models:** π0 works as shown. π0.5 also needs `--stats_json`, and GR00T
  `--stats_json` and `--embodiment`; see the fork's README.

## The server

`vla-server`'s socket is a ZeroMQ ROUTER, and prediction runs on its own thread. A REQ
client sees what it always did: one request, one reply. A DEALER client can keep several
requests in flight, and the server keeps receiving while the model runs, so a robot's
control loop never has to wait for a prediction to send the next observation. Replies carry
the request's `request_id`, which is how a client matches a chunk to the observation it came
from.

`--queue` says what happens to requests that arrive while a prediction is running:

- `latest` (default): one pending request per client. A newer request from the same client
  replaces the pending one, which is answered at once with `error="superseded"`. The model
  therefore always works on the freshest observation each robot has sent, and several robots
  sharing one server are served in turn.
- `fifo`: every request is served in arrival order, for benchmarks that want throughput
  rather than freshness.

`latency_ms_queue` in the reply is how long the request waited for the predict thread. A
malformed request is rejected on the socket thread, so an error comes back within
milliseconds even mid-prediction. The messages are in `src/serving/vla.proto`.

## Clients

| Client | Async mode | RTC |
|---|---|---|
| [`lerobot-vla-cpp`](https://github.com/khanhnd61-vr/lerobot/tree/vla-simd#through-a-vlacpp-server) (SO-101, LeRobot fork) | `--mode=async` | `--rtc=true` |
| `eval/client/run_ALOHA_client_direct.py` (ALOHA, ROS 2) | `--async-infer` | not yet |
| LIBERO / SimplerEnv runners ([EVAL.md](EVAL.md)), RoboCasa (`eval/sim/robocasa`) | none: the simulator waits for each chunk, so there is no latency to hide | - |

**`lerobot-vla-cpp --mode=async`** runs the round trip on a worker thread behind a
timestep-aligned action queue: the next observation goes out once the queue drains to
`actions_per_chunk × chunk_size_threshold`, and when its chunk lands the steps that elapsed
meanwhile are dropped, overlapping actions are blended with `--aggregate_fn_name`, and the
rest are appended. One request is in flight at a time (REQ socket). With `--rtc=true` each
request also carries the plan still being executed, and `--aggregate_fn_name` defaults to
`latest_only`. The fork's README covers the flags and how to size the queue.

**`run_ALOHA_client_direct.py --async-infer`** fetches chunk N+1 while chunk N executes,
with the observation taken when the fetch is triggered. `--async-trigger-delay-ms` waits that
long into the current chunk before triggering, for a fresher observation; set it to about
execution time minus inference time minus 50 ms.

**Your own client** needs a DEALER socket (or one REQ socket per request in flight), a
`request_id` per request, and a reply handler that drops chunks older than the newest one it
has applied. With `--queue latest`, expect `superseded` replies whenever a client sends
faster than the model predicts.

## Real-Time Chunking

RTC ([Black et al., 2025](https://www.physicalintelligence.company/research/real_time_chunking))
guides each denoising step of the new chunk toward the rows of the previous chunk that the
robot has not executed yet: the first `inference_delay` rows are held to them fully, the pull
fades out over `execution_horizon` rows, and the rest of the chunk is free. vla.cpp computes
it as LeRobot's `RTCProcessor` does, and matches LeRobot to 2.3e-6 on SmolVLA in fp32.

A request carries it in `PredictRequest.rtc`:

| field | meaning |
|---|---|
| `prev_chunk` | the unexecuted rows, `n_prev * action_dim` floats, in the units and the width (`action_dim`) of the previous reply's `action_chunk`; row 0 is the action due next. `n_prev` is at most the chunk size |
| `inference_delay` | rows the robot executes while this request runs; those rows of the new chunk are held to `prev_chunk` |
| `execution_horizon` | rows past which `prev_chunk` has no pull (0 selects 10; clamped to `n_prev`) |
| `max_guidance_weight` | cap on the guidance weight (0 selects 10) |
| `schedule` | how the pull fades between the two: `LINEAR` (default), `EXP`, `ONES`, `ZEROS` |

The defaults are LeRobot's. A request without `prev_chunk` (the first of an episode) is
predicted without guidance.

**Filling it in.** When the request goes out, `prev_chunk` is what is left in the action queue,
row 0 being the next action to execute. `inference_delay` is the number of those rows that will
run before the reply arrives: the round-trip time times the control rate, rounded up. For
example, SmolVLA on a 3060 replies in about 110 ms; at 30 Hz that is 4 rows. A delay that is too
short lets the new chunk jump at the switch-over; one that is too long pins more of it than
needed.

The same guidance is available in-process:

```c
vla_rtc rtc = {0};                       /* zeroed = LeRobot's defaults */
rtc.prev_chunk      = left;              /* [n_left, max_action_dim], units vla_predict returned */
rtc.n_prev          = n_left;
rtc.inference_delay = 4;
vla_predict_rtc(model, &inputs, &rtc, &actions, &n);   /* vla_supports_rtc(model) says if it applies */
```

```python
actions = model.predict(images, tokens, state=state,
                        rtc=vla_cpp.Rtc(left, inference_delay=4))   # model.supports_rtc
```

In C++ it is `vla::Inputs::rtc` (a `vla::RtcParams`); `vla::supports_rtc(model)` tells whether
the architecture takes it.

**Errors.** An architecture without RTC answers a request that carries `prev_chunk` with an
error, as does `n_prev` above the chunk size or a non-finite value. `vla-server` also rejects a
delay or horizon above the chunk size and reads an unknown schedule as `LINEAR`; the C API
returns `VLA_ERR_ARG` for an unknown schedule.

**Cost and determinism.** The guidance is a few elementwise ops per denoising step, inside the
cached graph; on CUDA it adds at most 1.1 ms per call. Once a request has carried
`prev_chunk`, the model keeps the guided graph and feeds it zeros on requests without one, so
the first request of the next episode does not rebuild the graph. That output is bit-identical
to an unguided one on CPU and CUDA. Hexagon (qf32 arithmetic) and OpenVINO (which compiles the
guided graph separately) round it on their own, within 1e-7 and 4e-4 of it on the checkpoints
we tried.

## Support matrix

The server's async mode works with every architecture. RTC needs a denoising loop to guide:

| Architecture | RTC |
|---|---|
| SmolVLA, π0, π0.5, GR00T N1.5 / N1.6 / N1.7, VLA-JEPA, MolmoAct2, Evo-1 | yes |
| Cosmos3 Policy | not yet: its multistep UniPC solver needs its own derivation |
| Octo-Small | not yet: a DDPM head, which needs a different guidance |
| ACT, TurboVLA, BitVLA, OpenVLA-OFT, VLA-Adapter | no: one forward pass predicts the chunk, nothing to guide |

Devices RTC was checked on (2026-12-08): on each, `test_c_api` confirms that the guidance pulls
the held rows onto the previous chunk (3x closer in L1 for Evo-1, 15-100x for the others, at the
default weight), that a request without one gets the unguided chunk (exactly on CPU and CUDA,
see above), and that an oversized previous chunk is rejected.

| Model | x86 CPU | RTX 3060 / 3090 | AGX Orin | Orin Nano | Arc B390 SYCL | OV GPU | OV NPU | Hexagon v75 (VENTUNO Q) |
|---|---|---|---|---|---|---|---|---|
| SmolVLA | Y | Y | Y | Y | Y | Y | Y | Y |
| π0 | Y | Y | Y | Y | Y | Y | Y | - |
| π0.5 | Y | Y | Y | Y | Y | Y | Y | - |
| GR00T N1.5 / N1.6 / N1.7 | Y | Y | Y | Y | Y | Y | Y | - |
| VLA-JEPA | Y | Y | Y | Y | Y | Y | Y | - |
| Evo-1 | Y | Y | Y | Y | Y | Y | Y | Y |
| MolmoAct2 | Y | Y | Y | - | Y | Y | - | - |

`-` means the model does not run on that device: over the Orin Nano's memory, over the VENTUNO
Q's FastRPC mapping limit, or (MolmoAct2 on the NPU) no compile within an hour. Not checked:
Metal, ROCm, OpenVINO CPU, Hexagon on Windows.

## Limitations

- **OpenVINO GPU** keeps the unguided compiled model resident once a model switches to the
  guided graph, and the guided graph then runs slower: π0 441 → 661 ms, MolmoAct2 +32%,
  SmolVLA +8%. A process that only ever runs the guided graph is not slower.
- **GR00T N1.7** has its own RTC in Isaac-GR00T and LeRobot (the overlap is seeded with the old
  actions and the velocity is ramped). vla.cpp uses LeRobot's generic guidance for every GR00T
  version, so N1.7 does not match LeRobot's N1.7 adapter when RTC is on.
- **The ALOHA node does not send RTC yet**; `lerobot-vla-cpp --rtc=true` does. Replaying SO-101
  data at 30 fps against SmolVLA on a 3060, RTC cut the largest joint step at a chunk hand-over
  from 3.8 (blended) or 7.2 (unblended) to 1.7, against 1.4 inside a chunk.
