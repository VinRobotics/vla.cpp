# Copyright 2026 VinRobotics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import json
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zmq
from PIL import Image
from transformers import AutoTokenizer

ARCH_PRESETS = {
    "smolvla": {"image_size": 512, "tokenizer": "HuggingFaceTB/SmolVLM2-500M-Instruct", "max_state_dim": 32},
    "pi0":     {"image_size": 224, "tokenizer": "google/paligemma-3b-pt-224",           "max_state_dim": 32},
    "pi05":    {"image_size": 224, "tokenizer": "google/paligemma-3b-pt-224",           "max_state_dim": 32, "max_length": 200},

    "evo1":    {"image_size": 448, "tokenizer": "OpenGVLab/InternVL3-1B", "max_state_dim": 24,
                "trust_remote_code": True, "use_fast_tokenizer": False},

    "bitvla":  {"image_size": 224, "tokenizer": "hongyuw/ft-bitvla-bitsiglipL-224px-libero_object-bf16", "max_state_dim": 32},
    "vla_adapter": {"image_size": 224,
                    "tokenizer": "VLA-Adapter/LIBERO-Object-Pro",
                    "max_state_dim": 8},
    "openvla_oft": {"image_size": 224,
                    "tokenizer": "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10",
                    "max_state_dim": 8},
    "vla_jepa": {"image_size": 256, "tokenizer": "Qwen/Qwen3-VL-2B-Instruct",
                 "max_state_dim": 8, "use_processor": True},
    "turbovla": {
        "image_size": 256,
        "tokenizer": "bert-base-uncased",
        "max_state_dim": 8,
        "max_length": 21,
    },
    "gr00t_n1_7": {"image_size": 256, "tokenizer": "nvidia/Cosmos-Reason2-2B", "max_state_dim": 132},

    # Cosmos3 Policy (LIBERO): two 256x256 views, no state, a 16x10 rot6d chunk that the client turns into 16 LIBERO
    # commands; run it with --n-action-steps 16 (the policy executes the whole chunk). The tokenizer is the one
    # the policy was trained with (config.json tokenizer_name); a local copy works too (`tokenizer/` of the
    # checkpoint) with --tokenizer.
    "cosmos3_policy": {"image_size": 256, "tokenizer": "nvidia/Cosmos3 Policy", "max_state_dim": 0, "max_length": 192},

    "gr00t_n1_5": {"image_size": 224, "tokenizer": "lerobot/eagle2hg-processor-groot-n1p5",
                   "max_state_dim": 64, "trust_remote_code": True},

    "gr00t_n1_6": {"image_size": 224, "tokenizer": None, "max_state_dim": 128, "trust_remote_code": True},

    # Single-camera LIBERO finetune, image-only observations, so no state.
    "octo": {"image_size": 256, "tokenizer": "t5-base", "max_state_dim": 0, "max_length": 16},

    # MolmoAct2 (allenai/MolmoAct2-LIBERO): the robot state goes into the prompt as discrete tokens, so the
    # client needs the checkpoint's norm_stats.json and config.json (read from the --tokenizer repo or dir,
    # or --stats-json for the stats). Views go up as uint8 at their own size; the server resizes to 378.
    # The tokenizer is a stock Qwen2 one, so no remote code. Its tokenizer_config.json lists
    # extra_special_tokens, which some transformers releases reject; the added tokens are in tokenizer.json.
    "molmoact2": {"image_size": 0, "tokenizer": "allenai/MolmoAct2-LIBERO", "max_state_dim": 8,
                  "max_length": 1024, "tokenizer_kwargs": {"extra_special_tokens": {}}},
}

BITVLA_N_PATCHES_PER_VIEW = 256
BITVLA_N_VIEWS            = 2
BITVLA_IMAGE_PAD_TOKEN    = "<|image_pad|>"
BITVLA_PROPRIO_PAD_TOKEN  = "<proprio_pad>"
BITVLA_USER_PROMPT_TPL    = "What action should the robot take to {instruction}?"
VLA_ADAPTER_N_VIEWS       = 2
VLA_ADAPTER_PROMPT_TPL    = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
    "assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to "
    "{instruction}?<|im_end|>\n<|im_start|>assistant\n"
)
OPENVLA_OFT_N_VIEWS    = 2
OPENVLA_OFT_PROMPT_TPL = "In: What action should the robot take to {instruction}?\nOut:"
OPENVLA_OFT_EMPTY_TOKEN = 29871
VLA_JEPA_REPLACE_PROMPT = "".join("<|action_{}|>".format(i) * 8 for i in range(3))
VLA_JEPA_EMBODIED_PROMPT = "<|embodied_action|>" * 32
VLA_JEPA_PROMPT_TPL = (
    "Your task is {instruction}. Infer the temporal dynamics from frames "
    + VLA_JEPA_REPLACE_PROMPT
    + " and produce the corresponding policy actions "
    + VLA_JEPA_EMBODIED_PROMPT
    + "."
)

# Cosmos3 Policy: the prompt is lerobot's Cosmos3PromptProcessorStep caption in the chat template of
# Cosmos3TokenizerProcessorStep. The caption's settings (view description, fps, chunk, canvas, aspect ratio,
# use_state) are the ones the GGUF was converted with (`cosmos3_policy.caption.*`, what src/models/cosmos3_policy_prompt.cpp
# reads for vla-cli --text), so the client reads them from the GGUF vla-server runs (--gguf). Without one it assumes
# the values of the published LIBERO checkpoint, and says so.
COSMOS3_POLICY_N_VIEWS  = 2
COSMOS3_POLICY_CONCAT_VIEW = "This video contains concatenated views from multiple camera perspectives."
COSMOS3_POLICY_START_OF_GENERATION = "<|vision_start|>"
COSMOS3_POLICY_LIBERO_SETTINGS = {  # lerobot/Cosmos3-Edge-Policy-LIBERO, compiled for a 192x320 canvas
    "view_description": "The left half shows the third-person view; the right half shows the wrist-mounted camera.",
    "aspect_ratio": "16,9", "fps": 20.0, "use_state": False, "chunk_size": 16,
    "canvas_h": 192, "canvas_w": 320, "prompt_len": 192,
}


def _cosmos3_policy_settings(gguf_path: str | Path) -> dict:
    """The caption settings of a Cosmos3 Policy GGUF (written by scripts/convert_cosmos3_policy_to_gguf.py --policy-dir)."""
    try:
        import gguf  # llama.cpp's gguf-py
    except ImportError as e:
        raise ImportError("reading the GGUF needs the gguf package (pip install gguf)") from e
    reader = gguf.GGUFReader(str(gguf_path))

    def field(key: str, cast):
        f = reader.fields.get(key)
        if f is None:
            raise KeyError(f"{gguf_path} has no {key}; convert it with --policy-dir")
        v = f.parts[-1]
        return bytes(v).decode() if cast is str else cast(v[0])

    return {
        "view_description": field("cosmos3_policy.caption.view_description", str),
        "aspect_ratio": field("cosmos3_policy.caption.aspect_ratio", str),
        "fps": field("cosmos3_policy.caption.fps", float),
        "use_state": bool(field("cosmos3_policy.caption.use_state", int)),
        "chunk_size": field("cosmos3_policy.chunk_size", int),
        "canvas_h": field("cosmos3_policy.canvas_h", int),
        "canvas_w": field("cosmos3_policy.canvas_w", int),
        "prompt_len": field("cosmos3_policy.prompt_len", int),
    }


def _cosmos3_policy_caption(task: str, s: dict) -> str:
    """Cosmos3PromptProcessorStep.caption with 0 idle frames for the settings `s`, as the C++ builds it."""
    task = task.strip()
    if not task:
        return ""
    if not task.endswith((".", "!", "?")):
        task = f"{task}."
    duration = (s["chunk_size"] + 1) / s["fps"]
    rounded = round(duration)
    framing = " ".join(t for t in (COSMOS3_POLICY_CONCAT_VIEW, s["view_description"].strip()) if t)
    return json.dumps({
        "cinematography": {"framing": framing},
        "actions": [{"time": f"0:00-{rounded // 60}:{rounded % 60:02d}", "description": task,
                     "idle_frame": f"0 out of {s['chunk_size'] + (1 if s['use_state'] else 0)}."}],
        "duration": f"{int(duration)}s",
        "fps": float(int(s["fps"])),
        "resolution": {"H": s["canvas_h"], "W": s["canvas_w"]},
        "aspect_ratio": s["aspect_ratio"],
    })


def _cosmos3_policy_libero(chunk: np.ndarray) -> np.ndarray:
    """[16, 10] rot6d rows -> [16, 7] LIBERO commands, as lerobot's Cosmos3LiberoActionProcessorStep does:
    the two columns and their cross product make a matrix, projected onto SO(3) by an SVD, then converted to an
    axis-angle vector (all in float64); the gripper goes from 1 open / 0 closed to -1 open / +1 closed."""
    a = np.asarray(chunk, dtype=np.float64)
    first, second = a[:, 3:6], a[:, 6:9]
    m = np.stack([first, second, np.cross(first, second)], axis=-1)  # columns
    u, _, vh = np.linalg.svd(m)
    reflection = np.linalg.det(u @ vh) < 0
    u = np.where(reflection[:, None, None], u * np.array([1.0, 1.0, -1.0]), u)
    r = u @ vh
    skew = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], -1)
    sin_a = np.linalg.norm(skew, axis=-1) / 2
    cos_a = (np.trace(r, axis1=-2, axis2=-1) - 1) / 2
    angle = np.arctan2(sin_a, cos_a)
    scale = np.where(sin_a > 1e-8, angle / np.maximum(sin_a, 1e-8), 1.0)
    axis_angle = skew * scale[:, None] / 2
    gripper = np.clip(1.0 - 2.0 * a[:, 9:], -1.0, 1.0)
    return np.concatenate([a[:, :3], axis_angle, gripper], axis=-1).astype(np.float32)


def _load_pb():

    if "vla_pb2" in sys.modules:
        return sys.modules["vla_pb2"]
    proto_file = Path(os.environ.get(
        "VLA_CPP_PROTO",
        Path(__file__).resolve().parents[2] / "src" / "serving" / "vla.proto",
    ))
    if not proto_file.exists():
        raise FileNotFoundError(
            f"vla.proto not found at {proto_file}. "
            f"Set VLA_CPP_PROTO to override the expected "
            f"<vla.cpp>/src/serving/vla.proto location.")
    tmpdir = Path(tempfile.mkdtemp(prefix="vla-pb-"))
    subprocess.check_call([
        "protoc",
        f"--proto_path={proto_file.parent}",
        f"--python_out={tmpdir}",
        str(proto_file),
    ])
    sys.path.insert(0, str(tmpdir))
    import vla_pb2
    return vla_pb2

def _resize_with_pad(img_chw: np.ndarray, target_h: int, target_w: int,
                     pad_value: float = 0.0) -> np.ndarray:

    t = torch.from_numpy(img_chw).unsqueeze(0)
    cur_h, cur_w = t.shape[2:]
    ratio = max(cur_w / target_w, cur_h / target_h)
    rh = int(cur_h / ratio)
    rw = int(cur_w / ratio)
    t = F.interpolate(t, size=(rh, rw), mode="bilinear", align_corners=False)
    pad_h = max(0, target_h - rh)
    pad_w = max(0, target_w - rw)
    t = F.pad(t, (pad_w, 0, pad_h, 0), value=pad_value)
    return t.squeeze(0).numpy()

def _minmax_norm(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, mask: np.ndarray) -> np.ndarray:

    out = np.zeros_like(x, dtype=np.float32)
    out[..., mask] = 2.0 * (x[..., mask] - lo[mask]) / (hi[mask] - lo[mask]) - 1.0
    return out

try:  # imported as client.vla_cpp_client (eval/ on sys.path) or as a top-level module
    from .molmoact2_prompt import Molmoact2Prompt
except ImportError:
    from molmoact2_prompt import Molmoact2Prompt


class VlaCppClient:

    DEFAULT_RECV_TIMEOUT_MS = 30_000

    def __init__(
        self,
        vla_addr: str = "tcp://localhost:5555",
        *,
        arch: str = "smolvla",
        tokenizer_name: str | None = None,
        image_size: int | None = None,
        max_state_dim: int | None = None,
        real_action_dim: int = 7,
        image_keys: Sequence[str] = (
            "observation.images.image",
            "observation.images.image2",
        ),
        max_length: int | None = None,
        recv_timeout_ms: int = DEFAULT_RECV_TIMEOUT_MS,
        n_action_steps: int = 1,

        stats_json: str | Path | None = None,
        bitvla_unnorm_key: str | None = None,
        rel_stats_json: str | Path | None = None,
        cosmos3_gguf: str | Path | None = None,
    ):
        if arch not in ARCH_PRESETS:
            raise ValueError(f"unknown arch {arch!r}; expected one of {sorted(ARCH_PRESETS)}")
        preset = ARCH_PRESETS[arch]
        tokenizer_name = tokenizer_name if tokenizer_name is not None else preset["tokenizer"]
        image_size     = image_size     if image_size     is not None else preset["image_size"]
        max_state_dim  = max_state_dim  if max_state_dim  is not None else preset.get("max_state_dim", 32)
        # cosmos3_policy: the caption settings and the prompt length come from the GGUF the server runs.
        self._cosmos3 = None
        if arch == "cosmos3_policy":
            if cosmos3_gguf:
                self._cosmos3 = _cosmos3_policy_settings(cosmos3_gguf)
                if max_length is None:
                    max_length = self._cosmos3["prompt_len"]
            else:
                self._cosmos3 = dict(COSMOS3_POLICY_LIBERO_SETTINGS)
                print("vla-cpp-direct: no --gguf given; the caption is built with the settings of "
                      "lerobot/Cosmos3-Edge-Policy-LIBERO (pass the server's GGUF to read them from it)", flush=True)
        max_length     = max_length     if max_length     is not None else preset.get("max_length", 48)
        if tokenizer_name is None:
            raise ValueError(
                f"arch={arch} has no default tokenizer; pass --tokenizer "
                f"(an HF id or a local ckpt dir).")
        self.arch = arch

        self.pb = _load_pb()
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
        self.sock.setsockopt(zmq.REQ_RELAXED, 1)
        self.sock.setsockopt(zmq.REQ_CORRELATE, 1)
        self.sock.connect(vla_addr)
        print(f"vla-cpp-direct[arch={arch}]: connected to {vla_addr}", flush=True)

        trust_remote = bool(preset.get("trust_remote_code", False))
        use_fast    = bool(preset.get("use_fast_tokenizer", True))
        print(f"vla-cpp-direct: loading tokenizer {tokenizer_name}"
              f"{' (trust_remote_code=True)' if trust_remote else ''}"
              f"{' (use_fast=False)' if not use_fast else ''}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(
            tokenizer_name, trust_remote_code=trust_remote, use_fast=use_fast,
            **preset.get("tokenizer_kwargs", {}))

        if arch == "gr00t_n1_6":
            ct_path = Path(tokenizer_name) / "chat_template.json"
            if ct_path.exists():
                self.tok.chat_template = json.loads(ct_path.read_text())["chat_template"]
        self.image_size = image_size
        self.max_state_dim = max_state_dim
        self.real_action_dim = real_action_dim
        self.image_keys = list(image_keys)
        self.max_length = max_length
        self._step = 0
        self._episode = 0
        self._last_response = None
        self._noise_len = None

        if n_action_steps < 1:
            raise ValueError(f"n_action_steps must be >= 1, got {n_action_steps}")
        self.n_action_steps = n_action_steps
        self._action_queue: deque = deque(maxlen=n_action_steps)

        self._bitvla_proprio_norm = None
        self._bitvla_unnorm_key   = None
        if arch in ("bitvla", "vla_adapter"):
            if stats_json:
                stats_path = Path(stats_json)
            elif (Path(tokenizer_name) / "dataset_statistics.json").exists():

                stats_path = Path(tokenizer_name) / "dataset_statistics.json"
            else:

                from huggingface_hub import hf_hub_download
                stats_path = Path(hf_hub_download(tokenizer_name, "dataset_statistics.json"))
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"{arch} dataset_statistics.json not found at {stats_path}. "
                    f"Pass --stats-json or point --tokenizer at a ckpt dir that has it.")
            blob = json.loads(stats_path.read_text())
            key = bitvla_unnorm_key
            if key is None and arch == "vla_adapter":
                key = os.environ.get("VLA_ADAPTER_UNNORM_KEY")
            if key is None:
                if len(blob) != 1:
                    raise ValueError(
                        f"{stats_path} has multiple keys {list(blob)}; pass "
                        f"--bitvla-unnorm-key explicitly.")
                key = next(iter(blob.keys()))
            self._bitvla_unnorm_key = key
            p = blob[key]["proprio"]
            q01 = np.asarray(p["q01"], dtype=np.float32)
            q99 = np.asarray(p["q99"], dtype=np.float32)
            mask = (np.ones_like(q01, dtype=bool)
                    if p.get("mask", None) is None
                    else np.asarray(p["mask"], dtype=bool))
            def _norm(x: np.ndarray, q01=q01, q99=q99, mask=mask) -> np.ndarray:
                y = x.astype(np.float32)
                out = np.where(mask, 2.0 * (y - q01) / (q99 - q01 + 1e-8) - 1.0, y)
                return np.clip(out, -1.0, 1.0).astype(np.float32)
            self._bitvla_proprio_norm = _norm
            print(f"vla-cpp-direct[arch={arch}]: proprio normalizer "
                  f"BOUNDS_Q99 via {stats_path}::{key}.proprio", flush=True)

        self._oft_proprio_norm = None
        if arch == "openvla_oft":
            if stats_json:
                stats_path = Path(stats_json)
            else:
                stats_path = Path(tokenizer_name) / "dataset_statistics.json"
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"OpenVLA-OFT dataset_statistics.json not found at {stats_path}. "
                    f"Pass --stats-json or point --tokenizer at the ckpt dir.")
            blob = json.loads(stats_path.read_text())
            key = os.environ.get("VLA_OPENVLA_OFT_UNNORM_KEY", "libero_object_no_noops")
            if key not in blob:
                raise ValueError(f"{stats_path} has no suite {key!r}; available {list(blob)}")
            p = blob[key]["proprio"]
            q01 = np.asarray(p["q01"], dtype=np.float32)
            q99 = np.asarray(p["q99"], dtype=np.float32)
            mask = (np.ones_like(q01, dtype=bool)
                    if p.get("mask", None) is None else np.asarray(p["mask"], dtype=bool))
            def _oft_norm(x, q01=q01, q99=q99, mask=mask):
                y = x.astype(np.float32)
                out = np.where(mask, 2.0 * (y - q01) / (q99 - q01 + 1e-8) - 1.0, y)
                return np.clip(out, -1.0, 1.0).astype(np.float32)
            self._oft_proprio_norm = _oft_norm
            print(f"vla-cpp-direct[arch=openvla_oft]: proprio BOUNDS_Q99 via "
                  f"{stats_path}::{key}.proprio", flush=True)

        self._pi05_state_q01 = None
        self._pi05_state_q99 = None
        if arch == "pi05":
            if stats_json:
                stats_path = Path(stats_json)
            else:
                from huggingface_hub import hf_hub_download
                stats_path = Path(hf_hub_download(
                    repo_id="lerobot/libero", filename="meta/stats.json",
                    repo_type="dataset"))
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"π0.5 state stats not found at {stats_path}. Pass --stats-json "
                    f"<LIBERO meta/stats.json>.")
            blob = json.loads(stats_path.read_text())
            st = blob["observation.state"]
            if "q01" not in st or "q99" not in st:
                raise ValueError(
                    f"{stats_path}::observation.state lacks q01/q99 (π0.5 uses QUANTILES). "
                    f"Use a meta/stats.json with quantile stats.")
            self._pi05_state_q01 = np.asarray(st["q01"], dtype=np.float32).reshape(-1)
            self._pi05_state_q99 = np.asarray(st["q99"], dtype=np.float32).reshape(-1)
            print(f"vla-cpp-direct[arch=pi05]: state QUANTILES via "
                  f"{stats_path}::observation.state ({self._pi05_state_q01.shape[0]}-D)",
                  flush=True)

        self._turbovla_state_norm = None
        self._turbovla_action_unnorm = None
        if arch == "turbovla":
            if stats_json:
                stats_path = Path(stats_json)
            else:
                from huggingface_hub import hf_hub_download
                stats_path = Path(hf_hub_download(
                    repo_id="H-EmbodVis/TurboVLA", filename="libero_all4_stats.json"))
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"TurboVLA stats not found at {stats_path}. Pass --stats-json "
                    "<LIBERO meta/stats.json>.")
            blob = json.loads(stats_path.read_text())
            try:
                if "libero_all4_no_noops" in blob:
                    blob = blob["libero_all4_no_noops"]
                state = blob["proprio"] if "proprio" in blob else blob["observation.state"]
                action = blob["action"]
                state_mean = np.asarray(state["mean"], dtype=np.float32)
                state_std = np.asarray(state["std"], dtype=np.float32)
                action_min = np.asarray(action["min"], dtype=np.float32)
                action_max = np.asarray(action["max"], dtype=np.float32)
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"{stats_path} must contain observation.state mean/std and action min/max") from exc
            if (
                state_mean.shape != (8,)
                or state_std.shape != (8,)
                or action_min.shape != (7,)
                or action_max.shape != (7,)
            ):
                raise ValueError(
                    f"{stats_path} does not contain TurboVLA's 8-D state and 7-D action stats"
                )
            if np.any(state_std <= 0) or np.any(action_max <= action_min):
                raise ValueError(f"{stats_path} contains invalid TurboVLA normalization ranges")

            def _state_norm(state_8d, mean=state_mean, std=state_std):
                return ((state_8d - mean) / (std + 1e-6)).astype(np.float32)

            def _action_unnorm(chunk, mn=action_min, mx=action_max):
                normalized = np.clip(chunk.astype(np.float32), -1.0, 1.0)
                action = normalized.copy()
                action[..., :6] = ((normalized[..., :6] + 1.0) * 0.5
                                   * (mx[:6] - mn[:6]) + mn[:6])
                # TurboVLA thresholds the normalized gripper instead of applying
                # continuous min/max denormalization; exactly 0 maps to +1. See
                # H-EmbodVis/TurboVLA@b29ab142, turbovla/evaluation/policy.py:205-221.
                action[..., 6] = np.where(normalized[..., 6] < 0.0, -1.0, 1.0)
                return action.astype(np.float32)

            self._turbovla_state_norm = _state_norm
            self._turbovla_action_unnorm = _action_unnorm
            print(
                "vla-cpp-direct[arch=turbovla]: release MEAN_STD state / MIN_MAX "
                f"arm stats via {stats_path}",
                flush=True,
            )

        self._gr00t_action_unnorm = None
        self._gr00t_state_norm = None
        self._gr00t_state_keys = None
        self._gr00t_state_dims = None
        self._gr00t_last_state_raw = None
        if arch == "gr00t_n1_7" and stats_json is not None:
            stats_path = Path(stats_json)
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"--gr00t stats JSON not found at {stats_path}")
            blob = json.loads(stats_path.read_text())
            key = bitvla_unnorm_key
            if key is None:

                if "libero_sim" in blob:
                    key = "libero_sim"
                elif len(blob) == 1:
                    key = next(iter(blob.keys()))
                else:
                    raise ValueError(
                        f"{stats_path} has top-level keys {list(blob)}; pass "
                        f"--bitvla-unnorm-key explicitly for arch=gr00t_n1_7.")
            if key not in blob:
                raise KeyError(f"embodiment {key!r} not in {stats_path}; have {list(blob)}")
            action_stats = blob[key]["action"]
            modalities, mod_dims = self._gr00t_modality_layout(action_stats)
            q01 = self._gr00t_quantile(action_stats, modalities, "q01")
            q99 = self._gr00t_quantile(action_stats, modalities, "q99")
            act_dim = int(q01.size)
            state_stats = blob[key]["state"]
            state_keys, state_dims = self._gr00t_modality_layout(state_stats)
            state_cols = {}
            s_off = 0
            for m, dim in zip(state_keys, state_dims):
                state_cols[m] = slice(s_off, s_off + dim)
                s_off += dim

            # Checkpoints trained with use_relative_action predict, for the
            # modalities listed in meta/relative_stats.json, the offset from the
            # observed state rather than an absolute target - and those offsets
            # carry their own per-chunk-step statistics. GR00T builds them in
            # data/stats.py::load_relative_actions and undoes them with
            # JointActionChunk.to_absolute_chunking, i.e. reference + offset,
            # every step of the chunk sharing the one reference state.
            rel_stats = {}
            if rel_stats_json is not None:
                rel_path = Path(rel_stats_json)
                if not rel_path.exists():
                    raise FileNotFoundError(f"relative stats JSON not found at {rel_path}")
                rel_stats = json.loads(rel_path.read_text())
            rel_names = [m for m in modalities if m in rel_stats]

            if rel_names:
                horizon = min(len(rel_stats[m]["min"]) for m in rel_names)
                q01_t = np.tile(q01, (horizon, 1)).astype(np.float32)
                q99_t = np.tile(q99, (horizon, 1)).astype(np.float32)
                rel_cols = []
                off = 0
                for m, dim in zip(modalities, mod_dims):
                    if m in rel_stats:
                        r = rel_stats[m]
                        # min/max, never q01/q99, even when the checkpoint sets
                        # use_percentiles. GR00T swaps the whole norm_params entry
                        # for a relative key with the raw relative_stats dict
                        # (state_action_processor.py), which bypasses the branch
                        # that would otherwise substitute the percentiles. Using
                        # q01/q99 here scales every offset down by ~2x and the arm
                        # never reaches the pose the policy is steering to.
                        a = np.asarray(r["min"], dtype=np.float32)[:horizon]
                        b = np.asarray(r["max"], dtype=np.float32)[:horizon]
                        if a.shape[1] != dim:
                            raise ValueError(
                                f"relative stats for {m!r} are {a.shape[1]}-wide, "
                                f"statistics say {dim}")
                        sc = state_cols.get(m)
                        if sc is None or sc.stop - sc.start != dim:
                            raise ValueError(
                                f"relative modality {m!r} needs a {dim}-wide state.{m}, "
                                f"state statistics have {list(zip(state_keys, state_dims))}")
                        q01_t[:, off:off + dim] = a
                        q99_t[:, off:off + dim] = b
                        rel_cols.append((slice(off, off + dim), sc))
                    off += dim
                rng_t = (q99_t - q01_t).astype(np.float32)

                def _unnorm(chunk_132, q01_t=q01_t, rng_t=rng_t, rel_cols=tuple(rel_cols),
                            act_dim=act_dim, horizon=horizon):
                    n = min(len(chunk_132), horizon)
                    norm = np.clip(chunk_132[:n, :act_dim].astype(np.float32), -1.0, 1.0)
                    raw = (norm + 1.0) * 0.5 * rng_t[:n] + q01_t[:n]
                    ref = self._gr00t_last_state_raw
                    if ref is None:
                        raise RuntimeError("relative actions need the observation state; "
                                           "none was recorded for this request")
                    ref = np.asarray(ref, dtype=np.float32)
                    for a_cols, s_cols in rel_cols:
                        raw[:, a_cols] += ref[s_cols]
                    return raw.astype(np.float32)
            else:
                rng = (q99 - q01).astype(np.float32)

                def _unnorm(chunk_132: np.ndarray, q01=q01, q99=q99, rng=rng,
                            act_dim=act_dim) -> np.ndarray:

                    norm = chunk_132[..., :act_dim].astype(np.float32)

                    norm = np.clip(norm, -1.0, 1.0)

                    raw = (norm + 1.0) * 0.5 * rng[None, :] + q01[None, :]

                    return raw.astype(np.float32)
            self._gr00t_action_unnorm = _unnorm
            print(f"vla-cpp-direct[arch=gr00t_n1_7]: action unnormalizer "
                  f"(q01/q99 + clip) via {stats_path}::{key}.action "
                  f"[modalities={list(zip(modalities, mod_dims))} -> {act_dim}-D, "
                  f"relative={rel_names or 'none'}]",
                  flush=True)

            self._gr00t_state_keys = tuple(state_keys)
            self._gr00t_state_dims = tuple(state_dims)
            s_q01 = self._gr00t_quantile(state_stats, state_keys, "q01")
            s_q99 = self._gr00t_quantile(state_stats, state_keys, "q99")
            def _state_norm(state_8d: np.ndarray, q01=s_q01, q99=s_q99,
                            mask=~np.isclose(s_q99, s_q01)) -> np.ndarray:
                return np.clip(_minmax_norm(state_8d, q01, q99, mask), -1.0, 1.0)
            self._gr00t_state_norm = _state_norm
            print(f"vla-cpp-direct[arch=gr00t_n1_7]: state normalizer "
                  f"(q01/q99 + clip) via {stats_path}::{key}.state "
                  f"[modalities={list(zip(state_keys, state_dims))} -> {s_q01.size}-D, "
                  f"q01={s_q01.tolist()}, q99={s_q99.tolist()}]", flush=True)

        if arch == "gr00t_n1_6" and stats_json is not None:
            stats_path = Path(stats_json)
            if not stats_path.exists():
                raise FileNotFoundError(f"--gr00t stats JSON not found at {stats_path}")
            blob = json.loads(stats_path.read_text())
            key = bitvla_unnorm_key
            if key is None:
                for cand in ("libero_panda", "libero_sim"):
                    if cand in blob: key = cand; break
                if key is None and len(blob) == 1:
                    key = next(iter(blob.keys()))
                if key is None:
                    raise ValueError(
                        f"{stats_path} has top-level keys {list(blob)}; pass "
                        f"--bitvla-unnorm-key explicitly for arch=gr00t_n1_6.")
            if key not in blob:
                raise KeyError(f"embodiment {key!r} not in {stats_path}; have {list(blob)}")

            modalities = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
            action_stats = blob[key]["action"]
            a_min = np.array([action_stats[m]["min"][0] for m in modalities], dtype=np.float32)
            a_max = np.array([action_stats[m]["max"][0] for m in modalities], dtype=np.float32)
            a_rng = (a_max - a_min).astype(np.float32)
            def _unnorm_n16(chunk_full: np.ndarray, mn=a_min, mx=a_max, rng=a_rng) -> np.ndarray:

                norm = chunk_full[..., :7].astype(np.float32)

                norm = np.clip(norm, -1.0, 1.0)
                raw = (norm + 1.0) * 0.5 * rng[None, :] + mn[None, :]

                return raw[:16].astype(np.float32)
            self._gr00t_action_unnorm = _unnorm_n16
            print(f"vla-cpp-direct[arch=gr00t_n1_6]: action unnormalizer "
                  f"(min/max + clip) via {stats_path}::{key}.action "
                  f"[modalities={modalities}, min={a_min.tolist()}, max={a_max.tolist()}]",
                  flush=True)

            state_stats = blob[key]["state"]
            s_min_parts, s_max_parts = [], []
            for m, dim in zip(self._GR00T_STATE_KEYS, self._GR00T_STATE_DIMS):
                if m not in state_stats:
                    raise KeyError(f"state modality {m!r} not in {stats_path}::{key}.state")
                mn = np.asarray(state_stats[m]["min"], dtype=np.float32)
                mx = np.asarray(state_stats[m]["max"], dtype=np.float32)
                if mn.size != dim or mx.size != dim:
                    raise ValueError(f"state.{m}: stats dim {mn.size}/{mx.size} != expected {dim}")
                s_min_parts.append(mn); s_max_parts.append(mx)
            s_min = np.concatenate(s_min_parts)
            s_max = np.concatenate(s_max_parts)
            def _state_norm_n16(state_8d: np.ndarray, mn=s_min, mx=s_max,
                                mask=~np.isclose(s_max, s_min)) -> np.ndarray:
                return np.clip(_minmax_norm(state_8d, mn, mx, mask), -1.0, 1.0)
            self._gr00t_state_norm = _state_norm_n16
            print(f"vla-cpp-direct[arch=gr00t_n1_6]: state normalizer "
                  f"(min/max + clip) via {stats_path}::{key}.state "
                  f"[min={s_min.tolist()}, max={s_max.tolist()}]", flush=True)

        if arch == "gr00t_n1_5" and stats_json is not None:
            stats_path = Path(stats_json)
            if not stats_path.exists():
                raise FileNotFoundError(f"--gr00t stats JSON not found at {stats_path}")
            blob = json.loads(stats_path.read_text())
            key = bitvla_unnorm_key
            if key is None:
                for cand in ("new_embodiment", "libero_sim", "libero_panda"):
                    if cand in blob:
                        key = cand
                        break
                if key is None and len(blob) == 1:
                    key = next(iter(blob.keys()))
                if key is None:
                    raise ValueError(
                        f"{stats_path} has top-level keys {list(blob)}; pass "
                        f"--bitvla-unnorm-key explicitly for arch=gr00t_n1_5.")
            if key not in blob:
                raise KeyError(f"embodiment {key!r} not in {stats_path}; have {list(blob)}")
            a_min = np.asarray(blob[key]["action"]["min"], dtype=np.float32)
            a_max = np.asarray(blob[key]["action"]["max"], dtype=np.float32)
            a_rng = (a_max - a_min).astype(np.float32)
            def _unnorm_n15(chunk_full, mn=a_min, mx=a_max, rng=a_rng):

                norm = chunk_full[..., : mn.size].astype(np.float32)
                raw = (norm + 1.0) * 0.5 * rng[None, :] + mn[None, :]
                return raw[:16].astype(np.float32)
            self._gr00t_action_unnorm = _unnorm_n15
            print(f"vla-cpp-direct[arch=gr00t_n1_5]: action unnormalizer "
                  f"(flat min/max, no clip/flip) via {stats_path}::{key}.action "
                  f"[min={a_min.tolist()}, max={a_max.tolist()}]", flush=True)
            s_min = np.asarray(blob[key]["state"]["min"], dtype=np.float32)
            s_max = np.asarray(blob[key]["state"]["max"], dtype=np.float32)
            def _state_norm_n15(state_vec, mn=s_min, mx=s_max, mask=s_min != s_max):
                return _minmax_norm(state_vec, mn, mx, mask)
            self._gr00t_state_norm = _state_norm_n15
            print(f"vla-cpp-direct[arch=gr00t_n1_5]: state normalizer "
                  f"(flat min/max, no clip) via {stats_path}::{key}.state "
                  f"[min={s_min.tolist()}, max={s_max.tolist()}]", flush=True)

        self._vlajepa_proc = None
        self._vlajepa_state_norm = None
        self._vlajepa_action_unnorm = None
        if arch == "vla_jepa":
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(tokenizer_name, trust_remote_code=trust_remote)
            proc.tokenizer.padding_side = "left"
            # expand_tokenizer: chunk_size*4 = 28 action tokens + 1 embodied token (special).
            proc.tokenizer.add_tokens([f"<|action_{i}|>" for i in range(28)], special_tokens=True)
            proc.tokenizer.add_tokens(["<|embodied_action|>"], special_tokens=True)
            self._vlajepa_proc = proc
            # stats: prefer --stats-json = ckpt dir (has policy_{pre,post}processor safetensors).
            from safetensors.numpy import load_file as _sf_load
            sdir = Path(stats_json) if stats_json else Path(tokenizer_name)
            pre = sdir / "policy_preprocessor_step_3_normalizer_processor.safetensors"
            post = sdir / "policy_postprocessor_step_2_unnormalizer_processor.safetensors"
            if not pre.exists() or not post.exists():
                raise FileNotFoundError(
                    f"vla_jepa needs the policy_{{pre,post}}processor safetensors; pass --stats-json "
                    f"<ckpt dir>. Looked in {sdir}")
            pst, post_st = _sf_load(str(pre)), _sf_load(str(post))
            s_mean = pst["observation.state.mean"].astype(np.float32)
            s_std = pst["observation.state.std"].astype(np.float32)
            a_min = post_st["action.min"].astype(np.float32)
            a_max = post_st["action.max"].astype(np.float32)
            a_rng = np.where((a_max - a_min) == 0, 1e-8, a_max - a_min).astype(np.float32)

            def _state_norm(state_8d, mean=s_mean, std=s_std):   # MEAN_STD, eps=1e-8
                return ((state_8d - mean) / (std + 1e-8)).astype(np.float32)

            def _action_unnorm(chunk, mn=a_min, rng=a_rng):
                # postproc order: clip[-1,1] -> pre_snap_gripper(dim6 >=0.5->1 else 0)
                # -> MIN_MAX unnormalize -> binarize_gripper(dim6 >0.5->-1 else 1).
                a = np.clip(chunk.astype(np.float32), -1.0, 1.0)
                gd = 6
                if a.shape[-1] > gd:
                    a[..., gd] = (a[..., gd] >= 0.5).astype(np.float32)
                a = (a + 1.0) * 0.5 * rng[None, :] + mn[None, :]
                if a.shape[-1] > gd:
                    a[..., gd] = 1.0 - 2.0 * (a[..., gd] > 0.5).astype(np.float32)
                return a.astype(np.float32)

            self._vlajepa_state_norm = _state_norm
            self._vlajepa_action_unnorm = _action_unnorm
            print(f"vla-cpp-direct[arch=vla_jepa]: Qwen3-VL processor + MEAN_STD state / "
                  f"MIN_MAX action stats via {sdir}", flush=True)

        self._molmoact2 = None
        if arch == "molmoact2":
            tag = os.environ.get("VLA_MOLMOACT2_NORM_TAG", "libero")
            self._molmoact2 = Molmoact2Prompt.load(tokenizer_name, stats_json, tag)
            print(f"vla-cpp-direct[arch=molmoact2]: norm tag {tag} ({self._molmoact2.mode}), "
                  f"{self._molmoact2.state_dim}-D state as {self._molmoact2.n_bins} bins", flush=True)

    def ping(self) -> bool:

        return True

    def reset(self) -> None:

        self._action_queue.clear()
        self._episode += 1
        self._step = 0

    def get_action(self, observations: dict[str, Any]) -> np.ndarray:

        if not self._action_queue:
            if self.arch == "bitvla":
                chunk = self._predict_chunk_bitvla(observations)
            elif self.arch == "vla_adapter":
                chunk = self._predict_chunk_vla_adapter(observations)
            elif self.arch == "openvla_oft":
                chunk = self._predict_chunk_openvla_oft(observations)
            elif self.arch == "octo":
                chunk = self._predict_chunk_octo(observations)
            else:
                chunk = self._predict_chunk(observations)
            for row in chunk[: self.n_action_steps, : self.real_action_dim]:
                self._action_queue.append(np.ascontiguousarray(row, dtype=np.float32))
        return self._action_queue.popleft()

    def _predict_chunk(self, observations: dict[str, Any]) -> np.ndarray:

        if self.arch == "turbovla":
            return self._predict_chunk_turbovla(observations)
        if self.arch == "cosmos3_policy":
            return self._predict_chunk_cosmos3_policy(observations)
        if self.arch == "evo1":
            return self._predict_chunk_evo1(observations)
        if self.arch == "gr00t_n1_7":
            return self._predict_chunk_gr00t_n1_7(observations)
        if self.arch == "gr00t_n1_5":
            return self._predict_chunk_gr00t_n1_5(observations)
        if self.arch == "gr00t_n1_6" and "observation.state" not in observations:
            return self._predict_chunk_gr00t_n1_6(observations)
        if self.arch == "pi05":
            return self._predict_chunk_pi05(observations)
        if self.arch == "vla_jepa":
            return self._predict_chunk_vla_jepa(observations)
        if self.arch == "molmoact2":
            return self._predict_chunk_molmoact2(observations)

        images_f32: list[np.ndarray] = []
        for key in self.image_keys:
            if key not in observations:
                raise KeyError(
                    f"image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.float32)
            if img.ndim != 3 or img.shape[0] != 3:
                raise ValueError(
                    f"{key}: expected CHW float32 [3, H, W], got {img.shape}")
            img = _resize_with_pad(img, self.image_size, self.image_size, pad_value=0.0)
            img_hwc = np.transpose(img, (1, 2, 0))
            images_f32.append(np.ascontiguousarray(img_hwc, dtype=np.float32))

        s = observations["observation.state"]
        if isinstance(s, torch.Tensor):
            s = s.numpy()
        s = np.asarray(s, dtype=np.float32).reshape(-1)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[:s.shape[0]] = s

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        if self.arch == "gr00t_n1_6":
            # Parsers provide CHW images, normalized state and formatted task
            # text through the common observation schema. Keep the legacy
            # video/state modality path above for existing callers.
            tokens_per_view = (self.image_size // 28) ** 2
            image_blocks = "".join(
                f"<image {i + 1}><img>" + "<IMG_CONTEXT>" * tokens_per_view + "</img>"
                for i in range(len(images_f32))
            )
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": task + image_blocks}],
                tokenize=False, add_generation_prompt=False,
            )
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            if ids.count(self._GR00T_N16_IMG_PAD_ID) != len(images_f32) * tokens_per_view:
                raise ValueError("Tokenizer <IMG_CONTEXT> slots do not match the camera images")
            lang = np.asarray(ids, dtype=np.int32)
        else:
            if not task.endswith("\n"):
                task = task + "\n"
            toks = self.tok(task, padding=False, truncation=True,
                            max_length=self.max_length, return_tensors="np")
            lang = toks["input_ids"][0].astype(np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_f32:
            ip = req.images.add()
            ip.encoding = self.pb.Image.F32_RGB_01
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(lang.tolist())
        req.state.extend(state_padded.tolist())

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")

        self._last_response = resp

        return (np.array(resp.action_chunk, dtype=np.float32)
                  .reshape(resp.chunk_size, resp.action_dim))

    def _predict_chunk_turbovla(self, observations: dict[str, Any]) -> np.ndarray:
        if self._turbovla_state_norm is None or self._turbovla_action_unnorm is None:
            raise RuntimeError("TurboVLA statistics were not initialized")
        images_f32: list[np.ndarray] = []
        for key in self.image_keys:
            if key not in observations:
                raise KeyError(
                    f"TurboVLA image key {key!r} missing; got {list(observations)}"
                )
            image = observations[key]
            if isinstance(image, torch.Tensor):
                image = image.numpy()
            image = np.asarray(image, dtype=np.float32)
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError(f"{key}: expected CHW float32 [3,H,W], got {image.shape}")
            image = _resize_with_pad(image, self.image_size, self.image_size)
            images_f32.append(
                np.ascontiguousarray(np.transpose(image, (1, 2, 0)), dtype=np.float32)
            )

        state = observations["observation.state"]
        if isinstance(state, torch.Tensor):
            state = state.numpy()
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if state.shape != (8,):
            raise ValueError(f"TurboVLA requires an 8-D state, got {state.shape}")

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        if not isinstance(task, str) or not task.strip():
            raise ValueError("TurboVLA requires a non-empty task instruction")
        lang = self.tok(
            task,
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )["input_ids"][0].astype(np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for image in images_f32:
            proto_image = req.images.add()
            proto_image.encoding = self.pb.Image.F32_RGB_01
            proto_image.height, proto_image.width = image.shape[:2]
            proto_image.data = image.tobytes()
        req.lang_tokens.extend(lang.tolist())
        req.state.extend(self._turbovla_state_norm(state).tolist())

        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = np.array(resp.action_chunk, dtype=np.float32).reshape(
            resp.chunk_size, resp.action_dim
        )
        return self._turbovla_action_unnorm(chunk)

    def _cosmos3_policy_prompt_ids(self, task: str) -> list[int]:
        """Token ids of the prompt of `task`, as Cosmos3TokenizerProcessorStep.encode builds them: one user turn
        in the chat template, the end-of-turn token and <|vision_start|>, no special tokens added."""
        messages = [{"role": "user", "content": [{"type": "text", "text": _cosmos3_policy_caption(task, self._cosmos3)}]}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text += self.tok.eos_token + COSMOS3_POLICY_START_OF_GENERATION
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _predict_chunk_cosmos3_policy(self, observations: dict[str, Any]) -> np.ndarray:
        """Two views, the instruction as tokens, no state; the server returns a [16, 10] rot6d chunk in dataset
        units (the engine de-normalizes), decoded here to [16, 7] LIBERO commands."""
        if len(self.image_keys) != COSMOS3_POLICY_N_VIEWS:
            raise ValueError(f"Cosmos3 Policy takes {COSMOS3_POLICY_N_VIEWS} views [third person, wrist], "
                             f"got image keys {self.image_keys}")
        images_f32: list[np.ndarray] = []
        for key in self.image_keys:
            if key not in observations:
                raise KeyError(f"Cosmos3 Policy image key {key!r} missing; got {list(observations)}")
            image = observations[key]
            if isinstance(image, torch.Tensor):
                image = image.numpy()
            image = np.asarray(image, dtype=np.float32)
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError(f"{key}: expected CHW float32 [3,H,W] in [0,1], got {image.shape}")
            images_f32.append(np.ascontiguousarray(np.transpose(image, (1, 2, 0)), dtype=np.float32))

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Cosmos3 Policy requires a non-empty task instruction")
        lang = self._cosmos3_policy_prompt_ids(task)
        if len(lang) > self.max_length:
            raise ValueError(f"the prompt is {len(lang)} tokens; the model was compiled for {self.max_length}")

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for image in images_f32:
            proto_image = req.images.add()
            proto_image.encoding = self.pb.Image.F32_RGB_01
            proto_image.height, proto_image.width = image.shape[:2]
            proto_image.data = image.tobytes()
        req.lang_tokens.extend(lang)
        # no state, and no noise: the server samples it

        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = np.array(resp.action_chunk, dtype=np.float32).reshape(resp.chunk_size, resp.action_dim)
        if chunk.shape != (self._cosmos3["chunk_size"], 10):
            raise RuntimeError(f"expected a {self._cosmos3['chunk_size']}x10 chunk from the Cosmos3 Policy server, got {chunk.shape}")
        return _cosmos3_policy_libero(chunk)

    _VJ_PS, _VJ_TPS, _VJ_MERGE, _VJ_SIDE = 16, 2, 2, 256

    @classmethod
    def _vj_merge_block_coords(cls):
        ps, mg = cls._VJ_PS, cls._VJ_MERGE
        grid = cls._VJ_SIDE // ps   # 16
        n = grid * grid
        rows = np.empty(n, np.int64); cols = np.empty(n, np.int64)
        for s in range(n):
            t = s; wj = t % mg; t //= mg; wi = t % mg; t //= mg
            bc = t % (grid // mg); t //= (grid // mg); br = t
            rows[s] = br * mg + wi; cols[s] = bc * mg + wj
        return rows, cols

    @classmethod
    def _vj_unpatchify(cls, pv: np.ndarray) -> np.ndarray:
        ps, tps, side = cls._VJ_PS, cls._VJ_TPS, cls._VJ_SIDE
        rows, cols = cls._vj_merge_block_coords()
        img = np.empty((side, side, 3), np.float32)
        pv = pv.reshape(-1, 3 * tps * ps * ps)
        for s in range(rows.shape[0]):
            for ch in range(3):
                base = ch * tps * ps * ps  # t=0
                blk = pv[s, base: base + ps * ps].reshape(ps, ps)
                img[rows[s]*ps:(rows[s]+1)*ps, cols[s]*ps:(cols[s]+1)*ps, ch] = blk * 0.5 + 0.5
        return np.ascontiguousarray(img, np.float32)

    def _predict_chunk_vla_jepa(self, observations: dict[str, Any]) -> np.ndarray:
        from PIL import Image as _PILImage
        proc = self._vlajepa_proc
        pil_imgs = []
        for key in self.image_keys[:2]:
            if key not in observations:
                raise KeyError(f"vla_jepa image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.float32)
            if img.ndim != 3 or img.shape[0] != 3:
                raise ValueError(f"{key}: expected CHW float [3,H,W], got {img.shape}")
            hwc_u8 = np.clip(np.transpose(img, (1, 2, 0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            pil = _PILImage.fromarray(hwc_u8, mode="RGB").resize(
                (224, 224), resample=getattr(_PILImage, "Resampling", _PILImage).BOX)
            pil_imgs.append(pil)

        content = [{"type": "image", "image": im} for im in pil_imgs]
        content.append({"type": "text", "text": VLA_JEPA_PROMPT_TPL.format(
            instruction=(observations.get("task", "") or ""))})
        qi = proc.apply_chat_template(
            [[{"role": "user", "content": content}]], tokenize=True, add_generation_prompt=True,
            return_dict=True, processor_kwargs={"padding": True, "return_tensors": "pt"})
        lang = qi["input_ids"][0].cpu().numpy().astype(np.int32)
        pv = qi["pixel_values"].cpu().float().numpy()          # [n_views*256, 1536]
        n_views = len(pil_imgs)
        per = pv.shape[0] // n_views
        images_f32 = [self._vj_unpatchify(pv[v*per:(v+1)*per]) for v in range(n_views)]

        st = observations["observation.state"]
        if isinstance(st, torch.Tensor):
            st = st.numpy()
        st = np.asarray(st, dtype=np.float32).reshape(-1)[: self.max_state_dim]
        st = self._vlajepa_state_norm(st)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[: st.shape[0]] = st

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_f32:
            ip = req.images.add()
            ip.encoding = self.pb.Image.F32_RGB_01
            ip.height = img.shape[0]; ip.width = img.shape[1]
            ip.data = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        req.state.extend(float(x) for x in state_padded)

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        return self._vlajepa_action_unnorm(chunk)

    def _predict_chunk_molmoact2(self, observations: dict[str, Any]) -> np.ndarray:
        # The views go up as uint8 at their own size: the server reproduces the processor's resize to 378.
        images_u8: list[np.ndarray] = []
        for key in self.image_keys:
            if key not in observations:
                raise KeyError(f"image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img)
            if img.ndim != 3 or img.shape[0] != 3:
                raise ValueError(f"{key}: expected CHW [3, H, W], got {img.shape}")
            hwc = np.transpose(img, (1, 2, 0))
            if hwc.dtype != np.uint8:
                hwc = np.clip(np.rint(hwc.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
            images_u8.append(np.ascontiguousarray(hwc))

        s = observations["observation.state"]
        if isinstance(s, torch.Tensor):
            s = s.numpy()
        s = np.asarray(s, dtype=np.float32).reshape(-1)
        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        lang = self._molmoact2.ids(self.tok, task, s, len(images_u8))
        if len(lang) > self.max_length:
            raise ValueError(f"MolmoAct2 prompt is {len(lang)} tokens, more than --max-length {self.max_length}")

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width = img.shape[1]
            ip.data = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)   # the state is in the prompt
        state_padded[: min(s.shape[0], self.max_state_dim)] = s[: self.max_state_dim]
        req.state.extend(state_padded.tolist())

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        return (np.array(resp.action_chunk, dtype=np.float32)
                  .reshape(resp.chunk_size, resp.action_dim))

    def _predict_chunk_pi05(self, observations: dict[str, Any]) -> np.ndarray:
        if self._pi05_state_q01 is None:
            raise RuntimeError("arch=pi05 needs state stats; pass --stats-json "
                               "<LIBERO meta/stats.json> (or allow the lerobot/libero fetch).")
        images_f32: list[np.ndarray] = []
        for key in self.image_keys:
            if key not in observations:
                raise KeyError(
                    f"image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.float32)
            if img.ndim != 3 or img.shape[0] != 3:
                raise ValueError(f"{key}: expected CHW float32 [3, H, W], got {img.shape}")
            img = _resize_with_pad(img, self.image_size, self.image_size, pad_value=0.0)
            img_hwc = np.transpose(img, (1, 2, 0))
            images_f32.append(np.ascontiguousarray(img_hwc, dtype=np.float32))

        s = observations["observation.state"]
        if isinstance(s, torch.Tensor):
            s = s.numpy()
        s = np.asarray(s, dtype=np.float32).reshape(-1)
        d = self._pi05_state_q01.shape[0]
        span = self._pi05_state_q99 - self._pi05_state_q01
        span = np.where(span == 0, np.float32(1e-8), span)  # constant dimension, as LeRobot's normalizer
        normed = 2.0 * (s[:d] - self._pi05_state_q01) / span - 1.0
        bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
        disc = np.digitize(normed, bins=bins) - 1

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        cleaned = task.strip().replace("_", " ").replace("\n", " ")
        state_str = " ".join(map(str, disc.tolist()))
        if os.environ.get("VLA_PI05_PROMPT") == "openpi":
            # openpi's pi05 prompt (discrete_state_input=False): BOS, the task and
            # "\n", no state; the form openpi-trained checkpoints were tuned on.
            prompt = f"{cleaned}\n"
        else:
            # LeRobot's state-in-prompt form.
            prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
        toks = self.tok(prompt, padding=False, truncation=True,
                        max_length=self.max_length, return_tensors="np")
        lang = toks["input_ids"][0].astype(np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_f32:
            ip = req.images.add()
            ip.encoding = self.pb.Image.F32_RGB_01
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(lang.tolist())
        req.state.extend([0.0] * self.max_state_dim)

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        return (np.array(resp.action_chunk, dtype=np.float32)
                  .reshape(resp.chunk_size, resp.action_dim))

    _EVO1_IMG_START         = "<img>"
    _EVO1_IMG_END           = "</img>"
    _EVO1_IMG_CTX           = "<IMG_CONTEXT>"
    _EVO1_NUM_IMAGE_TOKEN   = 256
    _EVO1_MAX_TEXT_LENGTH   = 1024
    _FIXED_NOISE_ARCHS = {
        "smolvla", "pi0", "pi05", "evo1", "gr00t_n1_5", "gr00t_n1_6", "gr00t_n1_7",
        "vla_jepa", "octo", "molmoact2",
    }

    def _maybe_add_fixed_noise(self, req) -> None:
        """Attach a reproducible noise vector when VLA_FIXED_NOISE_SEED is set.

        Without it the server draws flow-matching noise from a clock-seeded RNG,
        so two servers cannot be compared action-for-action. Pinning the noise
        client-side makes a kernel change (e.g. swapping in flash attention)
        verifiable: same inputs plus same noise must give the same actions.
        """
        seed = os.environ.get("VLA_FIXED_NOISE_SEED")
        if seed is None or self.arch not in self._FIXED_NOISE_ARCHS:
            return
        if self._noise_len is None:
            self.sock.send(req.SerializeToString())
            r = self.pb.PredictResponse()
            r.ParseFromString(self.sock.recv())
            if r.error:
                raise RuntimeError(f"vla-server error: {r.error}")
            self._noise_len = r.chunk_size * r.action_dim
        n = self._noise_len
        # Vary per step but reproducibly, so a replay of the same episode sends
        # the same sequence of noise vectors.
        rng = np.random.default_rng([int(seed), self._episode, self._step])
        # Evo-1 is trained on uniform[-1,1]; matching that keeps the check in
        # the distribution the model actually sees.
        if self.arch == "evo1":
            req.noise.extend(rng.uniform(-1.0, 1.0, size=n).astype(np.float32).tolist())
        else:
            req.noise.extend(rng.standard_normal(n, dtype=np.float32).tolist())

    def _predict_chunk_evo1(self, observations: dict[str, Any]) -> np.ndarray:

        import cv2 as _cv2
        images_raw = observations["image"]
        image_mask = observations.get("image_mask", [1] * len(images_raw))
        if len(image_mask) != len(images_raw):
            raise ValueError(
                f"evo1: image_mask len {len(image_mask)} != images len {len(images_raw)}")
        images_u8: list[np.ndarray] = []
        for i, im in enumerate(images_raw):
            arr = im.numpy() if isinstance(im, torch.Tensor) else np.asarray(im)
            arr = np.asarray(arr, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(
                    f"evo1 image[{i}]: expected HWC u8 with C=3, got {arr.shape} dtype={arr.dtype}")
            arr = _cv2.resize(arr, (self.image_size, self.image_size))
            arr = _cv2.cvtColor(arr, _cv2.COLOR_BGR2RGB)
            images_u8.append(np.ascontiguousarray(arr))

        s = observations["state"]
        if isinstance(s, torch.Tensor):
            s = s.numpy()
        s = np.asarray(s, dtype=np.float32).reshape(-1)
        if s.size > self.max_state_dim:
            raise ValueError(
                f"evo1: state has {s.size} dims, exceeds max_state_dim={self.max_state_dim}")
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[:s.size] = s

        instr = observations.get("prompt", "") or ""
        if isinstance(instr, bytes):
            instr = instr.decode()
        n_views = len(images_u8)
        image_block = (self._EVO1_IMG_START
                       + self._EVO1_IMG_CTX * self._EVO1_NUM_IMAGE_TOKEN
                       + self._EVO1_IMG_END)
        prompt = "".join(f"Image-{i+1}: {image_block}\n" for i in range(n_views)) + instr.strip()

        model_inputs = self.tok(prompt, return_tensors="np",
                                padding="max_length", truncation=True,
                                max_length=self._EVO1_MAX_TEXT_LENGTH)
        input_ids_full = model_inputs["input_ids"][0].astype(np.int32)
        attn_mask      = model_inputs["attention_mask"][0].astype(np.int32).copy()
        n_real = int((attn_mask > 0).sum())

        img_ctx_id = self.tok.convert_tokens_to_ids(self._EVO1_IMG_CTX)
        if img_ctx_id is None or img_ctx_id == self.tok.unk_token_id:
            raise RuntimeError(
                f"evo1: tokenizer has no '{self._EVO1_IMG_CTX}' token - "
                f"check that you're loading OpenGVLab/InternVL3-1B with trust_remote_code=True")
        ctx_positions = np.where(input_ids_full == img_ctx_id)[0]
        expected = n_views * self._EVO1_NUM_IMAGE_TOKEN
        if ctx_positions.size != expected:
            raise RuntimeError(
                f"evo1: expected {expected} IMG_CTX positions in input_ids, "
                f"got {ctx_positions.size}. Prompt was truncated to max_length={self._EVO1_MAX_TEXT_LENGTH}? "
                f"instruction len={len(instr)}")
        cursor = 0
        for i in range(n_views):
            slot = ctx_positions[cursor:cursor + self._EVO1_NUM_IMAGE_TOKEN]
            if not image_mask[i]:
                attn_mask[slot] = 0
            cursor += self._EVO1_NUM_IMAGE_TOKEN

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()

        req.lang_tokens.extend(input_ids_full[:n_real].tolist())
        req.state.extend(state_padded.tolist())
        req.attention_mask.extend(attn_mask.tolist())
        self._maybe_add_fixed_noise(req)

        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        return (np.array(resp.action_chunk, dtype=np.float32)
                  .reshape(resp.chunk_size, resp.action_dim))

    def _predict_chunk_octo(self, observations: dict[str, Any]) -> np.ndarray:
        # OctoPipelineAdapter has already rotated and resized these. A wrist view is
        # sent when the observation carries one; a checkpoint without one just
        # leaves that slot out of the sequence.
        images_u8: list[np.ndarray] = []
        for key in self.image_keys[:2]:
            if key not in observations:
                continue
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.uint8)
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"octo: {key} expected HWC uint8 [H,W,3], got {img.shape}")
            images_u8.append(np.ascontiguousarray(img, dtype=np.uint8))
        if not images_u8:
            raise KeyError(f"octo: no image keys found in observations; got {list(observations.keys())}")

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        # The checkpoint's own text_processor: t5-base, max_length=16,
        # padding="max_length", truncation=True. Octo's T5 encoder needs the real
        # padding mask, so it is sent alongside the ids.
        toks = self.tok(task, return_tensors="np", padding="max_length",
                        truncation=True, max_length=self.max_length)
        input_ids = toks["input_ids"][0].astype(np.int32)
        attn_mask = toks["attention_mask"][0].astype(np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(input_ids.tolist())
        req.attention_mask.extend(attn_mask.tolist())

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        # World units already: Octo's dataset_statistics lives inside the checkpoint
        # GGUF, so the server un-normalizes rather than handing the client a
        # --stats-json it would have to extract from a multi-hundred-MB file.
        return (np.array(resp.action_chunk, dtype=np.float32)
                  .reshape(resp.chunk_size, resp.action_dim))

    def _oft_image(self, observations: dict[str, Any], key: str) -> np.ndarray:
        if key not in observations:
            raise KeyError(f"image key '{key}' missing; got {list(observations.keys())}")
        img = observations[key]
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        img = np.asarray(img, dtype=np.float32)
        if img.ndim != 3 or img.shape[0] != 3:
            raise ValueError(f"{key}: expected CHW float [3, H, W], got {img.shape}")
        img_u8 = np.clip(np.transpose(img, (1, 2, 0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if img_u8.shape[0] != self.image_size or img_u8.shape[1] != self.image_size:
            img_u8 = np.array(Image.fromarray(img_u8, mode="RGB").resize(
                (self.image_size, self.image_size), resample=Image.LANCZOS), dtype=np.uint8)
        h, w = img_u8.shape[:2]
        s = 0.9 ** 0.5
        new_h, new_w = int(round(h * s)), int(round(w * s))
        off_h, off_w = (h - new_h) // 2, (w - new_w) // 2
        cropped = img_u8[off_h:off_h + new_h, off_w:off_w + new_w]
        img_u8 = np.array(Image.fromarray(cropped, mode="RGB").resize(
            (w, h), resample=Image.BILINEAR), dtype=np.uint8)
        return np.ascontiguousarray(img_u8, dtype=np.uint8)

    def _predict_chunk_bitvla(self, observations: dict[str, Any]) -> np.ndarray:

        images_u8 = [self._oft_image(observations, k) for k in self.image_keys[:BITVLA_N_VIEWS]]

        s = observations["observation.state"]
        if isinstance(s, torch.Tensor):
            s = s.numpy()
        s = np.asarray(s, dtype=np.float32).reshape(-1)
        state_norm = self._bitvla_proprio_norm(s)

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        user_content = (BITVLA_IMAGE_PAD_TOKEN * (BITVLA_N_VIEWS * BITVLA_N_PATCHES_PER_VIEW)
                        + BITVLA_PROPRIO_PAD_TOKEN
                        + BITVLA_USER_PROMPT_TPL.format(instruction=task.lower()))
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False, add_generation_prompt=True)
        lang_ids = self.tok(prompt, add_special_tokens=True)["input_ids"]

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang_ids)
        req.state.extend(float(x) for x in state_norm)

        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp

        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))

        chunk[..., -1] = np.sign(2.0 * chunk[..., -1] - 1.0)
        chunk[..., -1] *= -1.0
        return chunk

    def _predict_chunk_vla_adapter(self, observations: dict[str, Any]) -> np.ndarray:
        images_u8 = [self._oft_image(observations, k) for k in self.image_keys[:VLA_ADAPTER_N_VIEWS]]

        st = observations["observation.state"]
        if isinstance(st, torch.Tensor):
            st = st.numpy()
        st = np.asarray(st, dtype=np.float32).reshape(-1)[:8]
        st = self._bitvla_proprio_norm(st)

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        prompt = VLA_ADAPTER_PROMPT_TPL.format(instruction=task.lower())
        lang_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width = img.shape[1]
            ip.data = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang_ids)
        req.state.extend(float(x) for x in st)

        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp

        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        chunk[..., -1] = np.sign(2.0 * chunk[..., -1] - 1.0)
        chunk[..., -1] *= -1.0
        return chunk

    def _predict_chunk_openvla_oft(self, observations: dict[str, Any]) -> np.ndarray:
        images_u8 = [self._oft_image(observations, k) for k in self.image_keys[:OPENVLA_OFT_N_VIEWS]]

        st = observations["observation.state"]
        if isinstance(st, torch.Tensor):
            st = st.numpy()
        st = np.asarray(st, dtype=np.float32).reshape(-1)[:8]
        st = self._oft_proprio_norm(st)

        task = observations.get("task", "")
        if isinstance(task, bytes):
            task = task.decode()
        prompt = OPENVLA_OFT_PROMPT_TPL.format(instruction=task.lower())
        lang_ids = self.tok(prompt, add_special_tokens=True)["input_ids"]
        if not lang_ids or lang_ids[-1] != OPENVLA_OFT_EMPTY_TOKEN:
            lang_ids = list(lang_ids) + [OPENVLA_OFT_EMPTY_TOKEN]

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width = img.shape[1]
            ip.data = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang_ids)
        req.state.extend(float(x) for x in st)

        self.sock.send(req.SerializeToString())
        resp = self.pb.PredictResponse()
        resp.ParseFromString(self.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp

        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        chunk[..., -1] = np.sign(2.0 * chunk[..., -1] - 1.0)
        chunk[..., -1] *= -1.0
        return chunk


    _GR00T_IMG_PAD_TOKEN  = "<|image_pad|>"
    _GR00T_IMG_PAD_ID     = 151655
    _GR00T_N_TOK_PER_VIEW = 64
    _GR00T_TARGET_SIZE    = 256
    _GR00T_CROP_FRACTION  = 0.95
    _GR00T_SHORTEST_EDGE  = 256

    @staticmethod
    def _gr00t_eval_image_transform(img_u8_hwc: np.ndarray, target_size: int,
                                    shortest_edge: int, crop_fraction: float) -> np.ndarray:

        import cv2
        img = img_u8_hwc
        h, w = img.shape[:2]

        if h != w:
            side = max(h, w)
            pad = np.zeros((side, side, 3), dtype=img.dtype)
            pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img
            img = pad; h, w = side, side

        short = min(h, w)
        if short > shortest_edge:
            scale = shortest_edge / short
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        nh, nw = int(round(h * crop_fraction)), int(round(w * crop_fraction))
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        img = img[y0:y0 + nh, x0:x0 + nw]; h, w = img.shape[:2]

        short = min(h, w)
        if short != shortest_edge:
            scale = shortest_edge / short
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)

        if img.shape[:2] != (target_size, target_size):
            img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img, dtype=np.uint8)

    # Fallback layout: the EEF-style embodiments (x/y/z/rpy + 2-finger gripper)
    # the GR00T paths were first written against. Checkpoints trained on a joint
    # space name their modalities differently ("single_arm", "gripper", ...), so
    # the real layout is read out of the checkpoint's statistics JSON instead -
    # see _gr00t_modality_layout.
    _GR00T_STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
    _GR00T_STATE_DIMS = (1,   1,   1,   1,      1,       1,    2)

    @classmethod
    def _gr00t_modality_layout(cls, group_stats: dict) -> tuple[list[str], list[int]]:
        """Ordered modality names and their widths for one statistics group.

        Keeps the historical EEF order when the checkpoint has every one of
        those modalities; otherwise follows the order the checkpoint itself
        declares, which is the order GR00T's processor concatenates them in.
        """
        if all(k in group_stats for k in cls._GR00T_STATE_KEYS):
            keys = list(cls._GR00T_STATE_KEYS)
        else:
            keys = list(group_stats.keys())
        dims = [int(np.asarray(group_stats[k]["q01"], dtype=np.float32).reshape(-1).size)
                for k in keys]
        return keys, dims

    @staticmethod
    def _gr00t_quantile(group_stats: dict, keys: list[str], field: str) -> np.ndarray:
        """Concatenate one quantile field across modalities, in the given order."""
        parts = []
        for k in keys:
            if k not in group_stats:
                raise KeyError(f"modality {k!r} not in statistics group; have {list(group_stats)}")
            if field not in group_stats[k]:
                raise KeyError(f"modality {k!r} lacks {field!r}; GR00T N1.7 needs q01/q99")
            parts.append(np.asarray(group_stats[k][field], dtype=np.float32).reshape(-1))
        return np.concatenate(parts).astype(np.float32)

    def _predict_chunk_gr00t_n1_7(self, observations: dict[str, Any]) -> np.ndarray:

        import re

        images_f32: list[np.ndarray] = []
        for key in ("video.image", "video.wrist_image"):
            if key not in observations:
                raise KeyError(
                    f"gr00t_n1_7 image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.uint8)

            while img.ndim > 3:
                img = img[0]
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"{key}: expected HWC u8 [H, W, 3], got {img.shape} dtype={img.dtype}")
            img_u8 = self._gr00t_eval_image_transform(
                img, self._GR00T_TARGET_SIZE, self._GR00T_SHORTEST_EDGE, self._GR00T_CROP_FRACTION)

            img_f32 = np.ascontiguousarray(img_u8.astype(np.float32) / 255.0)
            images_f32.append(img_f32)

        state_chunks = []
        state_keys = getattr(self, "_gr00t_state_keys", None) or self._GR00T_STATE_KEYS
        state_dims = getattr(self, "_gr00t_state_dims", None) or self._GR00T_STATE_DIMS
        for key, dim in zip(state_keys, state_dims):
            mk = f"state.{key}"
            if mk not in observations:
                raise KeyError(
                    f"gr00t_n1_7 state key '{mk}' missing; this checkpoint's statistics "
                    f"declare {list(state_keys)}; got {list(observations.keys())}")
            v = observations[mk]
            if isinstance(v, torch.Tensor):
                v = v.numpy()
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            if v.size != dim:

                raise ValueError(f"gr00t_n1_7 state '{mk}': expected {dim}-d, got {v.size}-d")
            state_chunks.append(v)
        state_raw = np.concatenate(state_chunks, axis=0).astype(np.float32)
        # Reference frame for relative actions: the raw, un-normalised state of
        # this observation. Every step of the chunk is an offset from it.
        self._gr00t_last_state_raw = state_raw.copy()
        if self._gr00t_state_norm is not None:
            state_raw = self._gr00t_state_norm(state_raw)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[: state_raw.size] = state_raw

        task_field = observations.get("task", "")
        if isinstance(task_field, tuple):
            task_field = task_field[0] if task_field else ""
        if isinstance(task_field, bytes):
            task_field = task_field.decode()
        task = task_field
        language = re.sub(r"[^\w\s]", "", task.lower())
        n_views = len(images_f32)
        conv = [{"role": "user", "content": [
            *[{"type": "image"} for _ in range(n_views)],
            {"type": "text", "text": language},
        ]}]
        text = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        expanded: list[int] = []
        for tid in ids:
            if tid == self._GR00T_IMG_PAD_ID:
                expanded.extend([self._GR00T_IMG_PAD_ID] * self._GR00T_N_TOK_PER_VIEW)
            else:
                expanded.append(tid)
        lang = np.array(expanded, dtype=np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_f32:
            ip = req.images.add()
            ip.encoding = self.pb.Image.F32_RGB_01
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        req.state.extend(float(x) for x in state_padded)

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        if self._gr00t_action_unnorm is not None:

            chunk = self._gr00t_action_unnorm(chunk)
        return chunk

    _GR00T_N16_IMG_PAD_ID     = 151669
    _GR00T_N16_IMG_START_ID   = 151670
    _GR00T_N16_IMG_END_ID     = 151671
    _GR00T_N16_N_TOK_PER_VIEW = 64

    _GR00T_N15_N_TOK_PER_VIEW = 256
    _GR00T_N15_IMG_CTX_ID     = 151669
    _GR00T_N16_ACTION_HORIZON = 16

    @staticmethod
    def _gr00t_n16_image_transform(img_u8_hwc: np.ndarray, target_size: int,
                                   crop_fraction: float) -> np.ndarray:

        import cv2
        img = img_u8_hwc
        h, w = img.shape[:2]
        if h != w:
            side = max(h, w)
            pad = np.zeros((side, side, 3), dtype=img.dtype)
            pad[(side - h) // 2:(side - h) // 2 + h,
                (side - w) // 2:(side - w) // 2 + w] = img
            img = pad; h, w = side, side
        nh, nw = int(round(h * crop_fraction)), int(round(w * crop_fraction))
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        img = img[y0:y0 + nh, x0:x0 + nw]
        if img.shape[:2] != (target_size, target_size):
            img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img, dtype=np.uint8)

    def _predict_chunk_gr00t_n1_6(self, observations: dict[str, Any]) -> np.ndarray:

        import re

        images_f32: list[np.ndarray] = []
        for key in ("video.image", "video.wrist_image"):
            if key not in observations:
                raise KeyError(
                    f"gr00t_n1_6 image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.uint8)
            while img.ndim > 3:
                img = img[0]
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"{key}: expected HWC u8 [H, W, 3], got {img.shape} dtype={img.dtype}")

            img_u8 = self._gr00t_n16_image_transform(img, self.image_size, self._GR00T_CROP_FRACTION)
            images_f32.append(np.ascontiguousarray(img_u8.astype(np.float32) / 255.0))

        state_chunks = []
        for key, dim in zip(self._GR00T_STATE_KEYS, self._GR00T_STATE_DIMS):
            mk = f"state.{key}"
            if mk not in observations:
                raise KeyError(f"gr00t_n1_6 state key '{mk}' missing; got {list(observations.keys())}")
            v = observations[mk]
            if isinstance(v, torch.Tensor):
                v = v.numpy()
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            if v.size != dim:
                raise ValueError(f"gr00t_n1_6 state '{mk}': expected {dim}-d, got {v.size}-d")
            state_chunks.append(v)
        state_raw = np.concatenate(state_chunks, axis=0).astype(np.float32)
        if self._gr00t_state_norm is not None:
            state_raw = self._gr00t_state_norm(state_raw)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[: state_raw.size] = state_raw

        task_field = observations.get("task", "")
        if isinstance(task_field, tuple):
            task_field = task_field[0] if task_field else ""
        if isinstance(task_field, bytes):
            task_field = task_field.decode()

        language = re.sub(r"[^\w\s]", "", task_field.lower())

        n_views = len(images_f32)
        img_block = (lambda n:
            f"<image {n}><img>"
            + "<IMG_CONTEXT>" * self._GR00T_N16_N_TOK_PER_VIEW
            + "</img>")
        user_content = language + "".join(img_block(i + 1) for i in range(n_views))
        conv = [{"role": "user", "content": user_content}]
        text = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]

        n_slots = sum(1 for t in ids if t == self._GR00T_N16_IMG_PAD_ID)
        if n_slots != n_views * self._GR00T_N16_N_TOK_PER_VIEW:
            raise RuntimeError(
                f"gr00t_n1_6: expected {n_views * self._GR00T_N16_N_TOK_PER_VIEW} "
                f"<IMG_CONTEXT> slots in tokenized prompt, got {n_slots}. "
                f"Check that <IMG_CONTEXT> / <img> / </img> are special tokens in the tokenizer.")
        lang = np.array(ids, dtype=np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_f32:
            ip = req.images.add()
            ip.encoding = self.pb.Image.F32_RGB_01
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        req.state.extend(float(x) for x in state_padded)

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        if self._gr00t_action_unnorm is not None:

            chunk = self._gr00t_action_unnorm(chunk)
        return chunk

    def _predict_chunk_gr00t_n1_5(self, observations: dict[str, Any]) -> np.ndarray:

        import cv2 as _cv2

        images_u8: list[np.ndarray] = []
        for key in ("video.image", "video.wrist_image"):
            if key not in observations:
                raise KeyError(
                    f"gr00t_n1_5 image key '{key}' missing; got {list(observations.keys())}")
            img = observations[key]
            if isinstance(img, torch.Tensor):
                img = img.numpy()
            img = np.asarray(img, dtype=np.uint8)
            while img.ndim > 3:
                img = img[0]
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"{key}: expected HWC u8 [H, W, 3], got {img.shape}")
            img = _cv2.resize(img, (self.image_size, self.image_size), interpolation=_cv2.INTER_AREA)
            images_u8.append(np.ascontiguousarray(img))

        state_chunks = []
        for key, dim in zip(self._GR00T_STATE_KEYS, self._GR00T_STATE_DIMS):
            mk = f"state.{key}"
            if mk not in observations:
                raise KeyError(f"gr00t_n1_5 state key '{mk}' missing; got {list(observations.keys())}")
            v = observations[mk]
            if isinstance(v, torch.Tensor):
                v = v.numpy()
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            if v.size != dim:
                raise ValueError(f"gr00t_n1_5 state '{mk}': expected {dim}-d, got {v.size}-d")
            state_chunks.append(v)
        state_raw = np.concatenate(state_chunks, axis=0).astype(np.float32)
        if self._gr00t_state_norm is not None:
            state_raw = self._gr00t_state_norm(state_raw)
        state_padded = np.zeros(self.max_state_dim, dtype=np.float32)
        state_padded[: state_raw.size] = state_raw

        task_field = observations.get("task", "")
        if isinstance(task_field, tuple):
            task_field = task_field[0] if task_field else ""
        if isinstance(task_field, bytes):
            task_field = task_field.decode()
        n_views = len(images_u8)

        sys_turn = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        img_part = "".join(
            f"<image {i + 1}><img>" + "<IMG_CONTEXT>" * self._GR00T_N15_N_TOK_PER_VIEW + "</img>"
            for i in range(n_views))
        text = (sys_turn + "<|im_start|>user\n" + img_part + str([task_field])
                + "<|im_end|>\n<|im_start|>assistant\n")
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        n_ctx = sum(1 for t in ids if t == self._GR00T_N15_IMG_CTX_ID)
        if n_ctx != n_views * self._GR00T_N15_N_TOK_PER_VIEW:
            raise RuntimeError(
                f"gr00t_n1_5: expected {n_views * self._GR00T_N15_N_TOK_PER_VIEW} "
                f"<IMG_CONTEXT> in tokenized prompt, got {n_ctx}.")

        lang = np.array(ids, dtype=np.int32)

        req = self.pb.PredictRequest()
        req.request_id = self._step
        self._step += 1
        for img in images_u8:
            ip = req.images.add()
            ip.encoding = self.pb.Image.RGB_U8
            ip.height = img.shape[0]
            ip.width  = img.shape[1]
            ip.data   = img.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        req.state.extend(float(x) for x in state_padded)

        self._maybe_add_fixed_noise(req)
        self.sock.send(req.SerializeToString())
        body = self.sock.recv()
        resp = self.pb.PredictResponse()
        resp.ParseFromString(body)
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        self._last_response = resp
        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        if self._gr00t_action_unnorm is not None:
            chunk = self._gr00t_action_unnorm(chunk)
        return chunk

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

class VlaCppSimplerGr00tClient:

    arch_type = "gr00t"

    _STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper")
    _ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
    _ACTION_MEANSTD_KEYS = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})
    _VIDEO_KEY = "image_0"
    _LANG_KEY = "annotation.human.action.task_description"

    _DECODE_HORIZON = 8

    def __init__(
        self,
        vla_addr: str,
        stats_json: str,
        embodiment: str = "oxe_widowx",
        n_action_steps: int = 1,
        recv_timeout_ms: int = 120_000,
        tokenizer: str | None = None,
        image_size: int | None = None,
    ):

        self._c = VlaCppClient(
            vla_addr=vla_addr, arch="gr00t_n1_6", tokenizer_name=tokenizer,
            image_size=image_size, max_state_dim=None, real_action_dim=7,
            image_keys=[], max_length=48, recv_timeout_ms=recv_timeout_ms,
            n_action_steps=1, stats_json=None, bitvla_unnorm_key=None,
        )
        blob = json.loads(Path(stats_json).read_text())
        if embodiment not in blob:
            raise KeyError(f"embodiment {embodiment!r} not in {stats_json}; have {list(blob)}")
        st = blob[embodiment]
        if "state" not in st or "action" not in st:
            raise KeyError(f"{stats_json}::{embodiment} missing state/action stats")
        sk = st["state"]
        self._s_min = np.array([sk[k]["min"][0] for k in self._STATE_KEYS], dtype=np.float32)
        self._s_max = np.array([sk[k]["max"][0] for k in self._STATE_KEYS], dtype=np.float32)
        ak = st["action"]
        self._a_mean = np.array([ak[k]["mean"][0] for k in self._ACTION_KEYS], dtype=np.float32)
        self._a_std = np.array([ak[k]["std"][0] for k in self._ACTION_KEYS], dtype=np.float32)
        self._a_min = np.array([ak[k]["min"][0] for k in self._ACTION_KEYS], dtype=np.float32)
        self._a_max = np.array([ak[k]["max"][0] for k in self._ACTION_KEYS], dtype=np.float32)
        self._a_meanstd = np.array(
            [k in self._ACTION_MEANSTD_KEYS for k in self._ACTION_KEYS], dtype=bool)
        if n_action_steps < 1:
            raise ValueError(f"n_action_steps must be >= 1, got {n_action_steps}")
        self.n_action_steps = n_action_steps
        self._queue: deque = deque(maxlen=n_action_steps)

        _PATCH, _PSHUF = 14, 2
        self._n_tok_per_view = (self._c.image_size // _PATCH // _PSHUF) ** 2
        print(f"vla-cpp-direct[arch=gr00t_n1_6/simpler]: embodiment={embodiment} "
              f"image_size={self._c.image_size} tokens/view={self._n_tok_per_view} "
              f"state(min/max+clip, 8-D) action(mean-std EEF + min/max gripper, 7-D) "
              f"n_action_steps={n_action_steps} via {stats_json}", flush=True)

    def get_arch(self) -> str:
        return self.arch_type

    def reset(self) -> None:
        self._queue.clear()

    def get_action(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:

        if not self._queue:
            chunk = self._predict_chunk(observation)
            for row in chunk[: self.n_action_steps]:
                self._queue.append(np.ascontiguousarray(row, dtype=np.float32))
        row = self._queue.popleft()
        return {k: row[i].reshape(1, 1, 1).astype(np.float32)
                for i, k in enumerate(self._ACTION_KEYS)}

    def _state_norm(self, sv: np.ndarray) -> np.ndarray:

        mn, mx = self._s_min, self._s_max
        return np.clip(_minmax_norm(sv, mn, mx, ~np.isclose(mx, mn)), -1.0, 1.0)

    def _decode_action(self, chunk: np.ndarray) -> np.ndarray:

        norm = chunk[: self._DECODE_HORIZON, : len(self._ACTION_KEYS)].astype(np.float32)
        raw = np.empty_like(norm)
        for j in range(len(self._ACTION_KEYS)):
            col = norm[:, j]
            if self._a_meanstd[j]:

                raw[:, j] = col * self._a_std[j] + self._a_mean[j] if self._a_std[j] != 0 else col
            else:

                raw[:, j] = ((np.clip(col, -1.0, 1.0) + 1.0) * 0.5
                             * (self._a_max[j] - self._a_min[j]) + self._a_min[j])
        return raw

    def _predict_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        import re
        c = self._c

        img = observation["video"][self._VIDEO_KEY]
        if isinstance(img, torch.Tensor):
            img = img.numpy()
        img = np.asarray(img, dtype=np.uint8)
        while img.ndim > 3:
            img = img[0]
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"oxe_widowx image: expected HWC u8 [H,W,3], got {img.shape}")
        img_u8 = VlaCppClient._gr00t_n16_image_transform(
            img, c.image_size, VlaCppClient._GR00T_CROP_FRACTION)
        img_f32 = np.ascontiguousarray(img_u8.astype(np.float32) / 255.0)

        sv = np.array(
            [float(np.asarray(observation["state"][k]).reshape(-1)[0]) for k in self._STATE_KEYS],
            dtype=np.float32)
        sv = self._state_norm(sv)
        state_padded = np.zeros(c.max_state_dim, dtype=np.float32)
        state_padded[: sv.size] = sv

        lang_field = observation["language"][self._LANG_KEY]
        text = lang_field[0][0] if isinstance(lang_field, (list, tuple)) else str(lang_field)
        if isinstance(text, bytes):
            text = text.decode()
        language = re.sub(r"[^\w\s]", "", text.lower())
        img_block = ("<image 1><img>"
                     + "<IMG_CONTEXT>" * self._n_tok_per_view
                     + "</img>")
        conv = [{"role": "user", "content": language + img_block}]
        prompt = c.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        ids = c.tok(prompt, add_special_tokens=False)["input_ids"]
        n_slots = sum(1 for t in ids if t == VlaCppClient._GR00T_N16_IMG_PAD_ID)
        if n_slots != self._n_tok_per_view:
            raise RuntimeError(
                f"gr00t_n1_6/simpler: expected {self._n_tok_per_view} "
                f"<IMG_CONTEXT> slots, got {n_slots}. Check the tokenizer's special tokens.")
        lang = np.array(ids, dtype=np.int32)

        req = c.pb.PredictRequest()
        req.request_id = c._step
        c._step += 1
        ip = req.images.add()
        ip.encoding = c.pb.Image.F32_RGB_01
        ip.height = img_f32.shape[0]
        ip.width = img_f32.shape[1]
        ip.data = img_f32.tobytes()
        req.lang_tokens.extend(int(t) for t in lang)
        req.state.extend(float(x) for x in state_padded)
        c.sock.send(req.SerializeToString())
        resp = c.pb.PredictResponse()
        resp.ParseFromString(c.sock.recv())
        if resp.error:
            raise RuntimeError(f"vla-server error: {resp.error}")
        c._last_response = resp
        chunk = (np.array(resp.action_chunk, dtype=np.float32)
                   .reshape(resp.chunk_size, resp.action_dim))
        return self._decode_action(chunk)

    def close(self):
        self._c.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
