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

"""Regression tests for the SmolVLA converter's vision geometry checks."""

import pathlib
import sys
import types


SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"


def _stub_deps():
    np = types.ModuleType("numpy")
    np.ndarray = type("ndarray", (), {})
    np.float32 = "f32"
    np.zeros = np.ones = np.asarray = np.ascontiguousarray = lambda *a, **k: None
    sys.modules.setdefault("numpy", np)

    gguf = types.ModuleType("gguf")
    gguf.GGMLQuantizationType = types.SimpleNamespace(F32="F32", BF16="BF16")
    gguf.GGUFWriter = type("GGUFWriter", (), {})
    sys.modules.setdefault("gguf", gguf)

    st = types.ModuleType("safetensors")
    st.safe_open = lambda *a, **k: None
    sys.modules.setdefault("safetensors", st)


class _Slice:
    def __init__(self, shape):
        self.shape = shape

    def get_shape(self):
        return self.shape


class _SafeOpen:
    def __init__(self, converter):
        self.shapes = {
            f"{converter.PFX_VIS}.embeddings.patch_embedding.weight": [960, 3, 16, 16],
            f"{converter.PFX_VIS}.embeddings.position_embedding.weight": [1024, 960],
            f"{converter.PFX_VIS}.encoder.layers.0.mlp.fc1.weight": [2560, 960],
        }

    def get_slice(self, name):
        return _Slice(self.shapes[name])


def test_rejects_invalid_pixel_shuffle_grid():
    _stub_deps()
    sys.path.insert(0, str(SCRIPTS))
    import convert_smolvla_to_gguf as converter

    sf = _SafeOpen(converter)
    keys = set(sf.shapes)
    keys.add(converter.PFX_CONN)
    keys.add(f"{converter.PFX_VIS}.encoder.layers.0.layer_norm1.weight")

    for scale in (3, 0):
        try:
            converter._probe_vision(sf, keys, {"scale_factor": scale})
        except SystemExit as exc:
            assert "positive divisor" in str(exc)
        else:
            raise AssertionError(f"invalid scale_factor {scale} was accepted")


if __name__ == "__main__":
    test_rejects_invalid_pixel_shuffle_grid()
    print("smolvla converter geometry: ok")
