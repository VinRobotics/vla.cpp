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

"""Which stored initial state each episode of eval/sim/libero/libero_env.py starts from.

LIBERO ships 50 per task and an eval walks through them in order, so episode k must
not depend on how the episodes before it ended. The simulator and its dependencies
are stubbed: only the reset bookkeeping is under test, and it runs on bare Python."""

import importlib.util
import pathlib
import sys
import types
from unittest import mock

LIBERO_ENV = pathlib.Path(__file__).resolve().parents[2] / "eval" / "sim" / "libero" / "libero_env.py"
N_INIT_STATES = 50
EPISODE_LENGTH = 4


class _Sim:
    """OffScreenRenderEnv, reduced to the calls LiberoEnv makes."""

    def __init__(self, **kwargs):
        self.robots = [types.SimpleNamespace(controller=types.SimpleNamespace(use_delta=True, ee_ori_mat=None))]
        self.loaded = []
        self.success = False

    def seed(self, seed): pass
    def close(self): pass
    def reset(self): return self._obs()
    def check_success(self): return self.success
    def step(self, action): return self._obs(), 0.0, self.success, {}

    def set_init_state(self, state):
        self.loaded.append(state)
        self.success = False
        return self._obs()

    def _obs(self):
        return dict.fromkeys(("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                              "robot0_eef_quat", "robot0_gripper_qpos"), 0)


def _load_libero_env():
    gym = mock.MagicMock()
    gym.Env = type("Env", (), {"reset": lambda self, seed=None: None})
    torch = mock.MagicMock()
    torch.load.return_value = list(range(N_INIT_STATES))
    task = types.SimpleNamespace(name="t", language="t", problem_folder="p", bddl_file="b", init_states_file="i")
    suite = types.SimpleNamespace(tasks=[task], get_task=lambda i: task)
    libero = mock.MagicMock()
    libero.benchmark.get_benchmark_dict.return_value = {"libero_object": lambda: suite}
    libero.get_libero_path.return_value = "libero"
    stubs = {name: mock.MagicMock() for name in ("numpy", "imageio", "imageio.v2", "libero")}
    stubs |= {"torch": torch, "gymnasium": gym, "gymnasium.envs": gym.envs,
              "gymnasium.envs.registration": gym.envs.registration, "libero.libero": libero,
              "libero.libero.envs": types.SimpleNamespace(OffScreenRenderEnv=_Sim)}
    spec = importlib.util.spec_from_file_location("libero_env", LIBERO_ENV)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _initial_states(outcomes):
    """Run one episode per outcome as eval/client/run_sim_client_direct.py does and
    return the initial state each one started from."""
    env = _load_libero_env().LiberoEnv("libero_object", 0, episode_length=EPISODE_LENGTH)
    action = types.SimpleNamespace(ndim=1)
    starts = []
    for solved in outcomes:
        env.reset()
        starts.append(env._env.loaded[-1])
        done = truncated = False
        while not (done or truncated):
            env._env.success = solved
            _, _, done, truncated, info = env.step(action)
        assert (done, truncated, info["is_success"]) == (solved, not solved, solved)
    return starts


def test_initial_states_do_not_depend_on_outcomes():
    for outcomes in ([False] * 4, [True] * 4, [True, False, True, False]):
        starts = _initial_states(outcomes)
        assert starts == [0, 1, 2, 3], (outcomes, starts)


def test_every_initial_state_is_used_once():
    starts = _initial_states([True] * N_INIT_STATES)
    assert starts == list(range(N_INIT_STATES)), starts


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_libero_env: initial states OK")
