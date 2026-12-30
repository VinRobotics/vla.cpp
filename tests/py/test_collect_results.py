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

"""The stats line vla-server prints against the collectors that parse it.

eval/collect_libero_results.py and eval/collect_simpler_results.py, and through
the first ci/check_thresholds.py, read the server's latency from its log. The
line is a printf in src/serving/server.cpp, so its format is taken from there:
a field added to the line and not to the parsers leaves every sweep without
server timings. Bare Python, like test_bindings.py."""

import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import collect_libero_results  # noqa: E402
import collect_simpler_results  # noqa: E402

LITERAL = r'"((?:[^"\\]|\\.)*)"'


def _server_formats():
    """The printf formats of the stats line in server.cpp, adjacent literals joined."""
    src = (ROOT / "src" / "serving" / "server.cpp").read_text()
    calls = re.findall(r'std::printf\(((?:\s*"(?:[^"\\]|\\.)*")+),', src)
    fmts = ["".join(re.findall(LITERAL, c)) for c in calls if '"vla-server: rid=' in c]
    assert len(fmts) == 2, "expected the none and the phase stats line in server.cpp"
    return fmts


def _log(fmt, n_lines):
    """n_lines stats lines as the server prints them (Python's % takes no ll)."""
    fmt = fmt.replace("%llu", "%d").replace("\\n", "\n")
    # queue, total, vision, inf, [prefill, denoise,] other
    ms = (0.5, 50.0, 20.0, 29.0) + ((9.0, 20.0) if fmt.count("%.1f") == 7 else ()) + (1.0,)
    return "".join(fmt % ((10 * i + 1, 10 * i + 1, 0) + ms) for i in range(n_lines))


def test_server_stats_line_parses():
    for fmt in _server_formats():
        for mod in (collect_libero_results, collect_simpler_results):
            with tempfile.TemporaryDirectory() as d:
                log = pathlib.Path(d) / "smolvla.log"
                log.write_text("vla-server: bound to tcp://*:5555. ready.\n" + _log(fmt, 4))
                got = mod.parse_server_log(log)
            # the first stats line is the cold call and is dropped
            want = {"n_samples": 3, "total": 50.0, "vision": 20.0, "inf": 29.0, "other": 1.0}
            assert got == want, (mod.__name__, fmt, got)


def test_older_stats_line_still_parses():
    # before the request queue: no superseded and queue fields
    line = "vla-server: rid=%d  served=%d  total=50.0 ms  vision=20.0  inf=29.0  other=1.0\n"
    with tempfile.TemporaryDirectory() as d:
        log = pathlib.Path(d) / "smolvla.log"
        log.write_text("".join(line % (i, i) for i in (1, 11, 21)))
        for mod in (collect_libero_results, collect_simpler_results):
            assert mod.parse_server_log(log)["n_samples"] == 2, mod.__name__


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_collect_results: server stats line OK")
