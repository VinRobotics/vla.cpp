# Prebuilt binaries

Each [release](https://github.com/VinRobotics/vla.cpp/releases) has a
`vla.cpp-<tag>-<platform>.tar.gz` that extracts to a `vla.cpp-<tag>-<platform>/`
directory holding `libvla`, `vla.h` and the binaries side by side. The Linux ones
and Windows ones ship `vla-cli`, `vla-bench`, `vla-server` and `vlm-server`;
macOS ships `vla-cli` and `vla-bench`. Windows builds are `.zip` files.

| Platform | Needs |
|---|---|
| `linux-x86_64-cpu` | AVX2 (Haswell or newer) |
| `linux-x86_64-cuda-12.8` | AVX2; sm_75/80/86/89/90/120 |
| `linux-x86_64-cuda-13.4` | AVX2; sm_75/80/86/89/90/120, driver 580 or newer |
| `linux-x86_64-rocm` | ROCm 7; gfx908 to gfx1201 |
| `linux-x86_64-sycl` | Intel GPU driver with Level Zero |
| `linux-x86_64-openvino` | Intel CPU; GPU and NPU with their drivers |
| `linux-aarch64-cpu` | ARMv8.2-A with dotprod and fp16 (Cortex-A76, Neoverse N1 or newer) |
| `linux-aarch64-cuda-13.4` | sm_87 (Orin), sm_110 (Thor), sm_121 (DGX Spark); a CUDA 13 driver |
| `linux-aarch64-hexagon` | Qualcomm Linux board with a Hexagon v73/v75/v79/v81 NPU |
| `windows-arm64-hexagon` | Snapdragon X; NPU driver 30.0.220 or newer |
| `windows-arm64-opencl` | Snapdragon X (Adreno GPU) |
| `macos-arm64-metal` | Apple Silicon |

```bash
TAG=<release tag>
PLATFORM=linux-x86_64-cuda-13.4
curl -LO https://github.com/VinRobotics/vla.cpp/releases/download/$TAG/vla.cpp-$TAG-$PLATFORM.tar.gz
tar -xzf vla.cpp-$TAG-$PLATFORM.tar.gz
./vla.cpp-$TAG-$PLATFORM/vla-cli --help
```

## Linux

The Linux tarballs are built on Ubuntu 24.04 and do not load on an older glibc
such as Ubuntu 22.04 or JetPack 6; build from source there. The ROCm and SYCL
ones are the exception and run on Ubuntu 22.04 too. Apart from the GPU runtime
and ZeroMQ, they carry every library they use.

- `vla-server` and `vlm-server` need `sudo apt install libzmq5`.
- For a CUDA tarball, also extract the matching
  `cudart-vla.cpp-<tag>-<platform>.tar.gz` in the same place unless the CUDA
  runtime is already installed; it drops `libcudart`, `libcublas` and
  `libcublasLt` next to the binaries.

```bash
curl -LO https://github.com/VinRobotics/vla.cpp/releases/download/$TAG/cudart-vla.cpp-$TAG-$PLATFORM.tar.gz
tar -xzf cudart-vla.cpp-$TAG-$PLATFORM.tar.gz
```

The SYCL and OpenVINO tarballs have the same kind of companion,
`oneapi-vla.cpp-<tag>-linux-x86_64-sycl.tar.gz` and
`openvino-vla.cpp-<tag>-linux-x86_64-openvino.tar.gz`, holding the oneAPI 2025.3
and OpenVINO 2026.4 runtimes. Extract it in the same place unless that runtime is
already set up (`setvars.sh`, `setupvars.sh`).

- **ROCm** needs ROCm 7 installed (HIP, hipBLAS, rocBLAS, hipBLASLt and the
  kernel libraries for your GPU); it is not bundled. If its `lib` directory is not
  in `ld.so.conf`, add it to `LD_LIBRARY_PATH`. ROCm 6 does not load it.
- **SYCL** needs the Intel GPU driver: `libze-intel-gpu1`, `libze1`,
  `intel-opencl-icd`, and your user in the `render` group
  ([backend/sycl.md](backend/sycl.md)). The log line `backend = SYCL` confirms the
  GPU is in use.
- **OpenVINO** runs on the CPU by default; `GGML_OPENVINO_DEVICE=GPU` or `NPU`
  needs that device's driver ([backend/ov.md](backend/ov.md)).
- **Hexagon** runs on Ubuntu 24.04 boards. FastRPC comes from the board, which
  ships only `libcdsprpc.so.1`, so link the unversioned name once, then point the
  NPU at the skels:

  ```bash
  ln -s /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 vla.cpp-$TAG-linux-aarch64-hexagon/lib/libcdsprpc.so
  export ADSP_LIBRARY_PATH=$PWD/vla.cpp-$TAG-linux-aarch64-hexagon/lib
  ```

  The skels are packaged as built, which the Arduino VENTUNO Q loads. Boards that
  load only vendor-processed skels, such as the Dragonwing IQ-10, need them
  processed first ([backend/hexagon.md](backend/hexagon.md)).

## macOS

The macOS build has no SentencePiece, so `vla-cli --text` tokenizes through
`scripts/tokenize_prompt.py`, which ships in the tarball and needs `transformers`
in the active Python. Keep `default.metallib` next to the binaries.

## Windows

The Windows zips target Snapdragon X laptops (Windows 11 on Arm) and run on the
CPU as well (`VLA_DEVICE=cpu`). `windows-arm64-hexagon` adds the NPU and
`windows-arm64-opencl` the Adreno GPU; a build has one or the other. Both need the
[Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.arm64.exe)
(ARM64).

### NPU

The NPU needs Hexagon NPU driver 30.0.220 or newer (Qualcomm's HND package). The
NPU code (`libggml-htp-v*.so` and their catalog `libggml-htp.cat`) is signed with
a self-signed test certificate, `ggml-htp-v1.cer`, shipped in the zip. Windows
loads it only after a one-off setup, as admin:

1. Turn Secure Boot off in the firmware setup, then run
   `bcdedit /set TESTSIGNING ON` and reboot.
2. Trust the certificate:

   ```
   certutil -addstore Root ggml-htp-v1.cer
   certutil -addstore TrustedPublisher ggml-htp-v1.cer
   ```

Without this the NPU session fails with `0x80000406` and `vla-cli` falls back to
the CPU. To sign the skels with a certificate of your own instead, or to undo
these steps, see [backend/hexagon-windows.md](backend/hexagon-windows.md#npu-prerequisites).
Test-signing and a trusted test root lower the machine's security; do this on a
development machine.

Building from source is covered in [backend/hexagon-windows.md](backend/hexagon-windows.md).
The Docker image is covered in [DOCKER.md](DOCKER.md).
