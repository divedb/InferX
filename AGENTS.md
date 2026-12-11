# InferX build notes

C++23/CUDA LLM inference engine. Requires nvcc + CUDA toolkit for the engine
(`INFERX_ENGINE_ENABLED` is OFF without it and nothing builds).

## Toolchain (all user-local, no sudo on this machine)

- cmake 3.28.3: extracted Ubuntu debs at `~/.local/opt/cmake-sys`
  (`~/.local/bin/cmake` wrapper sets `LD_LIBRARY_PATH`; ninja calls the real
  binary, so export `LD_LIBRARY_PATH` for builds too)
- ninja 1.12.1: `~/.local/bin/ninja`
- CUDA 12.8: `~/.local/cuda-12.8` (runfile `--toolkit --toolkitpath`)
- Rust: rustup stable at `~/.cargo` (tokenizers-cpp needs `cargo`, builds
  `libtokenizers_c.a` from crates.io)
- jsoncpp: `~/.local/opt/jsoncpp-dev/usr` (project's documented fallback path)
- zlib: `~/.local/opt/syslibs/usr` (drogon needs it; pass via CMAKE_PREFIX_PATH)

## Configure / build

```sh
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$HOME/.local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.local/opt/cmake-sys/usr/lib/x86_64-linux-gnu:$HOME/.local/opt/jsoncpp-dev/usr/lib/x86_64-linux-gnu
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$HOME/.local/cuda-12.8/bin/nvcc \
  -DCUDAToolkit_ROOT=$HOME/.local/cuda-12.8 \
  -DCMAKE_PREFIX_PATH="$HOME/.local/opt/syslibs/usr;$HOME/.local/opt/jsoncpp-dev/usr"
ninja -C build
```

GPU tests need `LD_LIBRARY_PATH=/usr/lib/wsl/lib` (handled by
`inferx_add_test(GPU)` automatically). RTX 4080 → sm_89 (project default).

## Submodules

Pinned SHAs were fetched with `git fetch --depth 1 origin <sha>` + checkout
(shallow `--depth 1` submodule clones land on branch tips, not the pins).
`third_party/flashinfer` pin `0104536` is not fetchable via git protocol —
restored from `codeload.github.com/.../tar.gz/<sha>`; its nested deps
(cutlass `b46b16d`, cccl `16bd510`, spdlog `c3aed4b`; nixl unused) vendored
the same way under `3rdparty/`. `third_party/drogon/trantor` pinned at
`78e480f`.
