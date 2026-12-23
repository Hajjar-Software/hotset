# Installation

Continuous integration builds and tests hotset on Linux and Windows
(x86-64) and macOS (ARM64). Building from source needs Rust 1.87 or newer.

## Command-line tool

Every [release](https://github.com/Hajjar-Software/hotset/releases) attaches
prebuilt `hotset` binaries for Linux (x86-64 and ARM64, statically
linked), macOS (ARM64 and x86-64) and Windows (x86-64). Download the
archive for your platform and put `hotset` on your `PATH`, or let
[cargo-binstall](https://github.com/cargo-bins/cargo-binstall) do it:

```sh
cargo binstall hotset
```

To build from source instead:

```sh
cargo install hotset
```

Either way you get `hotset` with every command except `capture`. To record
routing traces with llama.cpp, enable the `capture` feature. It compiles
llama.cpp from source and needs CMake, a C++ compiler and libclang (set
`LIBCLANG_PATH` if bindgen does not find it). Build with the host's CPU
features, or llama.cpp runs without AVX:

```sh
RUSTFLAGS="-C target-cpu=native" cargo install hotset --features capture
```

Traces recorded by other tools can be imported without this feature; see
[Recording routing traces](guide/traces.md).

### Verifying a download

Releases from 0.5.0 on also attach `SHA256SUMS`, a CycloneDX SBOM per
archive (`hotset-<target>.cdx.json`, `hotset-llama-<target>.cdx.json`)
and build provenance attestations that tie each file to the release
workflow run. In the download directory:

```sh
sha256sum -c SHA256SUMS --ignore-missing
gh attestation verify hotset-x86_64-unknown-linux-musl.tar.gz --repo Hajjar-Software/hotset
```

If the release also has `SHA256SUMS.minisig`, check the checksums'
signature with [minisign](https://jedisct1.github.io/minisign/):

```sh
minisign -Vm SHA256SUMS -P RWSK4PZkA62Xj8dP53E4CsXXxwyphX+8Yp+caAsvIKHrZyfNzgW+l2Pp
```

## Python

```sh
pip install hotset
```

Wheels cover CPython 3.9 and newer on Linux, macOS and Windows. Without a
matching wheel, pip builds from source and needs a Rust toolchain. See
[Python](python.md).

## llama.cpp integration

`hotset-generate` runs a model through llama.cpp with experts served by
hotset, `hotset-speculate` does the same with speculative decoding, and
`hotset-server` serves it over llama-server's HTTP API.

Releases from 0.5.0 on attach the three tools prebuilt for the CPU,
built against llama.cpp b12992 with the hotset C library linked in:
`hotset-llama-x86_64-unknown-linux-gnu.tar.gz` (glibc 2.38 or newer) and
`hotset-llama-x86_64-pc-windows-msvc.zip`. They need a CPU with AVX2.
The archives carry the licenses of llama.cpp and the code it bundles.

For a GPU, another platform or another llama.cpp, build them with CMake
against a llama.cpp checkout (tested at b12992, commit `a274a39`) and the
hotset C library:

```sh
git clone https://github.com/Hajjar-Software/hotset
cd hotset
cargo build --release -p hotset-capi
cmake -S integrations/llama.cpp -B build -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DHOTSET_CAPI=$PWD/target/release/libhotset_capi.so
cmake --build build --config Release --target hotset-generate hotset-speculate
```

- **Windows:** pass `target/release/hotset_capi.dll.lib` and put
  `hotset_capi.dll` next to `hotset-generate.exe`.
- **macOS:** pass `target/release/libhotset_capi.dylib`.
- **CUDA:** add `-DGGML_CUDA=ON`; with Visual Studio also pass
  `-T cuda=<toolkit path>` and `-DCUDAToolkit_ROOT=<toolkit path>`.
- **Older llama.cpp:** `hotset-speculate` needs llama-common's
  speculative API from b12992; configure stops against an older
  checkout (such as `d8123504`) and asks for `-DHOTSET_SPECULATE=OFF`,
  which builds only `hotset-generate`. A build directory configured by hotset 0.3 or
  earlier keeps the old default (OFF); pass `-DHOTSET_SPECULATE=ON` or
  use a fresh one.
- **Server:** `-DHOTSET_SERVER=ON` adds the `hotset-server` target. It
  builds llama.cpp's server from the same checkout, which downloads its
  prebuilt web chat during the build (`-DLLAMA_USE_PREBUILT_UI=OFF`
  leaves the chat page out). The `llama-server` target of that build
  directory no longer links; build stock llama-server in another one.

## From source

```sh
git clone https://github.com/Hajjar-Software/hotset
cd hotset
cargo build --release
cargo test --workspace
```

The repository pins its toolchain in `rust-toolchain.toml`. The candle
example and the Python bindings are separate crates:

```sh
cargo build --release --manifest-path examples/candle/Cargo.toml
pip install ./bindings/python
```
