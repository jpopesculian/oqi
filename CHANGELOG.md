# Changelog

All notable changes to oqi are recorded here. The crates are versioned
together; this project follows [Semantic Versioning](https://semver.org).

## 0.2.0

- The JavaScript package is published to npm as `@jpopesculian/oqi`, and the
  Python package to PyPI as `oqi-py`, alongside the crates.
- **Breaking** (`oqi-js`): `run`'s `statevector` is a `Float64Array`, not a
  `number[]`. Code that calls array methods such as `map` on it needs
  `Array.from` first.
- `oqi-js` runs on the `simd` backend by default, and its package is built
  with WebAssembly SIMD. The playground's CPU simulators are `simd` too.
- `prefer-gpu` falls back to `simd`, not `scalar`, when no GPU is available.
- Faster dense state vectors (`scalar` and `simd`): a controlled gate visits
  only the amplitudes its controls select, and diagonal gates (Z, S, T, RZ,
  CZ, CP, …) and anti-diagonal ones (X, Y, CX, CY, …) have their own
  kernels. Ten layers of `h`, `rz` and `cx` on 20 qubits in WebAssembly take
  under half their previous time.
- The crates build with Rust 1.90, their declared `rust-version`;
  `oqi-classical` 0.1.0 needed a newer compiler.

## 0.1.0

The first release.

- **Compiler** (`oqi-compile`): OpenQASM 3.0, including OpenPulse calibrations,
  checked against the specification and the reference grammar, compiled to a
  register bytecode. Compiled programs save to and load from a versioned
  binary format (`OQIB`, format version 1) that is validated on loading.
  `durationof` and `stretch` resolve at compile time from a timing table, or
  at run time.
- **Simulators** (`oqi-vm`): scalar, SIMD and multi-threaded state vectors in
  `f64` or `f32`; a WebGPU state vector that keeps gates, measurement and
  shot sampling on the device and spreads over as many buffers as the
  device's memory allows (up to 32 qubits); a stabilizer tableau that moves to an
  exact sum over Cliffords and, when needed, a dense state vector; and a
  matrix-product-state simulator. Shots are sampled from the final state when
  no gate depends on a measurement.
- **Extension points**: custom quantum backends, host `extern` functions and
  OpenPulse handlers.
- **`oqi`**: one crate for Rust users, with blocking helpers and a unified
  error type.
- **`oqi` command line** (`oqi-cli`): `compile`, `run` (with shots, seeds,
  inputs, timing tables and every backend) and `fmt`.
- **Bindings**: WebAssembly/JavaScript (`js/`, with TypeScript types) and Python
  (`py/`, with type stubs), with the same options and backend names as the
  command line, and a browser playground.
- **Diagnostics**: every error has a stable code (`S0001`, `C####`, `R####`)
  and renders against its source.
- **Formatter** (`oqi-format`): keeps comments, idempotent, with a compact
  mode.
