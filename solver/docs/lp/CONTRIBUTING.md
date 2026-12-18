# Contributing to the embedded LP library

Start with the [source map](../OWNERSHIP.md) and [build guide](../../../BUILD.md).
Use canonical headers, keep license notices and preserve the public model and
result layouts. Build both sparse-offset variants whenever their common API
changes. Avoid independent compilation of included CUDA fragments.

| Area | Checks |
|---|---|
| Dispatch and file reading | Host format tests, LP smoke test, general smoke test |
| Restart, scaling and support | Host policies and the matching device tests |
| Presolve and recovery | 32- and 64-bit adapter tests, full-model checks and replay |
| CUDA storage | Failure paths, lifetime, synchronization and incremental rebuild |
| Structural methods | Positive and negative inputs, validation of original variables and fallback |
| Documentation | Local links, command paths and whitespace |

Run the [offline tests](../../../BUILD.md) before allocating a device. Execute GPU
checks sequentially on one authorized device. A test that cannot initialize a
device is a skip. Report it separately. Keep native status, independently
recomputed residuals and timing scope distinct. Document prerequisites for
reproducing any performance comparison.

Contributions to HPR-LP are covered by its [license](LICENSE). Preserve
third-party attribution and keep the [integration notes](../../third_party/README.md)
current when changing a bundled dependency.
