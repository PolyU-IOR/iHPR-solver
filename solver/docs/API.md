# Solve a file from C++17

```cpp
#include <ihpr/ihpr.hpp>

ihpr::Model model{"model.mps", ihpr::Family::Automatic};
ihpr::Options options;
options.log_level = 1;
options.output = "new.point";
auto result = ihpr::solve(model, options);
if (result.optimal()) {
    double objective = result.metrics.primal;
    // Use the recovered objective and independently verify the exported point.
    (void)objective;
}
```

[One example](../app/example.cpp) uses the same call for LP, QP, convex QCQP and SOCP. Supply one file per argument. The model stores a path and a reader selection. Each call opens a fresh session in this process and releases it on return. The result owns all its strings, counters and values. It retains no device pointer. A separate export is optional.

## Build and link

Use the [build settings](BUILD.md) from the solver directory. Set `CUDA_ROOT`, `CUDSS_ROOT` and `SM` for the target installation. Set a build root outside the source.

```sh
export IHPR_BUILD_ROOT=../../ihpr-build
make -j api
"$IHPR_BUILD_ROOT/cconv/gpu/example" lp.mps qp.mps qcqp.mps socp.cbf
make client IHPR_CLIENT=/absolute/path/to/main.cpp
```

The last target compiles a standalone caller with `-Iinclude` and links it as `client` beside the libraries. Use the same libstdc++ string ABI (`-D_GLIBCXX_USE_CXX11_ABI=0`) for every caller. See [the link rules](../mk/interface.mk) for library order and runtime paths. The full build uses `libihpr.a`, the LP and QP archives, and `libihpr_conic.so`. Keep the shared library beside the executable. It exports one file entry so the CBF kernels and the QP bridge have separate symbol scopes. The reduced build (`make api CUDSS_ROOT=`) uses `cconv/qp` and supports the general MPS driver. Its four-family example reports the unavailable modes. The default CLI targets have no dependency on this interface.

## Reader and mode

| Family | Input | Empty mode in a full build | Explicit selection |
|---|---|---|---|
| `Automatic` | .mps or .cbf | `gpu-auto-lp` or `hpr` | Use the requested mode's reader |
| `LP` | MPS | `gpu-lp` | Use `gpu-lp-extended` for extended price export |
| `QP`, `QCQP` | MPS | `gpu` | Use an existing [MPS mode](../README.md) |
| `SOCP` | CBF | `hpr` | `hpr`, `hpr-pure`, `matrix-free` |

An explicit mode overrides the default within the MPS or CBF family. The reader checks the actual data. QCQP uses the existing diagonal convex row lift. Only `gpu-auto-lp` can decline the LP format and continue with the remaining budget in the general driver. Explicit LP and extended LP stop on an unsupported input. Automatic MPS uses `gpu` in the reduced build. Explicit LP, CBF, prefix and metric requests require the full build.

`Options` defaults to tolerance 1e-6, 1000 seconds, INT_MAX iterations, display level 2, method cadence and automatic width. Use positive finite tolerance and seconds, positive steps, levels 0 through 3, interval −1 for automatic, 0 for phase endpoints or a positive stride, and width 0 for automatic or at least 24. The console uses the existing observation points. Level 0 suppresses routine output. The file API filters the auxiliary LP progress stream and restores the caller's numeric formatting on return, including error exits. Run file solves serially and avoid concurrent writes to std::cout during LP solves because the native LP output filter temporarily replaces its stream buffer. No extra device transfers are requested for a progress row.

## Read the result

- Check `call` first. `InvalidArgument`, `Unsupported` and `Failed` describe the request or driver. Inspect `message` and any native `status`. `Ok` includes limits and rejected points. `optimal()` requires successful execution, native OPTIMAL and the applicable final check.
- `mode` is the effective request. `finish` is the native route. `route` can identify a more specific LP presolve or unit screen. `fallback` records the decline reason when present. `work.attempts` is the bounded ordered trace, including rejected trials. Check `omitted_attempts` before using it as a complete trace. The interior counter follows the native work record. Conic interior corrections also count as Newton steps, so adding the two counts would overstate the work. Device-controlled restarts that are unavailable on the host use −1. Audit and confirmation counts come from the general MPS driver. Other families leave those fields at zero.
- `examined`, `passed` and `candidate` describe the native point check and candidate availability during the call. A candidate may have failed verification. `metrics` contains both displayed objectives including their common constant, relative and absolute primal and dual residuals, and the relative gap without that constant. Missing measurements are NaN.
- `timing.solve` adds device time and required pre-upload work through recovery. Read, context, overlap and initial upload remain separate. `timing.wall` spans the direct call including any export and cleanup. `recovered_ns` is a steady-clock timestamp. No external process launch time is inferred.
- Leave `output` empty to skip serialization. Otherwise supply a fresh path. Check `artifact` and the returned `output` before consuming a file. `Point` and `ExtendedPoint` can be candidates. `UnitCertificate` identifies sparse witnesses in `certificate`. A non-unit recession proof sets `direction` and exports a `Direction` file when requested. An absent file has kind `None`. A dual infeasibility witness alone does not establish primal feasibility.
- Use the existing [independent readers and acceptance rules](../README.md) on the original problem and the exported bytes. The common call does not run the external readers. [Native family interfaces](OWNERSHIP.md) remain available for access to arrays and device state.
