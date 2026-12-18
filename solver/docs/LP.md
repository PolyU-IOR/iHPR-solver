# LP files in iHPR

Build from the [repository instructions](BUILD.md). The executable
`cconv/gpu/solve_gpu_lp` links the LP engine into the same process as iHPR.
The [C API](../include/ihpr/solver.h) and explicit general modes use the general solver.

| Mode | File behavior |
|---|---|
| `gpu-auto-lp` | Use HPR-LP for eligible continuous LP input. Pass other files to the existing general reader and policy with the remaining time. |
| `gpu-lp` | Require LP eligibility. Unsupported input returns exit code 3. |
| `gpu-lp-extended` | Require LP eligibility and return the full [signed price expansion](EXTENDED.md). |
| `gpu` and the existing explicit modes | Use the original iHPR route and its numerical checks. |

## Example

Run from `solver/` on one allocated device with the library paths configured.
Use a fresh destination. The solver refuses to overwrite an existing point.

```sh
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
model=tests/fixtures/mps/lp.mps.txt
cconv/gpu/solve_gpu_lp --device
timeout --signal=KILL 1000s cconv/gpu/ihpr gpu-auto-lp "$model" 1e-6 1000 2147483647 point.sol
cconv/gpu/replay "$model" point.sol 1e-6
```

Check the receipt even when the program exits with status zero. A time or
iteration limit can still produce an iterate. For the LP example expect a
native optimum of 2 and a successful replay. The LP point stores two
little-endian 64-bit counts `n,m` followed by FP64 vectors `x[n], y[m], z[n]`
in input order. See the [point format](../README.md#model-support) for general QP/QCQP.

### Input contract

Use an immutable, uncompressed continuous minimization MPS file with section
headers in column one. A format guard checks cards before any LP parsing.
It declines quadratic tags including zero-valued quadratic sections,
integer markers, unsupported bounds, unsupported senses and ambiguous cards.
The general reader still decides whether a declined file is supported. The
fast scanner proves eligibility on regular short records and falls back
to a complete scalar inspection for other layouts. It does not establish
convexity or validate numeric data.

## C++ file interface

Use the [common file interface](API.md) for all families or include
[ihpr/file.hpp](../include/ihpr/file.hpp) for native LP details. Use C++17 and the flags and library
order in [lp.mk](../mk/lp.mk). In particular, use
`_GLIBCXX_USE_CXX11_ABI=0` for the LP adapter, and link `libcclp.a`,
`libccgpu.a`, `hpr_lp/build/ihpr/lib/libhprlp.a` and the listed dependencies.

```cpp
#include <ihpr/file.hpp>

HPRQPStatus solve_one(const char *input, const char *destination) {
    CCGPUSettings settings{1e-6, 1000., 2147483647, 1};
    ihpr::FileSolution result(input, settings, true);
    if (!result.certificate.multiplier && !result.certificate.direction &&
        (result.code != HPRQP_STATUS_OPTIMAL || !result.recovered())) return result.code;
    return result.save(destination);
}
```

The boolean permits general fallback. A fourth argument accepts native
`HPRLP_parameters`. The file settings supply tolerance, wall budget and
iteration limit, with logical device zero inside the allocation.
`FileSolution` is single-use and noncopyable. If `fallback` is null,
`lp` contains the native result. Otherwise inspect the reason and `general`.
The object frees the three LP host vectors or closes the general GPU handle.
Copy data needed after destruction and handle exceptions from invalid
settings, allocation and runtime errors.

## Timing and verification

The LP route prints `CC_NATIVE_RECEIPT`. Its `native_checked` flag reflects
the public lifted decision and available vectors. `checked` stays zero in
this receipt. A separate verifier evaluates the point. General fallback prints the general
`CC_RECEIPT` with dispatch metadata. `reported_s` is the native
`HPRLP_time.total_time`. Include `external_additions_s` for mandatory work
outside that clock. Report wall time separately.

The working residuals schedule checks and guide restarts. Only a recovered
point passing the original test below can finish the LP as optimal. A rejected
ordinary pair continues from the current iterate with the remaining budget.
Recovery that consumes its basis or uses a single-use worker runs after
iteration cleanup. A failed terminal check returns a failure or follows the
existing repair path. The [shared solve clock](../README.md#measure-time)
starts after the original upload and separately charges measured pre-upload work once.
The native LP fields and supplementary launch-inclusive interval retain their historical boundaries.
Use `result.code` to distinguish a verified side-specific proof, an optimum and a failed recovery.
The last can expose candidate vectors for diagnostics. Never infer success from their presence.

The interval-only specialization of the [MPS test](METHODS.md#relative-stopping-rule)
sets Q to zero. Take the maximum row violation over one plus the larger of
the largest absolute activity and finite endpoint. Scale maximum stationarity
by one plus the larger infinity norm of the cost and adjoint vectors. Divide
the absolute gap by one plus the larger absolute objective, omitting the
common offset. The three ratios must each be at most the tolerance.
Both displayed objectives include the constant once. Prices must have finite
support and each variable must belong to its original box. The legacy LP
working table and base two-norm diagnostics remain separate from this test.
The batched API grades each active column using the shared original matrix
and its own bounds and cost. It retains each accepted column until collection.

The GPU obtains these maxima during original-model postsolve. Missing
summaries require a fresh original check. When a price audit detects
cancellation, integer bins recompute the products on exactly the requested
output, with no low terms for FP64. The LP engine keeps its own status.
A recovered numerical candidate can meet the lifted tolerance and still
fail the engine's two-norm check. Inspect `base_status`, `base_kkt` and
`check_lp`'s `rd` in such cases. A small lifted score cannot guarantee
small absolute stationarity. Use the complete extended output if the
lost digits in dual prices matter.


## Direct C++ integration

Add the public include directory to the C++17 search path. Include
`<ihpr/lp.h>` for models, options, solves and the shared-matrix batch API.
`<ihpr/file.hpp>` exposes the owning file result and extended price terms.
Use the same standard library ABI as the LP library. The [old include
paths](COMPATIBILITY.md) remain available for existing clients.

The [32-bit and 64-bit adapters](../src/lp/presolve/) share the checked-in
GPU preprocessor. Column and row identifiers stay 32-bit. An original-model
certificate can finish a solve before reduction. Otherwise postsolve retains
the original handle and offset width. The [ownership guide](OWNERSHIP.md)
shows where the reduced point is checked.

See the [BQP byte format](lp/bqp-format.md), [LP test guide](lp/CONTRIBUTING.md),
[LP license](lp/LICENSE), [dependencies](../third_party/README.md),
[sparse backends](../src/lp/hpr/backends/README.md) and
[sieving](../src/lp/hpr/sieving/README.md).
