# Returning a verified LP solution with extended bound prices

For an LP with severely amplified multipliers, one rounded bound price can lose significant digits of stationarity. To keep the missing terms, use the explicit LP mode and write a new point.

```sh
cconv/gpu/ihpr gpu-lp-extended model.mps 1e-6 1000 2147483647 solution.xp
cconv/gpu/replay --lp-extended model.mps solution.xp 1e-6
```

Check the final `CC_NATIVE_RECEIPT`. Success requires `native_status=OPTIMAL`, `extended_verified=true` and the complete point. The base status and KKT describe just the three ordinary FP64 arrays. Only the complete point represents the extended solution. The separate CUDA replay reports the strict and direct tests and uses its own reader and exact accumulators. It makes no claim about the original two-norm test. The internal solver records the two-norm diagnostic separately. The receipt field `checked` remains reserved for an external check.

The C++ entry is `ihpr::FileSolution s(path, settings, false, {}, ihpr::PriceFormat::Extended)` in `include/ihpr/file.hpp`. Rebuild clients against this header. Use `s.code` and `s.verification`. A returned solution consists of `s.lp.x`, `s.lp.y`, `s.lp.z` and **all** entries in `s.price_terms()`. Preserve the exact signed sums. Adding the terms into single doubles loses the correction. Use `s.save(new_path)` while the object is alive. The same API without the fifth argument retains the ordinary FP64 contract.

## File format IHPRXP01

Little-endian binary, no padding. Five unsigned 64-bit words hold zero, the eight ASCII bytes IHPRXP01, n columns, m rows and k terms. The next 2n+m doubles are x[n], y[m] and z[n]. Each of the k records is a zero-based unsigned 64-bit column and a nonzero finite binary64 addend. Columns are nondecreasing. Repeat columns sum exactly. k can be zero. Legacy readers see a dimension mismatch. No successful extended point can be silently read as a standard solution by the supplied readers.

The LP format guard applies. Unsupported input, limits, numerical failures and verified infeasibility retain their own exits. A failed candidate is never proof of optimality. A verified infeasibility certificate uses the existing certificate format. A point file alone does not encode solver status. Keep its receipt.

## Verification and cost

The LP engine first attempts its ordinary recovery, including retries. On a failed price lift with available signed terms, it can correct only columns at zero with zero support on the same active endpoint. No objective contribution is discarded. The optional mode also verifies ordinary successful LP points with zero terms. Verification recomputes Ax, Aᵀy + z − c, objective support and gap from the original unscaled model. Signed integer bins retain every supported product through cancellation. Require the exact box and price domains and the three lifted errors at or below the requested tolerance. The two-norm diagnostic can differ between the ordinary and expanded prices even when both satisfy the lifted rule. Offsets affect reported objectives only. No input identifiers enter the algorithm.

The host check requires IEEE binary64, round-to-nearest and a compiler with 128-bit integers. It supports nonempty 32-bit CSR models with up to 2²⁰ rows and columns each and 8192 tail terms. It uses 160 bytes per column of auxiliary host memory. Nonzero products of normal inputs require a sum of unbiased exponents in [−280, 231]. Unsupported arithmetic, data and allocation failures prevent approval. The check is included once in solve_time, including failed attempts. File writing and subsequent independent replay are separate. No extended result replaces a conventional benchmark pass.
