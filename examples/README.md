# Try iHPR on small models

Follow the [full build instructions](../BUILD.md) and keep the build environment active. Start in the repository root with one visible NVIDIA GPU. The examples use the [test fixtures](../solver/tests/fixtures/) shipped with the source. Save each point in a new directory so earlier output cannot affect a check.

```sh
cd solver
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
bin=cconv/gpu
out=$(mktemp -d)

# Linear program
"$bin/ihpr" gpu-lp tests/fixtures/mps/lp.mps.txt 1e-6 1000 2147483647 "$out/lp.point"
"$bin/check_lp" tests/fixtures/mps/lp.mps.txt "$out/lp.point"
"$bin/replay" tests/fixtures/mps/lp.mps.txt "$out/lp.point" 1e-6

# Quadratic program
"$bin/ihpr" tests/fixtures/mps/nullspace.mps "$out/qp.point"
"$bin/replay" tests/fixtures/mps/nullspace.mps "$out/qp.point" 1e-6

# Quadratically constrained quadratic program
"$bin/ihpr" tests/fixtures/mps/ball.mps "$out/ball.point"
"$bin/replay" tests/fixtures/mps/ball.mps "$out/ball.point" 1e-6

# Second-order cone program
"$bin/ihpr" tests/fixtures/cbf/variable.cbf "$out/cone.point"
"$bin/check_cone" tests/fixtures/cbf/variable.cbf "$out/cone.point" 1e-6
```

Check the [status and replay output](../solver/README.md#check-the-result). The objective for `ball.mps` is −2. The objective for `variable.cbf` is 9. Expect `OPTIMAL` and a passing replay, including finite support for the CBF solution. An exit code of zero alone can also indicate a limit.

For embedded use, see the [four-family C++ example](../solver/app/example.cpp) and [API guide](../solver/docs/API.md).
