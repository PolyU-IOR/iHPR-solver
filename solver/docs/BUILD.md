# Build notes

From the solver directory, run the [quick start](../README.md#build-and-run). The build uses the same architecture for the general solver, the LP archive and both validators. The embedded LP code is compiled with its original C++ library ABI. Pass `EXTRA_LINK` only if the installation needs special driver linkage.

The validation system provided CUDA 13.3 and cuDSS 0.7.1 under a separate prefix. Its installed driver required the site's CUDA compatibility library. On that host the additional settings were

```sh
export LIBRARY_PATH="$CUDA_ROOT/compat"
export LD_LIBRARY_PATH="$CUDA_ROOT/compat:$CUDA_ROOT/lib64:$CUDSS_ROOT/lib"
make -j6 SM=90 tests \
  EXTRA_LINK="-Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker $CUDA_ROOT/compat -Xlinker --no-as-needed -Xlinker $CUDA_ROOT/compat/libcuda.so.1 -Xlinker --as-needed"
```

Keep these flags on subsequent make invocations for that installation. A system with a compatible native driver normally uses the quick start alone. CUDA 13.4 with cuDSS 1.0 remains unverified for this package. The LP sparse factorization distinguishes the two CSR signatures and uses the [cuDSS 0.7.1 ordering enumeration](https://docs.nvidia.com/cuda/cudss/0.7.1/types.html) for the earlier API.

The optional [C++ file API](API.md) builds with `make api`. Both build configurations use the same public header.

The host-only format and policy checks use `make test-host`. The linked LP host tests use `make test-lp-host`. Run the remaining checks on a single idle GPU. Build products are absent from the source archive.
