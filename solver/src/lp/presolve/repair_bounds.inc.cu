namespace {
constexpr double reduced_row_bound_tolerance = 1e-12;

__global__ void repair_reduced_row_bounds_kernel(
        int rows, double *al, double *au, int *rejected_row) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const double lower = al[row];
    const double upper = au[row];
    if (lower <= upper) return;

    const double gap = lower - upper;
    if (gap <= reduced_row_bound_tolerance) {
        const double midpoint = upper + 0.5 * gap;
        al[row] = midpoint;
        au[row] = midpoint;
        return;
    }
    // A NaN or a reversed infinite endpoint also fails the tolerance check.
    atomicCAS(rejected_row, 0, row + 1);
}
} // namespace

void hprlp_repair_reduced_row_bounds(LP_info_gpu &model) {
    if (model.m == 0) return;
    if (model.m < 0 || !model.AL || !model.AU)
        throw std::runtime_error("Cannot scale reduced GPU model: invalid row bound storage");

    int *device_rejected_row = nullptr;
    CUDA_CHECK(cudaMalloc(&device_rejected_row, sizeof(int)));
    auto release = hprlp::make_scope_exit([&] { CUDA_CHECK(cudaFree(device_rejected_row)); });
    CUDA_CHECK(cudaMemset(device_rejected_row, 0, sizeof(int)));
    constexpr int threads = 256;
    const int blocks = (model.m - 1) / threads + 1;
    repair_reduced_row_bounds_kernel<<<blocks, threads>>>(
        model.m, model.AL, model.AU, device_rejected_row);
    CUDA_CHECK(cudaGetLastError());

    int rejected_row = 0;
    CUDA_CHECK(cudaMemcpy(&rejected_row, device_rejected_row, sizeof(int), cudaMemcpyDeviceToHost));
    if (rejected_row == 0) return;

    double lower, upper;
    CUDA_CHECK(cudaMemcpy(&lower, model.AL + rejected_row - 1, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&upper, model.AU + rejected_row - 1, sizeof(double), cudaMemcpyDeviceToHost));
    const char *reason = std::isfinite(lower) && std::isfinite(upper)
        ? "conflicting bounds" : "invalid bounds";
    char message[256];
    std::snprintf(message, sizeof(message),
                  "Cannot scale reduced GPU model: row %d has %s (AL=%.17g, AU=%.17g, tolerance=%.0e)",
                  rejected_row, reason, lower, upper, reduced_row_bound_tolerance);
    throw std::runtime_error(message);
}

