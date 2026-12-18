struct HPRLP_device_finite_abs_range {
    unsigned long long minimum_bits;
    unsigned long long maximum_bits;
    unsigned int flags;
};

constexpr unsigned int HPRLP_RANGE_HAS_VALUE = 1u;
constexpr unsigned int HPRLP_RANGE_HAS_NEGATIVE_INFINITY = 2u;
constexpr unsigned int HPRLP_RANGE_HAS_POSITIVE_INFINITY = 4u;
constexpr int HPRLP_RANGE_THREADS = 256;
constexpr int HPRLP_RANGE_MAX_BLOCKS = 65535;

__global__ void hprlp_finite_abs_range_kernel(
    const HPRLP_FLOAT *values,
    std::size_t count,
    HPRLP_device_finite_abs_range *result) {
    __shared__ HPRLP_FLOAT minimums[HPRLP_RANGE_THREADS];
    __shared__ HPRLP_FLOAT maximums[HPRLP_RANGE_THREADS];
    __shared__ unsigned int flags[HPRLP_RANGE_THREADS];

    HPRLP_FLOAT local_minimum = DBL_MAX;
    HPRLP_FLOAT local_maximum = 0.0;
    unsigned int local_flags = 0u;
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = first; index < count; index += stride) {
        const HPRLP_FLOAT value = values[index];
        if (isinf(value)) {
            local_flags |= signbit(value)
                ? HPRLP_RANGE_HAS_NEGATIVE_INFINITY
                : HPRLP_RANGE_HAS_POSITIVE_INFINITY;
        } else if (isfinite(value)) {
            const HPRLP_FLOAT magnitude = fabs(value);
            local_minimum = fmin(local_minimum, magnitude);
            local_maximum = fmax(local_maximum, magnitude);
            local_flags |= HPRLP_RANGE_HAS_VALUE;
        }
    }

    const int thread = threadIdx.x;
    minimums[thread] = local_minimum;
    maximums[thread] = local_maximum;
    flags[thread] = local_flags;
    __syncthreads();
    for (int offset = HPRLP_RANGE_THREADS / 2; offset > 0; offset >>= 1) {
        if (thread < offset) {
            minimums[thread] = fmin(minimums[thread], minimums[thread + offset]);
            maximums[thread] = fmax(maximums[thread], maximums[thread + offset]);
            flags[thread] |= flags[thread + offset];
        }
        __syncthreads();
    }
    if (thread == 0) {
        if ((flags[0] & HPRLP_RANGE_HAS_VALUE) != 0u) {
            atomicMin(
                &result->minimum_bits,
                static_cast<unsigned long long>(
                    __double_as_longlong(minimums[0])));
            atomicMax(
                &result->maximum_bits,
                static_cast<unsigned long long>(
                    __double_as_longlong(maximums[0])));
        }
        atomicOr(&result->flags, flags[0]);
    }
}

static unsigned long long hprlp_range_double_bits(HPRLP_FLOAT value) {
    unsigned long long bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "unexpected floating type");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static HPRLP_FLOAT hprlp_range_double_from_bits(unsigned long long bits) {
    HPRLP_FLOAT value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static void hprlp_launch_finite_abs_range(
    const HPRLP_FLOAT *values,
    std::size_t count,
    HPRLP_device_finite_abs_range *result,
    cudaStream_t stream) {
    if (values == nullptr || count == 0) return;
    const std::size_t required_blocks =
        (count + HPRLP_RANGE_THREADS - 1) / HPRLP_RANGE_THREADS;
    const int blocks = static_cast<int>(
        required_blocks < HPRLP_RANGE_MAX_BLOCKS
            ? required_blocks : HPRLP_RANGE_MAX_BLOCKS);
    hprlp_finite_abs_range_kernel<<<
        blocks, HPRLP_RANGE_THREADS, 0, stream>>>(values, count, result);
    CUDA_CHECK(cudaGetLastError());
}

static HPRLP_finite_abs_range hprlp_host_finite_abs_range(
    const HPRLP_device_finite_abs_range &device_range) {
    HPRLP_finite_abs_range range;
    range.has_value =
        (device_range.flags & HPRLP_RANGE_HAS_VALUE) != 0u;
    range.has_negative_infinity =
        (device_range.flags & HPRLP_RANGE_HAS_NEGATIVE_INFINITY) != 0u;
    range.has_positive_infinity =
        (device_range.flags & HPRLP_RANGE_HAS_POSITIVE_INFINITY) != 0u;
    if (range.has_value) {
        range.minimum = hprlp_range_double_from_bits(
            device_range.minimum_bits);
        range.maximum = hprlp_range_double_from_bits(
            device_range.maximum_bits);
    }
    return range;
}

static void print_device_numerical_ranges(
    const LP_info_gpu *model,
    cudaStream_t stream,
    const char *stage) {
    if (model == nullptr || model->A == nullptr) {
        HPRLP_numerical_ranges unavailable;
        print_numerical_ranges(unavailable, stage);
        return;
    }

    HPRLP_device_finite_abs_range initial_ranges[6];
    for (int index = 0; index < 6; ++index) {
        initial_ranges[index].minimum_bits =
            hprlp_range_double_bits(DBL_MAX);
        initial_ranges[index].maximum_bits =
            hprlp_range_double_bits(0.0);
        initial_ranges[index].flags = 0u;
    }
    HPRLP_device_finite_abs_range *device_ranges = nullptr;
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void **>(&device_ranges), sizeof(initial_ranges)));
    CUDA_CHECK(cudaMemcpyAsync(
        device_ranges, initial_ranges, sizeof(initial_ranges),
        cudaMemcpyHostToDevice, stream));

    hprlp_launch_finite_abs_range(
        model->A->value, static_cast<std::size_t>(model->A->numElements),
        device_ranges + 0, stream);
    hprlp_launch_finite_abs_range(
        model->AL, static_cast<std::size_t>(model->m),
        device_ranges + 1, stream);
    hprlp_launch_finite_abs_range(
        model->AU, static_cast<std::size_t>(model->m),
        device_ranges + 2, stream);
    hprlp_launch_finite_abs_range(
        model->l, static_cast<std::size_t>(model->n),
        device_ranges + 3, stream);
    hprlp_launch_finite_abs_range(
        model->u, static_cast<std::size_t>(model->n),
        device_ranges + 4, stream);
    hprlp_launch_finite_abs_range(
        model->c, static_cast<std::size_t>(model->n),
        device_ranges + 5, stream);

    HPRLP_device_finite_abs_range host_ranges[6];
    CUDA_CHECK(cudaMemcpyAsync(
        host_ranges, device_ranges, sizeof(host_ranges),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(device_ranges);

    HPRLP_numerical_ranges ranges;
    ranges.A = hprlp_host_finite_abs_range(host_ranges[0]);
    ranges.AL = hprlp_host_finite_abs_range(host_ranges[1]);
    ranges.AU = hprlp_host_finite_abs_range(host_ranges[2]);
    ranges.l = hprlp_host_finite_abs_range(host_ranges[3]);
    ranges.u = hprlp_host_finite_abs_range(host_ranges[4]);
    ranges.c = hprlp_host_finite_abs_range(host_ranges[5]);
    print_numerical_ranges(ranges, stage);
}

