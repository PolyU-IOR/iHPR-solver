// Opt-in diagnostics, never used to alter normal CR arithmetic.
std::uint64_t cr_device_fingerprint(const HPRLP_FLOAT *values, int count) {
    std::array<HPRLP_FLOAT, 4096> chunk{};
    std::uint64_t hash = hprlp::cr::fnv_seed;
    for (std::size_t start = 0; start < static_cast<std::size_t>(count); start += chunk.size()) {
        const std::size_t n = std::min(chunk.size(), static_cast<std::size_t>(count) - start);
        CUDA_CHECK(cudaMemcpy(chunk.data(), values + start, n * sizeof(HPRLP_FLOAT),
                              cudaMemcpyDeviceToHost));
        hash = hprlp::cr::fingerprint_bytes(chunk.data(), n * sizeof(HPRLP_FLOAT), hash);
    }
    return hash;
}

bool cr_device_vectors_equal(const HPRLP_FLOAT *a, const HPRLP_FLOAT *b, int count) {
    std::array<HPRLP_FLOAT, 4096> left{}, right{};
    for (std::size_t start = 0; start < static_cast<std::size_t>(count); start += left.size()) {
        const auto n = std::min(left.size(), static_cast<std::size_t>(count) - start);
        CUDA_CHECK(cudaMemcpy(left.data(), a + start, n * sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(right.data(), b + start, n * sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToHost));
        if (std::memcmp(left.data(), right.data(), n * sizeof(HPRLP_FLOAT)) != 0) return false;
    }
    return true;
}

void verify_cr_log_scales(const LP_info_gpu *lp, const HPRLP_FLOAT *a_logs,
                          const HPRLP_FLOAT *at_logs,
                          const HPRLP_FLOAT *actual_rows, const HPRLP_FLOAT *actual_cols) {
    CrOptionalBuffer<HPRLP_FLOAT> row_ref, col_ref;
    if (!row_ref.allocate(lp->m) || !col_ref.allocate(lp->n)) {
        std::printf("CR_EXACT_EQUIVALENCE=SKIP_optional_allocation\n");
        return;
    }
    if (lp->m > 0) CUDA_CHECK(cudaMemset(row_ref.data, 0, lp->m * sizeof(HPRLP_FLOAT)));
    if (lp->n > 0) CUDA_CHECK(cudaMemset(col_ref.data, 0, lp->n * sizeof(HPRLP_FLOAT)));
    for (int i = 0; i < 20; ++i) {
        if (lp->m > 0) {
            launch_cr_reference_update(lp->A, a_logs, col_ref.data, row_ref.data);
            CUDA_CHECK(cudaGetLastError());
        }
        if (lp->n > 0) {
            launch_cr_reference_update(lp->AT, at_logs, row_ref.data, col_ref.data);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    const bool row_equal = cr_device_vectors_equal(row_ref.data, actual_rows, lp->m);
    const bool col_equal = cr_device_vectors_equal(col_ref.data, actual_cols, lp->n);
    std::printf("CR_EXACT_EQUIVALENCE=%s\n", row_equal && col_equal ? "PASS" : "FAIL");
    std::fflush(stdout);
    if (!row_equal || !col_equal) {
        throw std::runtime_error("CR ordered scaling verification failed before matrix application");
    }
}

void print_cr_schedule(const char *side, const CrDegreePlan &group,
                       const CrExtremePlan &extreme) {
    std::printf("CR_DEGREE_GROUP_%s_SELECTED=%s\n", side, group.selected ? "yes" : "no");
    std::printf("CR_DEGREE_GROUP_%s_FINE_SELECTED=%s\n", side, group.fine_selected ? "yes" : "no");
    std::printf("CR_DEGREE_GROUP_%s_ORIGINAL_ACTIVE=%.9f\n", side, group.original_active);
    std::printf("CR_DEGREE_GROUP_%s_PREDICTED_SPEEDUP=%.9f\n", side, group.predicted_speedup);
    std::printf("CR_DEGREE_GROUP_%s_SERIAL_PROBE_GPU_MS=%.9f\n", side, group.baseline_ms);
    std::printf("CR_DEGREE_GROUP_%s_GROUPED_PROBE_GPU_MS=%.9f\n", side, group.coarse_ms);
    std::printf("CR_DEGREE_GROUP_%s_FINE_PROBE_GPU_MS=%.9f\n", side, group.fine_ms);
    std::printf("CR_EXTREME_%s_SCREENED_ROWS=%u\n", side, extreme.screened_rows);
    std::printf("CR_EXTREME_%s_SCREENED_EDGES=%llu\n", side, extreme.screened_edges);
    std::printf("CR_EXTREME_%s_LOW_AVERAGE_SUPPRESSED=%s\n", side,
                extreme.low_average_suppressed ? "yes" : "no");
    std::printf("CR_EXTREME_%s_ROWS=%d\n", side, extreme.count);
    std::printf("CR_EXTREME_%s_EDGES=%d\n", side, extreme.edges);
}
