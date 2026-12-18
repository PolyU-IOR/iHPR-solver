// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Time and select the compatible compressed-column backend pair.

void autotune_sieved_compressed_backends(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration) {
    constexpr int short_probe_iterations = 3;
    constexpr int finalist_probe_iterations = 8;
    constexpr double minimum_improvement = 0.05;
    constexpr double early_abort_ratio = 1.50;
    const auto total_started = std::chrono::steady_clock::now();

    const std::size_t x_bytes =
        static_cast<std::size_t>(state->base_count) * sizeof(HPRLP_FLOAT);
    const std::size_t y_bytes =
        static_cast<std::size_t>(workspace->m) * sizeof(HPRLP_FLOAT);
    HPRLP_FLOAT *saved_x = nullptr;
    HPRLP_FLOAT *saved_x_hat = nullptr;
    HPRLP_FLOAT *saved_y = nullptr;
    allocate_device(&saved_x, state->base_count);
    allocate_device(&saved_x_hat, state->base_count);
    allocate_device(&saved_y, workspace->m);
    CUDA_CHECK(cudaMemcpyAsync(
        saved_x, state->x, x_bytes, cudaMemcpyDeviceToDevice,
        workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        saved_x_hat, state->x_hat, x_bytes, cudaMemcpyDeviceToDevice,
        workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        saved_y, workspace->y, y_bytes, cudaMemcpyDeviceToDevice,
        workspace->stream));

    auto restore_vectors = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(
            state->x, saved_x, x_bytes, cudaMemcpyDeviceToDevice,
            workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            state->x_hat, saved_x_hat, x_bytes,
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            workspace->y, saved_y, y_bytes, cudaMemcpyDeviceToDevice,
            workspace->stream));
    };
    const bool nonempty_cusparse_available =
        state->use_nonempty_cusparse_y;
    auto configure = [&](bool fused_x, bool fused_y) {
        state->use_fused_x = fused_x;
        state->use_fused_y = fused_y;
        state->use_nonempty_cusparse_y =
            nonempty_cusparse_available && !fused_y;
    };

    struct Candidate {
        bool fused_x = false;
        bool fused_y = false;
        double short_ms = std::numeric_limits<double>::infinity();
        double final_ms = std::numeric_limits<double>::infinity();
        bool finalist = false;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(4);
    auto add_candidate = [&](bool fused_x, bool fused_y) {
        for (const Candidate &candidate : candidates) {
            if (candidate.fused_x == fused_x &&
                candidate.fused_y == fused_y) {
                return;
            }
        }
        candidates.push_back(Candidate{fused_x, fused_y});
    };
    const bool incumbent_fused_x = state->use_fused_x;
    const bool incumbent_fused_y = state->use_fused_y;
    add_candidate(incumbent_fused_x, incumbent_fused_y);
    add_candidate(false, false);
    add_candidate(true, false);
    add_candidate(false, true);
    add_candidate(true, true);

    cudaEvent_t event_start = nullptr;
    cudaEvent_t event_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&event_start));
    CUDA_CHECK(cudaEventCreate(&event_stop));
    auto time_candidate = [&](Candidate &candidate, int probe_iterations) {
        restore_vectors();
        configure(candidate.fused_x, candidate.fused_y);
        enqueue_sieved_production_iteration_body(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        restore_vectors();
        CUDA_CHECK(cudaEventRecord(event_start, workspace->stream));
        for (int probe = 0; probe < probe_iterations; ++probe) {
            enqueue_sieved_production_iteration_body(workspace, state);
        }
        CUDA_CHECK(cudaEventRecord(event_stop, workspace->stream));
        CUDA_CHECK(cudaEventSynchronize(event_stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, event_start, event_stop));
        return static_cast<double>(elapsed_ms) / probe_iterations;
    };

    for (Candidate &candidate : candidates) {
        candidate.short_ms =
            time_candidate(candidate, short_probe_iterations);
    }
    const double incumbent_short_ms = candidates.front().short_ms;
    int best_alternate = -1;
    for (int index = 1; index < static_cast<int>(candidates.size());
         ++index) {
        if (candidates[index].short_ms <
            (best_alternate >= 0
                ? candidates[best_alternate].short_ms
                : std::numeric_limits<double>::infinity())) {
            best_alternate = index;
        }
    }

    candidates.front().finalist = true;
    candidates.front().final_ms = time_candidate(
        candidates.front(), finalist_probe_iterations);
    if (best_alternate >= 0 &&
        candidates[best_alternate].short_ms <=
            incumbent_short_ms * early_abort_ratio) {
        candidates[best_alternate].finalist = true;
        candidates[best_alternate].final_ms = time_candidate(
            candidates[best_alternate], finalist_probe_iterations);
    }
    auto combined_time = [&](const Candidate &candidate) {
        if (!candidate.finalist || !std::isfinite(candidate.final_ms)) {
            return candidate.short_ms;
        }
        return (candidate.short_ms * short_probe_iterations +
                candidate.final_ms * finalist_probe_iterations) /
            (short_probe_iterations + finalist_probe_iterations);
    };

    const double incumbent_ms = combined_time(candidates.front());
    int selected = 0;
    double selected_ms = incumbent_ms;
    if (best_alternate >= 0 && candidates[best_alternate].finalist) {
        const double alternate_ms =
            combined_time(candidates[best_alternate]);
        if (std::isfinite(alternate_ms) && alternate_ms < selected_ms) {
            selected = best_alternate;
            selected_ms = alternate_ms;
        }
    }
    const double probe_total_ms = 1000.0 * std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    const double saved_ms = incumbent_ms - selected_ms;
    const double improvement = incumbent_ms > 0.0
        ? saved_ms / incumbent_ms : 0.0;
    const double payback_iterations = saved_ms > 0.0
        ? probe_total_ms / saved_ms
        : std::numeric_limits<double>::infinity();
    const int remaining_iterations = parameters != nullptr
        ? std::max(0, parameters->max_iter - iteration) : 0;
    if (selected != 0 &&
        (improvement < minimum_improvement ||
         payback_iterations > remaining_iterations)) {
        selected = 0;
        selected_ms = incumbent_ms;
    }

    const Candidate &choice = candidates[selected];
    configure(choice.fused_x, choice.fused_y);
    workspace->sieved_use_fused_x = choice.fused_x;
    workspace->sieved_use_fused_y = choice.fused_y;
    workspace->sieved_backend_autotune_done = true;
    state->defer_empty_rows_selected =
        state->defer_empty_rows_to_observation;
    if (choice.fused_y &&
        !state->defer_empty_rows_to_observation) {
        state->use_cusparse_empty_row_batch = false;
    }
    restore_vectors();
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

    auto backend_name = [&](const Candidate &candidate) {
        const std::string x_name = candidate.fused_x
            ? "fused" : "cusparse";
        std::string y_name;
        if (state->defer_empty_rows_to_observation) {
            y_name = !candidate.fused_y && nonempty_cusparse_available
                ? "nonempty-cusparse+defer" : "fused+defer";
        } else if (!candidate.fused_y && nonempty_cusparse_available) {
            y_name = "nonempty-cusparse";
        } else {
            y_name = candidate.fused_y ? "fused" : "cusparse";
        }
        return x_name + "/" + y_name;
    };
    std::cout << "  sieved compressed autotune: iteration=" << iteration
              << ", shape=" << workspace->m << "x"
              << state->base_count << ", nnz=" << state->A.numElements
              << ", short_probes=" << short_probe_iterations
              << ", finalist_probes=" << finalist_probe_iterations
              << ", probe_total_ms=" << std::fixed
              << std::setprecision(3) << probe_total_ms << std::endl;
    for (const Candidate &candidate : candidates) {
        std::cout << "    candidate=" << backend_name(candidate)
                  << " short_ms=" << std::fixed << std::setprecision(6)
                  << candidate.short_ms;
        if (candidate.finalist) {
            std::cout << " combined_ms=" << combined_time(candidate);
        } else {
            std::cout << " early_rejected=1";
        }
        std::cout << std::endl;
    }
    std::cout << "    selected=" << backend_name(choice)
              << " incumbent=" << backend_name(candidates.front())
              << " measured_improvement=" << std::fixed
              << std::setprecision(4) << improvement
              << " payback_iterations=" << std::setprecision(1)
              << payback_iterations
              << std::defaultfloat << std::setprecision(2)
              << std::endl;

    CUDA_CHECK(cudaEventDestroy(event_start));
    CUDA_CHECK(cudaEventDestroy(event_stop));
    CUDA_CHECK(cudaFree(saved_x));
    CUDA_CHECK(cudaFree(saved_x_hat));
    CUDA_CHECK(cudaFree(saved_y));
}
