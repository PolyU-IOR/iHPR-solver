static void hprlp_print_automatic_memory_policy(
        const LP_info_cpu *model,
        const HPRLP_parameters &parameters) {
    if (!parameters.auto_sieved_compression_policy || model == nullptr) {
        return;
    }
    std::cout << "Automatic sieved/compression policy: nRows="
              << model->m << " nCols=" << model->n
              << " rule=(nCols > " << HPRLP_AUTO_SIEVED_MIN_COLUMNS
              << " && nCols > "
              << HPRLP_AUTO_SIEVED_COLUMN_ROW_RATIO << " * nRows)"
              << " sieved_matrix="
              << (parameters.use_sieved_matrix ? "enabled" : "disabled")
              << " compressible_memory="
              << (parameters.use_sieved_matrix ? "disabled" : "enabled")
              << std::endl;
}


static void print_experiment_phase_timing(
    const char *name,
    const HPRLP_experiment_phase_timing &timing) {
    const auto print_stage = [](const char *stage,
                                const HPRLP_experiment_stage_timing &value) {
        const double total_ms = 1000.0 * value.seconds;
        const double mean_ms = value.calls > 0
            ? total_ms / static_cast<double>(value.calls) : 0.0;
        std::cout << "    " << stage << ": calls=" << value.calls
                  << " total_ms=" << std::fixed << std::setprecision(3)
                  << total_ms << " mean_ms=" << mean_ms << "\n";
    };
    std::cout << "  " << name << ":\n";
    print_stage("flush", timing.flush);
    print_stage("residual", timing.residual);
    print_stage("mask", timing.mask);
    print_stage("progress", timing.progress);
    print_stage("mode_maintenance", timing.mode_maintenance);
    print_stage("full_check_update", timing.full_check_update);
}

/** Select the CUDA device used by this solve. */
