    const char *model_label = use_gpu_presolver
        ? "Preprocessed (GPU-Preprocessor) Model" : "Presolved (PSLP) Model";
    if (!actual_param->print_debug_info && presolve_ok) {
        const int reduced_m = device_handoff_active
            ? reduced_device_model.m : solve_model->m;
        const int reduced_n = device_handoff_active
            ? reduced_device_model.n : solve_model->n;
        const std::int64_t reduced_nnz = device_handoff_active
            ? (reduced_device_model.A
                ? reduced_device_model.A->numElements : 0)
            : (solve_model->A ? solve_model->A->numElements : 0);
        ihpr_time::reduced(reduced_m,reduced_n,reduced_nnz);
        std::cout << model_label << ": nRow = " << reduced_m
                  << ", nCol = " << reduced_n
                  << ", nnz = " << reduced_nnz << std::endl;
    } else if (!actual_param->print_debug_info) {
        if (auto c = ihpr_console::active) {
            c->fallback = "presolve declined, using original LP";
            c->reduced = c->original;
        }
        std::cout << model_label << ": original-model fallback, nRow = "
                  << model->m << ", nCol = " << model->n
                  << ", nnz = " << (model->A ? model->A->numElements : 0)
                  << std::endl;
    }
    if (device_handoff_active) {
        std::cout << "GPU-resident presolve-to-solver handoff: active"
                  << std::endl;
        print_device_numerical_ranges(
            &reduced_device_model, nullptr, "after presolve");
    } else {
        if (use_gpu_presolver) {
            std::cout << "GPU-resident presolve-to-solver handoff: "
                      << "original-model fallback" << std::endl;
        }
        if (!gpu_run || !use_gpu_presolver) print_numerical_ranges(
            solve_model,
            presolve_ok ? "after presolve"
                        : "after presolve (original-model fallback)");
    }

