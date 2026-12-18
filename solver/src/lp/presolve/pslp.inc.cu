        const auto presolve_start = std::chrono::steady_clock::now();
        presolve_ok = run_embedded_pslp_presolve(
            model, actual_param, &reduced_model, &presolver_handle);
        presolve_time = static_cast<HPRLP_FLOAT>(
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - presolve_start).count());
