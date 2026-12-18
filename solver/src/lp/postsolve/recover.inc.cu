    HPRLP_solution_summary final_summary = checkpoint.summary;
    if (presolve_ok) {
        if (!checkpoint.original_ready &&
            ((result.x && result.y && result.z) || (hprlp_face_hook && hprlp_face_hook->x))) {
            auto fail_recovery = [&result] {
                release_host_point(result);
                std::strncpy(result.status, "POSTSOLVE_FAILED", sizeof(result.status) - 1);
                result.status[sizeof(result.status) - 1] = '\0';
            };
            if (use_gpu_presolver) {
#ifdef HPRLP_HAS_GPU_PRESOLVER
                bool recovered=false;
                if(gpu_run) {
                    hprlp::row_sparsify::Validation validation;
                    recovered=gpu_postsolve_and_validate_device_kkt(&result,model,presolver_handle,&effective,&validation);
                    if(recovered) final_summary=validation.summary;
                } else {
                    recovered=apply_embedded_gpu_postsolve(&result,presolver_handle,model->m,model->n);
                    if (recovered) final_summary=hprlp::row_sparsify::validate_original(model,result).summary;
                }
                if (!recovered) fail_recovery();
#endif
            } else if (apply_embedded_pslp_postsolve(&result,presolver_handle,model->m,model->n)) {
                final_summary=hprlp::row_sparsify::validate_original(model,result).summary;
            } else {
                fail_recovery();
            }
        }
        if (use_gpu_presolver) {
#ifdef HPRLP_HAS_GPU_PRESOLVER
            free_embedded_gpu_presolver(presolver_handle);
#endif
        } else {
            free_embedded_pslp_presolver(presolver_handle);
        }
        presolver_handle = nullptr;
        if (reduced_model.A) {
            free_lp_info_cpu(&reduced_model);
        }
    }
