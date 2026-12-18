    // Pattern buckets/segmentation and backend probes are optional. Their
    // Thrust scratch is non-evictable, so do not start them without capacity.
    // Keep all mathematical/default controls; use the portable GPU backend.
    HPRLP_parameters capacity_parameters=*param;
    std::size_t capacity_free=0,capacity_total=0;
    CUDA_CHECK(cudaMemGetInfo(&capacity_free,&capacity_total));
    const long double pattern_budget=48.0L*(static_cast<long double>(workspace.n)+workspace.m)+
        1024.0L*1024*1024;
    if(!param->CUSPARSE_spmv && pattern_budget>capacity_free) {
        capacity_parameters.CUSPARSE_spmv=true;
        param=&capacity_parameters;
        std::cout<<"GPU_CAPACITY portable_backend pattern_budget="<<pattern_budget
                 <<" free_bytes="<<capacity_free<<" arithmetic=GPU\n";
    }

    const ihpr_policy::MotionProfile profile{
        workspace.m, workspace.n, workspace.A ? workspace.A->numElements : 0, scaling_info.norm_b,
        scaling_info.norm_c,
        scaling_info.norm_b_org, scaling_info.norm_c_org, lp_info_gpu.obj_constant};
    const bool general_motion =
        !hprlp_active_face() && gpu_run && param->check_iter == ihpr_policy::check_interval &&
        !(param->fixed_sigma > 0.) && workspace.A && workspace.AT && workspace.A->rowPtr &&
        workspace.AT->rowPtr && pattern_budget < capacity_free && profile.eligible();
    if (general_motion) {
        capacity_parameters.use_sieved_matrix = false;
        capacity_parameters.CUSPARSE_spmv = true;
        param = &capacity_parameters;
    }
    // solve_time is the enclosing interval for analysis, eigenvalue
    // estimation, initialization, and the main iteration loop.
    const auto t_start_solve = time_now();
    auto epoch_start=t_start_solve;
    int projections=0, next_projection=0;
    const auto hpr_base=ihpr_time::work.task[ihpr_time::HPR].calls;
    double projection_time=0., checkpoint_time=0.;
    auto record_hpr = [&](int steps) {
        auto &h=ihpr_time::work.task[ihpr_time::HPR];
        h.calls+=steps-projections;
        if(steps>projections) h.seconds+=std::max(0.,time_since(epoch_start)-projection_time-checkpoint_time);
    };

    const auto t_start_spmv_analysis = time_now();
    analyze_spmv_pattern(&workspace, param);
    if (!param->CUSPARSE_spmv) {
        prepare_unit_operators(&workspace, &scaling_info);
    }
    cudaDeviceSynchronize();
    phase_times.analyze_time += time_since(t_start_spmv_analysis);

