    options.stop_tol = s.tol;
    options.time_limit = s.seconds;
    options.max_iter = s.max_iterations;
    options.device_number = 0;
    options.specified_parameter_mask |=
        HPRLP_PARAM_DEVICE | HPRLP_PARAM_TIME_LIMIT | HPRLP_PARAM_STOP_TOL | HPRLP_PARAM_MAX_ITER;
    n = model->n;
    m = model->m;
    nnz = model->A->numElements;
    const auto tick = Clock::now();
    // Exclude the LP file read from dispatch time. Keep format checks charged.
    dispatch_s = std::chrono::duration<double>(tick - start).count() - load_s;
    ihpr_time::Phases timing;
    ihpr_time::Scope scope(timing,&certificate);
    if(auto c=ihpr_console::active){
        c->family="LP";c->algorithm="HPR";c->original={(long long)m,(long long)n,(long long)nnz};
        c->clock=&timing;c->before=tick;c->dispatch=dispatch_s;c->lp_driver=true;
    }
    lp = hprlp_solve_with_audit(model.get(), &options, &prices, &lifted);
