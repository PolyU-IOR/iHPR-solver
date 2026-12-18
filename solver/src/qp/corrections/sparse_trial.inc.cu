#ifdef CC_DIRECT
    bool sparse_trial(bool polar){
        ihpr_time::route("sparse_newton");
        const auto& p=gpu.problem->p;
        auto start=Clock::now();
        double before=r.audit_s;
        bool done=false;
        const char *phase=nullptr;
        try{
            Pool scratch;
            Point trial=point(scratch,p);
            done=normal_sparse(p,gpu.point,trial,remaining()*.2,budget(),r.hpr,
                               settings.tol,polar,phase,[&](){
                if(!check(trial))return false;
                copy_point(p,gpu.point,trial);
                return true;
            });
        }catch(const std::exception& e){
            cuda_ok(cudaDeviceSynchronize());
            if(ihpr_console::verbose())fprintf(stderr,"Sparse acceleration declined: %s\n",e.what());
        }
        r.hpr_s+=elapsed(start)-(r.audit_s-before);
        if(done){
            r.hpr.corrected=1;
            r.route=phase;
            return true;
        }
        r.hpr.corrected=0;
        // The trial monitor belongs to the rejected point.
        check(gpu.point);
        return false;
    }
#endif
