    HPRQPStatus formulation(CCMethod method,double sigma,bool profile,int examine=0){
        ihpr_time::route("formulation");
        auto t=Clock::now();
        maps::Engine engine(gpu.problem->p,method,sigma,r.hpr,r.oracles,profile);
        r.route=engine.name();
        ihpr_console::observe("HPR",r.hpr.steps-r.hpr.corrections);
        r.hpr_s+=elapsed(t);
        auto finish=[&](HPRQPStatus rc){
            if(method!=CC_MAP_P1 && r.audit_count){
                auto started=Clock::now();
                double residuals[2];
                engine.dual_diagnostics(gpu.point,residuals);
                r.has_w=1;r.qw_qx_inf=residuals[0];r.dual_equality_inf=residuals[1];
                r.audit_s+=elapsed(started);
            }
            return rc;
        };
        size_t begin=r.hpr.steps;
        Pool history;
        auto last=examine?history.alloc<double>(1,true):nullptr;
        auto keep=examine?history.alloc<int>(1):nullptr;
        while(budget()>0 && remaining()>0){
            t=Clock::now();
            if(r.hpr.steps){
                ++r.restarts;
                if(auto c=ihpr_console::active)c->restart(r.hpr.steps-r.hpr.corrections,r.route);
            }
            // Only lengthen the epochs on a continuing automatic sweep.
            int n=examine?(r.hpr.steps-begin<128?32:r.hpr.steps-begin<4096?64:256):64;
            bool valid=engine.segment(gpu.point,std::min(budget(),n));
            r.hpr_s+=elapsed(t);
            if(!valid)return HPRQP_STATUS_INVALID_ARGUMENT;
            if(check(gpu.point))return finish(HPRQP_STATUS_OPTIMAL);
            size_t local=r.hpr.steps-begin;
#ifdef CC_DIRECT
            if(examine&&local==64&&remaining()>0&&budget()>0){
                const auto& p=gpu.problem->p;
                size_t size=p.Q.ncol+p.A.nrow-p.qc.cone_dim+p.qc.count;
                size_t n=p.Q.ncol,m=p.A.nrow;
                size_t q=p.Q.nnz;
                bool chain=!p.qc.count&&n>=4&&n<=65536&&q>=2&&q<=n&&p.A.nnz+2==2*m+n&&
                           ((m+3>=2*q&&m+4<=3*std::min(n,q+2))||(m+2==n&&q==n));
                bool epigraph=!p.qc.count&&n==m&&p.Q.nnz&&p.Q.nnz<n&&!((n-p.Q.nnz)%2)&&
                              p.Q.nnz<=65536&&p.A.nnz>=2*(n-p.Q.nnz)+p.Q.nnz;
                bool wide=!p.qc.count&&p.Q.nnz==n&&m&&4*m<=n&&m<=4096&&
                          n*m<=(1u<<27)&&16*p.A.nnz>=n*m;
                bool structured=chain||epigraph||wide;
                if(structured||affine_ball(p)||(p.qc.count&&size<(1u<<22)&&p.Q.nnz+p.A.nnz<32*size&&!use_dense(p))){
                    size_t first=r.hpr.steps;
                    if(sparse_trial(false))return HPRQP_STATUS_OPTIMAL;
                    begin+=r.hpr.steps-first;
                    if(!structured&&examine<=4096&&budget()>0&&remaining()>0)return HPRQP_STATUS_CONTINUE;
                }
            }
#endif
            if(examine&&budget()>0&&remaining()>0&&local>=512&&(local&(local-1))==0){
                forecast<<<1,1>>>(gpu.gate->out,last,settings.tol,keep,examine<=4096&&local>=4096);
                ++r.hpr.kernel_launches;
                if(local>=size_t(examine)&&(!read_control(keep)||local>=65536))
                    return HPRQP_STATUS_CONTINUE;
            }
        }
        return finish(budget()?HPRQP_STATUS_TIME_LIMIT:HPRQP_STATUS_MAX_ITER);
    }
