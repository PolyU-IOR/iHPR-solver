const gd::Model &gd::maps::view(const CCGPU *g){return g->problem->p;}
extern "C" HPRQPStatus cc_gpu_open(const char *file,CCGPU **out)try{
    if(!out)return HPRQP_STATUS_INVALID_ARGUMENT;
    *out=nullptr;
    if(!file)return HPRQP_STATUS_INVALID_ARGUMENT;
    *out=new CCGPU(file);
    return HPRQP_STATUS_OK;
}catch(const std::invalid_argument &e){if(ihpr_console::verbose())fprintf(stderr,"reader: %s\n",e.what());return HPRQP_STATUS_NOT_IMPLEMENTED;}
catch(const std::bad_alloc &){return HPRQP_STATUS_ALLOCATION_FAILED;}
catch(const std::exception &e){if(ihpr_console::verbose())fprintf(stderr,"device setup: %s\n",e.what());return HPRQP_STATUS_INVALID_ARGUMENT;}
extern "C" HPRQPStatus cc_gpu_solve(CCGPU *gpu,const CCGPUSettings *settings,CCGPUReport *r){
    CCMethod method=settings&&settings->adaptive?CC_MAP_HPR:CC_MAP_AUTO;
    return cc_gpu_solve_map(gpu,settings,method,1.,0,r);
}
extern "C" HPRQPStatus cc_gpu_solve_map(CCGPU *gpu,const CCGPUSettings *settings,
                                        CCMethod method,double sigma,int profile,CCGPUReport *r)try{
    if(gpu)gpu->available=false;
    if(r){*r={};r->code=HPRQP_STATUS_INVALID_ARGUMENT;}
    if(!r||!gpu||!settings||!(settings->tol>0)||!std::isfinite(settings->tol)||
       !(settings->seconds>0)||!std::isfinite(settings->seconds)||
       settings->max_iterations<=0||settings->adaptive<0||settings->adaptive>1||
       !(sigma>0.)||!std::isfinite(sigma))return HPRQP_STATUS_INVALID_ARGUMENT;
    if(method<CC_MAP_AUTO||method>CC_MAP_HPR)return r->code=HPRQP_STATUS_NOT_IMPLEMENTED;
    auto &m=*gpu->problem;
    r->n=m.p.Q.ncol;r->m=m.p.A.nrow;r->qc=m.p.qc.count;
    r->input_bytes=m.h2d;r->model_bytes=m.data.bytes;
    r->monitor_bytes=gpu->gate?gpu->gate->work.bytes:0;r->output_bytes=gpu->memory.bytes;
    r->load_s=gpu->load;r->setup_s=gpu->setup;
    r->upload_s=m.timing.upload_seconds();
    r->read_s=gpu->reading.seconds();
    r->context_s=gpu->context.seconds();
    r->read_overlap_s=gpu->context.overlap(gpu->reading);
    const bool reused=m.timing.point!=ihpr_time::Clock::time_point{};
    Run run{*gpu,*settings,*r};
    auto [code,finish]=run.select(method,sigma,profile);
    if(!finish)return r->code=code;
    cuda_ok(cudaDeviceSynchronize());
#include "../qp/verification/publish.inc.cu"
    m.timing.recovered();
    r->recovered_ns=ihpr_time::ns(m.timing.point);
    r->solve_s=elapsed(run.start);r->call_s=r->setup_s+r->solve_s;
    r->device_s=reused?r->solve_s:m.timing.solve_seconds();
    if(reused)r->upload_s=0.;
    if(r->solve_s>settings->seconds)code=HPRQP_STATUS_TIME_LIMIT;
    return r->code=code;
}catch(const std::bad_alloc &){return r->code=HPRQP_STATUS_ALLOCATION_FAILED;}
catch(const std::exception &e){if(ihpr_console::verbose())fprintf(stderr,"GPU solver: %s\n",e.what());return r->code=HPRQP_STATUS_INVALID_ARGUMENT;}
extern "C" HPRQPStatus cc_gpu_device_point(const CCGPU *g,const double **x,const double **y,const double **z){
    if(x)*x=nullptr;
    if(y)*y=nullptr;
    if(z)*z=nullptr;
    if(!g||!g->available||!x||!y||!z)return HPRQP_STATUS_INVALID_ARGUMENT;
    *x=g->point.x;*y=g->point.y;*z=g->point.z;
    return HPRQP_STATUS_OK;
}
extern "C" HPRQPStatus cc_gpu_save(const CCGPU *g,const char *output)try{
    if(g&&output&&*output&&ihpr_certify::found(g->certificate)&&g->certificate.tolerance>0.)
        return ihpr_certify::save(output,g->certificate)?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
    if(!g||!g->available||!output||!*output)return HPRQP_STATUS_INVALID_ARGUMENT;
    const size_t n=g->problem->p.Q.ncol,m=g->problem->p.A.nrow;
    const size_t shape[2]={n,m};
    // Cap staging at 32 MiB for large certificates. Always emit all
    // coordinates, including zero components and their sign bits.
    constexpr size_t limit=(32u<<20)/sizeof(double);
    if(2*n+m>limit){
        std::unique_ptr<double[]> buffer(new double[limit]);
        std::unique_ptr<FILE,decltype(&fclose)> f(fopen(output,"wbx"),fclose);
        if(!f)return HPRQP_STATUS_INVALID_ARGUMENT;
        auto put=[&](const double *p,size_t left){
            while(left){
                size_t k=std::min(limit,left);
                cuda_ok(cudaMemcpy(buffer.get(),p,k*sizeof(double),cudaMemcpyDeviceToHost));
                if(fwrite(buffer.get(),sizeof(double),k,f.get())!=k)return false;
                p+=k;left-=k;
            }
            return true;
        };
        bool ok=fwrite(shape,sizeof(size_t),2,f.get())==2 &&
                put(g->point.x,n)&&put(g->point.y,m)&&put(g->point.z,n);
        return fclose(f.release())||!ok?HPRQP_STATUS_INVALID_ARGUMENT:HPRQP_STATUS_OK;
    }
    std::vector<double> raw(2*n+m);
    cuda_ok(cudaMemcpy(raw.data(),g->point.x,n*sizeof(double),cudaMemcpyDeviceToHost));
    if(m)cuda_ok(cudaMemcpy(raw.data()+n,g->point.y,m*sizeof(double),cudaMemcpyDeviceToHost));
    cuda_ok(cudaMemcpy(raw.data()+m+n,g->point.z,n*sizeof(double),cudaMemcpyDeviceToHost));
    FILE *f=fopen(output,"wbx");
    if(!f)return HPRQP_STATUS_INVALID_ARGUMENT;
    bool ok=fwrite(shape,sizeof(size_t),2,f)==2 &&
            fwrite(raw.data(),sizeof(double),raw.size(),f)==raw.size();
    return fclose(f)||!ok?HPRQP_STATUS_INVALID_ARGUMENT:HPRQP_STATUS_OK;
}catch(...){return HPRQP_STATUS_INVALID_ARGUMENT;}
extern "C" void cc_gpu_close(CCGPU *gpu){delete gpu;}
