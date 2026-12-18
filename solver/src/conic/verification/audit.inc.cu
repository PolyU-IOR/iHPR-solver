struct Audit {
    Model p; double *u,*v,*f;
    Summary *partial; Result *result;
    Model raw;
    bool available=false;
    double tol;
    explicit Audit(Model model,Pool& a,size_t entries,double epsilon)
        :p(model),u(a.alloc<double>(p.N)),v(a.alloc<double>(p.N)),
         f(a.alloc<double>(p.N)),partial(a.alloc<Summary>(blocks(p.ng)+p.tiles)),
         result(a.alloc<Result>(1)),raw(p),tol(epsilon){
        // Save the original coefficients before any scaling. No extra indices.
        auto preserve=[&](const double *from,size_t n){
            auto to=a.alloc<double>(n);
            if(n)cuda_ok(cudaMemcpyAsync(to,from,n*sizeof(double),cudaMemcpyDeviceToDevice));
            return to;
        };
        raw.val=preserve(p.val,entries);
        raw.q=preserve(p.q,p.N);
        raw.vs=preserve(p.vs,p.N);
        raw.compensate=true;
        raw.wide=false;
    }
    Result score(Model q){
        int n=blocks(q.ng);
        inspect<false><<<n,B>>>(q,u,v,f,partial);
        if(q.tiles)inspect<true><<<q.tiles,B>>>(q,u,v,f,partial+n);
        finish_check<<<1,B>>>(q,partial,n+q.tiles,result);
        return read_control(result);
    }
    Result eval(State s){
        residual<true>(p,s,{u,v,f});
        auto r=score(p);
        available=true;
        if(r.bad)return r;
        if(r.score>tol)return r;
        // Domains of x, y and z are prerequisites of finite support values.
        // Project the certificate, never the state used for further HPR steps.
        auto project=[&](const double *from,double *to,bool dual){
            close_domain<false><<<blocks(p.ng),B>>>(p,from,to,dual);
            if(p.tiles)close_domain<true><<<p.tiles,B>>>(p,from,to,dual);
        };
        project(u,u,false);
        residual<true>(raw,{u,v,nullptr},{nullptr,nullptr,f});
        project(s.v?v:f,v,true);
        r=score(raw);
        if(!s.v||r.bad||r.score<=tol)return r;
        project(f,v,true);
        return score(raw);
    }
    void save(const char *file,double *data)const{
        // The host cost vector is no longer needed. Reuse its N entries.
        cuda_ok(cudaMemcpy(data,u,p.N*sizeof(double),cudaMemcpyDeviceToHost));
        uint64_t shape[]={uint64_t(p.n),uint64_t(p.N-p.n)};
        FILE *out=fopen(file,"wbx");
        need(out,"cannot open output");
        bool ok=fwrite(shape,8,2,out)==2&&fwrite(data,8,p.N,out)==size_t(p.N)
                &&cudaMemcpy(data,v,p.n*sizeof(double),cudaMemcpyDeviceToHost)==cudaSuccess
                &&fwrite(data,8,p.n,out)==size_t(p.n);
        need(fclose(out)==0&&ok,"output failed");
    }
};
