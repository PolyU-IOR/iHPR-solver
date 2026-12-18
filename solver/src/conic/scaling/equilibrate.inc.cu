__global__ void adjust(Model p,const double *d){
    int i=tid();if(i>=p.N)return;
    p.us[i]*=d[i];p.vs[i]/=d[i];p.q[i]*=d[i];
}
inline void equilibrate(Model p,Pool& pool){
    int N=p.N,ng=p.ng;
    bool binary=p.compensate;
    auto passes=[&](double *u,double *v){
        for(int k=0;k<6;k++){
            balance<false><<<p.grid(ng),B>>>(p,u,v);
            if(p.tiles)balance<true><<<p.tiles,B>>>(p,u,v);
            std::swap(u,v);
        }
        if(binary)binary_units<<<blocks(N),B>>>(N,u);
    };
    passes(p.us,p.vs);
    auto norms=pool.alloc<double>(2,true);
    scale_coefficients<<<p.grid(N),B>>>(p,p.us,norms);
    int mode=binary?1:0;
    Energy e(p,pool);
    if(mode)e(p,{},mode);
    scale_vectors<<<blocks(N),B>>>(p,norms,e.out,mode,binary);
    if(p.quadratic&&binary){
        auto u=pool.alloc<double>(N),v=pool.alloc<double>(N);
        unit<<<blocks(N),B>>>(N,u);
        passes(u,v);
        scale_coefficients<<<p.grid(N),B>>>(p,u,norms);
        adjust<<<blocks(N),B>>>(p,u);
    }
}
