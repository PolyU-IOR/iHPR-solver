__global__ void reset(Model p,Iterate s,Metric d,Point out,const Grade *grade,bool adapt,int steps){
    size_t i=idx();
    if(i<p.Q.ncol)s.origin.x[i]=s.current[i]=out.x[i];
    if(i<p.A.nrow)s.origin.y[i]=s.y[i]=out.y[i];
    if(!i && adapt && grade->valid){
        auto r=grade->lifted;
        if(!(r.eta_p>=0. && r.eta_d>=0. && isfinite(r.eta_p) && isfinite(r.eta_d)))return;
        double scale=sqrt((r.eta_p+1.e-14)/(r.eta_d+1.e-14));
        double proposed=project(*d.ratio*project(scale,.5,2.),1./32768,32768.);
        *d.ratio=adjusted(*d.ratio,proposed,steps);
    }
}
