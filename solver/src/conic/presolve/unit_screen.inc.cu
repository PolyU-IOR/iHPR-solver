IHPRCertificate unit_proof(const Data &a,double tolerance){
    using ihpr_certify::Bounds;
    if(a.quadratic||!ihpr_certify::eligible(a.n,a.m,a.edges.size()))return {};
    std::vector<Bounds> b(a.size(),{-INFINITY,INFINITY});
    for(auto g:a.groups){
        int i=g.start;
        bool col=i<a.n;
        double rhs=col?0.:-a.q[i];
        if(g.kind==(col?Zero:Free))b[i]={rhs,rhs};
        if(g.kind==Positive||g.kind>=Lorentz)b[i].lo=rhs;
        if(g.kind==Negative)b[i].hi=rhs;
        if(g.kind==Rotated)b[i+1].lo=col?0.:-a.q[i+1];
    }
    auto w=ihpr_certify::screen(a.n,a.m,a.q.data(),[&](size_t j){return b[j];},
        [&](size_t i){return b[i+a.n];},
        [&](auto emit){
            for(const auto &e:a.edges)emit(e.row-a.n,e.col,e.value);
        },[&](auto &ray){
            // A coordinate ray can use a cone head. Require its
            // image to be zero on every constrained tail.
            std::vector<char> tail(a.m);
            for(auto g:a.groups)if(g.kind>=Lorentz)
                for(int j=g.start+1+(g.kind==Rotated);j<g.start+g.size;++j){
                    if(j<a.n)ray[j]=0;else tail[j-a.n]=1;
                }
            for(const auto &e:a.edges)if(tail[e.row-a.n])ray[e.col]=0;
        });
    w.tolerance=tolerance;
    return w;
}
