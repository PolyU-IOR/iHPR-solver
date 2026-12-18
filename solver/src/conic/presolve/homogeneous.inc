bool Search::prepare(){
    int n=a.n,m=a.m;
    if(a.sense!=1||n>=1000000||m<1||m>=4096||a.quadratic||
       a.edges.size()+size_t(n)>(INT_MAX-256)/2)return false;
    bool improving=false,cone=false;
    for(auto g:a.groups){
        if(g.start>=n){if(g.kind!=Free)return false;continue;}
        if(g.kind==Positive)improving|=a.q[g.start]<0.;
        else if(g.kind==Lorentz)cone=true;
        else return false;
    }
    if(!improving||!cone)return false;
    I count_row(m),solo(m,-1),fixed(n);
    for(const auto &e:a.edges) {
        ++count_row[e.row-n];
        if(e.value!=0.)solo[e.row-n]=e.col;
    }
    for(int i=0;i<m;i++)if(count_row[i]==1&&solo[i]>=0)fixed[solo[i]]=1;
    bool forced=false;
    for(auto g:a.groups)if(g.kind==Lorentz){
        if(fixed[g.start])forced=true;
        else heads.push_back(g.start);
    }
    if(!forced||heads.empty())return false;
    // Search only on an exposed face. The normalized equality is c'd=-1.
    model.n=n; model.m=m+1;
    model.q.resize(n+m+1);
    model.q.back()=1.;
    I shifted(n);
    for(int j:heads)shifted[j]=1;
    for(auto g:a.groups) {
        if(g.start<n && fixed[g.start])
            for(int j=0;j<g.size;++j)model.groups.push_back({g.start+j,1,Zero});
        else model.groups.push_back(g);
    }
    model.groups.push_back({n+m,1,Free});
    for(const auto &e:a.edges)if(shifted[e.col])model.q[e.row]+=inset*e.value;
    a.edges.swap(model.edges);borrowed=true;
    for(int j=0;j<n;j++)if(a.q[j]!=0.){
        model.edges.emplace_back(n+m,j,a.q[j]);
        if(shifted[j])model.q.back()+=inset*a.q[j];
    }
    return true;
}
