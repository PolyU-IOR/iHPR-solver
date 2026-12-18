#pragma once
namespace gd::reduced {
// The multipliers are positive at lower bounds. For w=E'u
// the residual is (Ku+g-z-Ev, E'u-w).
__global__ void graph_residual(Box b,int n,double *r,bool apply){
    int i=int(idx());if(i>=b.n)return;
    if(i<n)r[i]=apply?-r[i]:r[i]+b.g[i]-b.z[i];
    else if(!apply)r[i]-=b.x[i];
}
inline bool ready(int i,flow::Watch *ctl,double tol){
    return i>0&&read_control(&ctl->best)<=10*tol;
}
inline bool tight(flow::Watch *ctl,double tol){
    return read_control(&ctl->best)<=.001*tol;
}

template<class Recover>
bool polish(Work &w,Model p,DenseStep &op,Box b,Iter d,const double *E,Recover recover){
    const int n=op.n,l=b.n-n,G=blocks(b.n);
    auto r=d.r;
    double one=1.,zero=0.;
    return flow::correct(w,p,flow::Resources(n,b,d),false,r,[&](){
        ok(cublasDsymv(w.h,CUBLAS_FILL_MODE_LOWER,n,&one,b.K,n,b.x,1,&zero,r,1));
        if(l){
            op.mv(l,E,b.z+n,r,false,-1.);
            op.mv(l,E,b.x,r+n,true,1.,0.);
            ++w.ops.a_calls;++w.ops.at_calls;
        }
        graph_residual<<<G,256>>>(b,n,r,false);
        ++w.ops.q_calls;++w.ops.kernel_launches;
    },[&](bool reuse){
        if(!reuse)op.form(b,d,E);
        graph_residual<<<G,256>>>(b,n,r,true);
        ++w.ops.kernel_launches;
        op.graph(b,d,E);
    },recover);
}
}
