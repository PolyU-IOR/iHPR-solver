#pragma once
#include "../hpr/diagonal_halpern.cuh"

// With x fixed, minimize ||c-A' y-z||_T^2 / 2 plus a decreasing penalty
// on the complementarity loss. T,S are the last HPR Schur bounds. The
// last stage imposes only the price signs. Check actual support throughout.
namespace ihpr_projection {
using ihpr_motion::MatrixView;

template <bool inspect>
__global__ void columns(MatrixView at, const double *y, const double *c, const double *l,
                        const double *u, const double *t, double *grad, double *z,
                        const double *x,double mu) {
    double v = 0.;
    int j = ihpr_motion::product(at,y,v);
    if (j < 0) return;
    double raw = c[j] - v, q = ihpr_policy::price(raw,x[j],l[j],u[j],mu/t[j]);
    if (inspect) {
        z[j] = q;
        grad[j] = ihpr_policy::support(q,l[j],u[j]);
    }
    else grad[j] = t[j] * (raw - q);
}

__global__ void rows(MatrixView a, const double *grad, const double *lo, const double *hi,
                     const double *s, double *y, double *previous, double *support, double beta,
                     const double *ax, double mu) {
    double v = 0.;
    int i = ihpr_motion::product(a,grad,v);
    if (i < 0) return;
    double p = ihpr_policy::price(y[i]+s[i]*v,ax[i],lo[i],hi[i],mu*s[i]);
    y[i] = p + beta * (p - previous[i]);
    previous[i] = p;
    support[i] = ihpr_policy::support(p,lo[i],hi[i]);
}

// Save the two price vectors in obsolete weight scratch. After a
// decline, restart from the restored shadow pair before another HPR step.
template <class Observe>
bool refine(HPRLP_workspace_gpu &g, const ihpr_motion::Steps &d, int &iter, int limit,
            Observe observe) {
    auto x = d.X.mat, y = d.Y.mat;
    auto copy = [&](double *dest, const double *src, int n) {
        CUDA_CHECK(cudaMemcpyAsync(dest,src,n*sizeof(double),cudaMemcpyDeviceToDevice,g.stream));
    };
    ihpr_time::route("price_projection");
    ihpr_time::Span price(ihpr_time::Projection,0);
    copy(d.w.p,g.y_bar,g.m);
    copy(d.v.p,g.z_bar,g.n);
    constexpr double penalty[] = {1.e-3,1.e-5,1.e-7,0.};
    constexpr int stage = ihpr_policy::projection_stage;
    for (int k = 1; k<=4*stage && iter < limit; ++k) {
        int step = (k-1)%stage;
        if (!step) copy(g.y,g.y_bar,g.m);
        double mu = penalty[(k-1)/stage], beta = step/(step+3.);
        columns<false><<<x.blocks,256,0,g.stream>>>(x,g.y,g.c,g.l,g.u,d.T.p,g.x,nullptr,g.x_bar,mu);
        rows<<<y.blocks,256,0,g.stream>>>(y,g.x,g.AL,g.AU,d.S.p,g.y,g.y_bar,g.y_obj,beta,g.Ax,mu);
        ++iter;
        ++price.total.calls;
        if(auto c=ihpr_console::active)c->sample("Projection",price.total.calls);
        // Check the transition to zero penalty before support deteriorates.
        int tail=k-3*stage;
        bool early=limit>ihpr_policy::face_pair_limit && tail>0 && tail<150 && !(tail&(tail-1));
        if (!early && k!=1 && k%150 && iter<limit)continue;
        columns<true><<<x.blocks,256,0,g.stream>>>(x,g.y_bar,g.c,g.l,g.u,d.T.p,g.x,g.z_bar,g.x_bar,0.);
        CUDA_CHECK(cudaGetLastError());
        int state=observe(k);
        if(state>0)return true;
        if(state<0)break;
    }
    copy(g.y_bar,d.w.p,g.m);
    copy(g.z_bar,d.v.p,g.n);
    return false;
}
} // namespace ihpr_projection
