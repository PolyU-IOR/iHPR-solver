// Host-only boundary checks for the reduced-model diagonal-iteration policy.
#include "../../src/lp/structured/common/policy.cuh"
#include "../../src/lp/verification/price_audit.h"
#include <iostream>
#include <limits>

using ihpr_policy::MotionProfile;

int main() {
    static_assert(ihpr_policy::amplified(true, 10, 11, 2048., 2.));
    static_assert(!ihpr_policy::amplified(true, 10, 11, 2047., 2.));
    static_assert(!ihpr_policy::amplified(true, 11, 11, 2049., 2.));
    static_assert(!ihpr_policy::amplified(false, 10, 11, 2049., 2.));
    static_assert(!ihpr_policy::optimal_output(.0300415679,9.3e-7,1.e-6));
    static_assert(ihpr_policy::optimal_output(1.e-6,0.,1.e-6));
    static_assert(!ihpr_policy::optimal_output(1.00001e-6,0.,1.e-6));
    static_assert(ihpr_policy::optimal_output(9.e-7,9.e-7,1.e-6));
    static_assert(ihpr_policy::projection_limit(118200,120000)==120000);
    static_assert(ihpr_policy::projection_limit(118200,1000000)==120600);
    constexpr MotionProfile square{4096, 4096, 8192, 1., 1., 10., 12., 0.};
    static_assert(square.eligible() && square.primal_scale() == 1.);
    constexpr MotionProfile tall{7000, 4096, 16384, 1., 1., 100., 6., 0.};
    static_assert(tall.eligible() && tall.primal_scale() == .125);
    constexpr MotionProfile wide{4096, 7000, 35000, 1., 1., 10., 20000., 1.};
    static_assert(wide.eligible() && wide.primal_scale() == 64.);

    int tests = 0, errors = 0;
    auto check = [&](bool ok, const char *name) {
        ++tests;
        if (ok) return;
        ++errors;
        std::cerr << "Unexpected diagonal policy for " << name << '\n';
    };
    check(!ihpr_policy::optimal_output(std::numeric_limits<double>::quiet_NaN(),0.,1.e-6), "nonfinite KKT");
    {
        int ptr[]={0,1,2}, col[]={0,0};
        double v[]={-0x1p100,3.}, y[]={1.,1.}, lo[]={0.,0.}, hi[]={INFINITY,INFINITY};
        double x=0., z=0x1p100, c=0.;
        struct Matrix { int *rowPtr,*colIndex; double *value; } A{ptr,col,v};
        struct Model { int n,m; Matrix *A; double *c,*l,*u,*AL,*AU; double obj_constant=0.; } a{1,2,&A,&c,lo,hi,lo,hi};
        struct Point { double *x,*y,*z; } r{&x,y,&z};
        auto audit=[&]{ return ihpr_price::check(a,r,1.e-6); };
        auto got=audit();
        check(got.valid && got.fp64_rd==3. && got.expanded_rd==0. && got.tail.size()==1 &&
              got.tail[0].value==-3. && got.tail[0].column==0 && z==0x1p100, "lost price bits");
        std::swap(v[0],v[1]);
        check(audit().fp64_rd==3.,"changed order");
        x=1.;
        check(audit().tail.empty() && audit().expanded_rd==3.,"no interior correction");
        x=z=0.; v[1]=0.;
        check(audit().tail.empty(),"prevent invalid expanded price");
        v[0]=0.; z=-1.;
        check(!audit().valid,"raw domain violation");
        v[0]=2.; hi[0]=3.; c=-1.; y[0]=0.; z=0.;
        auto b=audit();
        check(b.valid && b.lower_bound<=-1.5 && b.lower_bound>-1.500001,"outward row bound");
        hi[0]=INFINITY;
        check(std::isnan(audit().lower_bound),"unbounded support is unavailable");
        z=0.; y[0]=INFINITY;
        check(!audit().valid,"nonfinite multiplier");
        ihpr_price::Sum sum{};
        double t=1.+0x1p-27;
        check(sum.product(t,t) && sum.add(-(t*t)) && sum.value()==0x1p-54,"product residual");
        check(!sum.product(0x1p-900,0x1p-300),"reject underflow");
        ihpr_price::Sum packed{{-0x1p-111,-0x1p-109,-0x1p-106,0x1.8p-100,0x1.05c788b447p-58,
                                -0x1.1cp-46},6};
        check(packed.add(-0x1.f81049ddd0029p-4) && packed.compact() &&
              packed.n<=3,"repack sparse low bits");
    }
    using ihpr_policy::price;
    using ihpr_policy::support;
    check(price(2.,3.,1.,6.,.5)==1. && price(-2.,3.,1.,6.,.5)==-.5,"soft prices");
    check(price(-1.,3.,1.,6.,1.)==0. && price(3.,1.,1.,6.,1.)==3.,"active and interior");
    check(price(-2.,3.,1.,INFINITY,0.)==0. && price(1.,3.,-INFINITY,4.,0.)==0.,"absent bound");
    check(support(0.,-INFINITY,INFINITY)==0. && support(-1.,1.,4.)==4.,"finite support");
    check((3.-support(1.,1.,6.))*1.==2.,"interior price understates gap");
    auto p = square;
    p.rows--;
    check(!p.eligible(), "small row count");
    p = square;
    p.columns = (1 << 21) + 1;
    check(!p.eligible(), "wide workspace");
    p = square;
    p.nonzeros = 1LL << 22;
    check(p.eligible(), "nonzero limit");
    ++p.nonzeros;
    check(!p.eligible(), "excess nonzeros");
    p = square;
    p.scaled_rhs = .5;
    check(!p.eligible(), "scaled RHS threshold");
    p = square;
    p.scaled_cost = .1;
    check(!p.eligible(), "scaled cost threshold");
    p = square;
    p.original_cost = 4.;
    check(!p.eligible(), "small original cost");
    p.original_cost = std::numeric_limits<double>::quiet_NaN();
    check(!p.eligible(), "nonfinite cost");
    p = tall;
    p.offset = 1.;
    check(!p.eligible(), "offset-dominated tall model");
    p.original_cost = .1 * p.original_rhs;
    check(p.eligible(), "offset boundary");
    p = wide;
    p.original_cost = 1000. * p.original_rhs;
    check(p.primal_scale() == 1., "neutral step boundary");
    p.original_cost = 1.e6 * p.original_rhs;
    check(p.eligible() && p.primal_scale() == 16., "large cost step");
    ++p.nonzeros;
    check(!p.eligible(), "dense large cost model");
    p = wide;
    p.original_cost = 1.e9 * p.original_rhs;
    check(!p.eligible(), "extreme cost");
    p = wide;
    p.columns = 6144;
    check(p.primal_scale() == 1., "aspect ratio boundary");
    std::cout << tests << " policy checks, " << errors << " failures\n";
    return errors ? 1 : 0;
}
