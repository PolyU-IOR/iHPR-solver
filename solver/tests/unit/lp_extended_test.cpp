#include "../../src/lp/verification/lp_extended.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace ihpr::extended;
    using Terms=std::vector<ihpr_price::Term>;
    struct Matrix { int *rowPtr,*colIndex; double *value; int numElements; };
    struct Model { Matrix *A; int m,n; double *l,*u,*AL,*AU,*c,obj_constant; };
    struct Point { double *x,*y,*z; };
    int rows[]={0,1,2}, col[]={0,0};
    double A[]={-0x1p100,3.},L[]={0.,0.},U[]={INFINITY,INFINITY};
    double l[]={0.},u[]={INFINITY},c[]={0.},x[]={0.},y[]={1.,1.},z[]={0x1p100};
    Matrix mat{rows,col,A,2};
    Model a{&mat,2,1,l,u,L,U,c,17.};
    Point r{x,y,z};
    auto check=[&](Terms t){return verify(a,r,t,1e-6);};
    auto ok=check({{0,-2.},{0,-1.}});
    assert(ok.legacy_pass && ok.p==17 && ok.d==17 && ok.original()==0 && ok.strict()==0);
    assert(!check({}).legacy_pass && check({}).rd==3 && check({}).strict()<1e-6);
    assert(!check({{0,3.}}).legacy_pass && !check({{0,-3.000002}}).legacy_pass);
    assert(!check({{0,NAN}}).valid && !check({{0,0}}).valid);
    assert(!check({{-1,-3}}).valid && !check({{1,-3}}).valid);
    assert(!check(Terms(8193,{0,1.})).valid);
    x[0]=1e-30; assert(!check({{0,-3}}).valid); x[0]=-1e-30; assert(!check({}).valid); x[0]=0;
    y[0]=-1; assert(!check({}).valid); y[0]=1;
    L[0]=1.; assert(!check({{0,-3.}}).legacy_pass); L[0]=0;
    z[0]=-1; assert(!check({}).valid);
    z[0]=0; A[0]=0; A[1]=0;
    assert(!check({{0,-1e-9}}).valid);
    assert(check({}).legacy_pass);
    c[0]=1; assert(!check({}).legacy_pass);
    z[0]=1; assert(check({}).legacy_pass);
    // Offset cannot hide a support loss. Strict gap uses the larger objective.
    x[0]=1.01e-6; a.obj_constant=1e15;
    assert(!check({}).legacy_pass && check({}).rd==0);
    x[0]=0; l[0]=-INFINITY; u[0]=0; z[0]=-0x1p100; c[0]=0;
    A[0]=0x1p100; A[1]=-3.;
    assert(check({{0,3.}}).legacy_pass);
    col[0]=2; assert(!check({}).valid); col[0]=0;
    rows[1]=3; assert(!check({}).valid); rows[1]=1;
    A[0]=INFINITY; assert(!check({}).valid);
    Dot q;
    assert(q.add(0x1.0000000000001p62,0x1.0000000000001p62));
    assert(q.add(-0x1.0000000000002p124) && q.value()==0x1p20L);
    assert(!q.add(NAN,0.) && !q.add(0x1p900) && !q.add(0x1p-400));
    for (int i=-250;i<135;++i) {
        Dot t;
        double b=std::ldexp(1.,i);
        assert(t.add(b) && t.add(-0x1p-260) && t.add(-b) && t.value()==-0x1p-260L);
    }
    std::puts("Extended LP point and exact cancellation tests passed");
}
