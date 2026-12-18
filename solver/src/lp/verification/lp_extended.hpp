#pragma once
#include "price_audit.h"
#include <cstdint>
#include <cstring>
#include <limits>

// Independent verification for the opt-in LP point. Rebuild all products
// from the original CSR, without the solver's projection, FMA expansions,
// presolve map, reduced objectives, residuals or stopping flags.
namespace ihpr::extended {
// Signed bins in radix 2^64. Each contribution is an exact 53 x 53 bit
// product. At most INT_MAX entries plus 8192 corrections per coordinate.
// Unsupported exponents, subnormals and nonfinite inputs fail closed.
struct Dot {
    using I=__int128;
    using U=unsigned __int128;
    static constexpr int bins=10, bias=384;
    I v[bins]{};
    bool add(double a,double b=1.) {
        static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
        uint64_t x,y;
        std::memcpy(&x,&a,8); std::memcpy(&y,&b,8);
        int e=(x>>52)&2047, f=(y>>52)&2047;
        if (e==2047 || f==2047) return false;
        if (!(x<<1) || !(y<<1)) return true;
        int offset=e+f-2150+bias;
        if (!e || !f || offset<0 || offset/64+2>=bins) return false;
        constexpr uint64_t bit=uint64_t(1)<<52;
        U p=U((x&(bit-1))|bit)*((y&(bit-1))|bit);
        int k=offset/64, s=offset%64;
        I sign=((x^y)>>63)?-1:1;
        v[k]+=sign*uint64_t(p<<s);
        v[k+1]+=sign*uint64_t(p>>(64-s));
        if (s) v[k+2]+=sign*uint64_t(p>>(128-s));
        return true;
    }
    // Carry before conversion. Balanced digits keep the leading sign
    // and prevent cancellation from destroying low bits at a bin boundary.
    long double value() const {
        constexpr I radix=I(1)<<64;
        I carry=0, digit[bins];
        for (int i=0;i<bins;++i) {
            I q=v[i]+carry;
            digit[i]=uint64_t(q);
            if (digit[i]>=radix/2) digit[i]-=radix;
            carry=(q-digit[i])/radix;
        }
        long double z=carry;
        for (int i=bins-1;i>=0;--i) z=z*0x1p64L+digit[i];
        return std::ldexp(z,-bias);
    }
    long double difference(const Dot &rhs) const {
        Dot q=*this;
        for (int i=0;i<bins;++i) q.v[i]-=rhs.v[i];
        return q.value();
    }
};

inline bool support(Dot &sum,double price,double lo,double hi) {
    return lo<=hi && lo!=INFINITY && hi!=-INFINITY && std::isfinite(price) &&
           (!price || sum.add(price,price>0 ? lo : hi));
}

template<class Model,class Point>
Check verify(const Model &a,const Point &r,const std::vector<ihpr_price::Term> &tail,double tol) try {
    Check no;
    no.attempted=true;
    const auto *A=a.A;
    if (!A || !A->rowPtr || (a.m<1) || (a.n<1) || a.m>(1<<20) || a.n>(1<<20) ||
        !a.c || !a.l || !a.u || !a.AL || !a.AU || !r.x || !r.y || !r.z ||
        A->rowPtr[0] || A->rowPtr[a.m]<0 || A->rowPtr[a.m]!=A->numElements ||
        (A->numElements && (!A->colIndex || !A->value)) || tail.size()>8192 ||
        !std::isfinite(a.obj_constant) || std::fegetround()!=FE_TONEAREST ||
        !(tol>0 && std::isfinite(tol))) return no;
    Dot p,d;
    std::vector<Dot> at(a.n);
    long double b2=0,c2=0,p2=0,d2=0,pi=0,di=0,ps=0,ds=0;
    for (int i=0;i<a.m;++i) {
        double l=a.AL[i],u=a.AU[i];
        int begin=A->rowPtr[i], end=A->rowPtr[i+1];
        if (begin>end || end>A->rowPtr[a.m] || !support(d,r.y[i],l,u)) return no;
        Dot ax;
        for (int k=begin;k<end;++k) {
            int j=A->colIndex[k];
            if (j<0 || j>=a.n || !ax.add(A->value[k],r.x[j]) ||
                !at[j].add(A->value[k],r.y[i])) return no;
        }
        long double b=0,v=0;
        ps=std::max(ps,std::abs(ax.value()));
        for (int side : {1,-1}) {
            double t=side==1 ? l : u;
            if (!std::isfinite(t)) continue;
            Dot diff=ax;
            if (!diff.add(-t)) return no;
            v=std::max(v,-side*diff.value());
            b=std::max(b,std::abs((long double)t));
        }
        p2+=v*v; b2+=b*b; pi=std::max(pi,v); ps=std::max(ps,b);
    }
    size_t cursor=0;
    for (int j=0;j<a.n;++j) {
        double x=r.x[j],z=r.z[j],l=a.l[j],u=a.u[j],c=a.c[j];
        if (!std::isfinite(x) || !(l<=x && x<=u) || !support(d,z,l,u) || !p.add(c,x)) return no;
        auto &q=at[j];
        ds=std::max({ds,std::abs((long double)c),std::abs(q.value())});
        if (!q.add(-c) || !q.add(z)) return no;
        if (cursor<tail.size() && tail[cursor].column==j) {
            Dot price;
            if (x!=0 || !price.add(z)) return no;
            do {
                double t=tail[cursor++].value;
                if (!t || !price.add(t) || !q.add(t)) return no;
            } while (cursor<tail.size() && tail[cursor].column==j);
            // Support of the base and of the complete price must both
            // vanish on the same active zero endpoint.
            long double full=price.value();
            if (!(l==0 && z>=0 && full>=0) && !(u==0 && z<=0 && full<=0)) return no;
        }
        long double v=std::abs(q.value());
        d2+=v*v; c2+=(long double)c*c; di=std::max(di,v);
    }
    if (cursor!=tail.size()) return no;
    long double P=p.value(),D=d.value(),gap=std::abs(p.difference(d));
    if (!p.add(a.obj_constant) || !d.add(a.obj_constant)) return no;
    Check out=no;
    out.p=p.value(); out.d=d.value();
    out.rp=std::sqrt(p2)/(1+std::sqrt(b2));
    out.rd=std::sqrt(d2)/(1+std::sqrt(c2));
    out.rg=gap/(1+std::abs(P)+std::abs(D));
    out.strict_p=pi/(1+ps); out.strict_d=di/(1+ds);
    out.abs_p=pi;out.abs_d=di;
    out.strict_gap=gap/(1+std::max(std::abs(P),std::abs(D)));
    for (double t : {out.p,out.d,out.rp,out.rd,out.rg,out.strict_p,out.strict_d,out.strict_gap})
        if (!std::isfinite(t)) return no;
    out.valid=true;
    // For comparison only, preserve the old combined two-norm test and
    // its conservative rounding margin. The public decision uses strict().
    long double margin=8.L*(a.m+a.n+1)*std::numeric_limits<long double>::epsilon()+1e-15L;
    out.legacy_pass=std::max(out.original(),out.strict()) < (1-margin)*tol;
    return out;
} catch (const std::bad_alloc &) {
    Check no;
    no.attempted=true;
    return no;
}
} // namespace ihpr::extended
