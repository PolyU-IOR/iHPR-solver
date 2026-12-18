#pragma once
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <new>
#include <vector>

#include "../../../include/ihpr/lp_diagnostics.hpp"

namespace ihpr_price {
// Grow a nonoverlapping expansion by one exact TwoSum sweep. Reject
// overflow, capacity exhaustion and products in the underflow danger zone.
// Host code requires IEEE round-to-nearest without reassociation.
struct Sum {
    double v[6]{};
    int n = 0;

    static double two(double a,double b,double &s) {
        s=a+b;
        double t=s-a;
        return (a-(s-t))+(b-t);
    }
    // Repack separated low bits before declaring that six words are full.
    bool compact() {
        if (n<2) return true;
        double x=v[n-1];
        int top=n;
        for (int i=n-2; i>=0; --i) {
            double s, e=two(x,v[i],s);
            if (!std::isfinite(s) || !std::isfinite(e)) return false;
            if (e!=0.) { v[--top]=s; x=e; }
            else x=s;
        }
        if (x!=0.) v[--top]=x;
        n-=top;
        for (int i=0; i<n; ++i) v[i]=v[i+top];
        return true;
    }
    bool add(double x) {
        if (!std::isfinite(x) || (n==6 && !compact())) return false;
        int k = 0;
        for (int i=0; i<n; ++i) {
            double s, e=two(v[i],x,s);
            if (!std::isfinite(s) || !std::isfinite(e)) return false;
            if (e != 0.) v[k++] = e;
            x = s;
        }
        if (x != 0.) {
            if (k == 6) return false;
            v[k++] = x;
        }
        n = k;
        return true;
    }
    bool product(double a,double b) {
        if (a == 0. || b == 0.) return std::isfinite(a) && std::isfinite(b);
        double p = a*b;
        return std::abs(p) >= 0x1p-900 && add(p) && add(std::fma(a,b,-p));
    }
    long double value() const {
        long double t = 0.;
        for (int i=0; i<n; ++i) t += v[i];
        return t;
    }
};
inline bool legal(double z,double lo,double hi) {
    return std::isfinite(z) && (z == 0. || std::isfinite(z > 0. ? lo : hi));
}

// For nonnegative x, each row a'x <= b bounds every positive term by
// b minus the bounded negative terms. A single outward-rounded pass may
// suffice even when some columns have no explicit upper bound.
template<class Model>
double lower_bound(const Model &a,const double *y,const std::vector<Sum> &reduced) {
    std::vector<double> upper(a.u,a.u+a.n);
    for (int j=0; j<a.n; ++j) if (!(a.l[j]>=0. && a.l[j]<=upper[j])) return NAN;
    double value=a.obj_constant;
    auto *A=a.A;
    for (int i=0; i<a.m; ++i) {
        double bound=y[i]>0. ? a.AL[i] : a.AU[i];
        if (y[i] && bound)
            value=std::nextafter(std::fma(y[i],bound,value),-INFINITY);
        for (int sign : {1,-1}) {
            double b=sign>0 ? a.AU[i] : -a.AL[i];
            if (!std::isfinite(b)) continue;
            int begin=A->rowPtr[i], end=A->rowPtr[i+1];
            for (int k=begin; k<end; ++k) {
                double v=sign*A->value[k];
                if (v<0.) b=std::nextafter(std::fma(-v,upper[A->colIndex[k]],b),INFINITY);
            }
            if (!std::isfinite(b) || b<0.) continue;
            for (int k=begin; k<end; ++k) {
                double v=sign*A->value[k];
                auto &u=upper[A->colIndex[k]];
                if (v>0.) u=std::min(u,std::nextafter(b/v,INFINITY));
            }
        }
    }
    // c'x >= support(y) + sum min(0,c-A'y)_j upper_j.
    for (int j=0; j<a.n; ++j) {
        const auto &s=reduced[j];
        double q=s.n ? s.v[0] : 0.;
        for (int k=1; k<s.n; ++k) q=std::nextafter(q+s.v[k],-INFINITY);
        if (q<0.) {
            if (!std::isfinite(upper[j])) return NAN;
            value=std::nextafter(std::fma(q,upper[j],value),-INFINITY);
        }
    }
    return std::isfinite(value) ? value : NAN;
}

template<class Model,class Point>
Report check(const Model &a,const Point &r,double tol) try {
    if (std::fegetround()!=FE_TONEAREST || !r.x || !r.y || !r.z || !a.A || !a.A->rowPtr ||
        (a.n) < 1 || a.n > (1<<20) || (a.m) < 1 || a.m > (1<<20)) return {};
    Report out;
    std::vector<Sum> residual(a.n);
    for (int i=0; i<a.m; ++i) {
        if (!legal(r.y[i],a.AL[i],a.AU[i])) return {};
        for (int k=a.A->rowPtr[i]; k<a.A->rowPtr[i+1]; ++k)
            if (!residual[a.A->colIndex[k]].product(-a.A->value[k],r.y[i])) return {};
    }
    for (int j=0; j<a.n; ++j)
        if (!residual[j].add(a.c[j])) return {};
    out.lower_bound=lower_bound(a,r.y,residual);
    long double c2=0., raw=0., covered=0.;
    for (int j=0; j<a.n; ++j) {
        auto &s = residual[j];
        double z=r.z[j], x=r.x[j], l=a.l[j], u=a.u[j];
        if (!std::isfinite(x) || !(l<=x && x<=u) || !legal(z,l,u) ||
            !s.add(-z) || !s.compact()) return {};
        long double d=s.value();
        c2 += (long double)a.c[j]*a.c[j];
        raw += d*d;
        if (x == 0. && std::abs(d) > tol/16 && out.tail.size()+s.n <= 8192) {
            // Both the stored and expanded price must have zero support.
            Sum q=s;
            if (!q.add(z)) return {};
            double sign=q.n ? q.v[q.n-1] : 0.;
            if ((z>=0. && sign>=0. && l==0.) || (z<=0. && sign<=0. && u==0.)) {
                for (int i=0; i<s.n; ++i) out.tail.push_back({j,s.v[i]});
                continue;
            }
        }
        covered += d*d;
    }
    long double scale=1.+std::sqrt(c2);
    out.fp64_rd=double(std::sqrt(raw)/scale);
    out.expanded_rd=double(std::sqrt(covered)/scale);
    out.attempted=true;
    out.valid=std::isfinite(scale) && std::isfinite(out.fp64_rd) && std::isfinite(out.expanded_rd);
    return out;
} catch (const std::bad_alloc &) { return {}; }
} // namespace ihpr_price
