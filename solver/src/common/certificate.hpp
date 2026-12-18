#pragma once
#include "../../include/ihpr/certificate.h"
#include "ihpr_work.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

// Bounded original-model screen. A separating row is evaluated on a
// relaxation (the box). A recession ray is checked on a restriction
// (one axis). Both implications hold for the unrelaxed problem.
namespace ihpr_certify {
struct Bounds {double lo,hi;};
inline bool found(const IHPRCertificate &w){return w.multiplier||w.direction;}
inline const char *status(const IHPRCertificate &w){
    return w.multiplier ? (w.direction?"PRIMAL_DUAL_INFEASIBLE":"PRIMAL_INFEASIBLE")
                        : (w.direction?"DUAL_INFEASIBLE":"UNKNOWN");
}
inline void fields(FILE *f,const IHPRCertificate &w){
    std::fprintf(f,"\"certificate\":\"unit_vectors\",\"verified\":true,\"side\":\"%s\","
                   "\"tolerance\":%.17g,\"primal_infeasibility\":",
                 w.multiplier?(w.direction?"both":"primal"):"dual",w.tolerance);
    if(w.multiplier)
        std::fprintf(f,"{\"length\":%zu,\"index\":%zu,\"value\":%d,\"norm_inf\":1,"
                       "\"separation_lower\":%.17g,\"residual\":0}",w.m,w.row,w.multiplier,w.gap_lower);
    else std::fputs("null",f);
    std::fputs(",\"dual_infeasibility\":",f);
    if(w.direction)
        std::fprintf(f,"{\"length\":%zu,\"index\":%zu,\"value\":%d,\"norm_inf\":1,"
                       "\"cost\":%.17g,\"curvature\":0,\"residual\":0}",w.n,w.column,w.direction,w.cost);
    else std::fputs("null",f);
}
inline bool save(const char *file,const IHPRCertificate &w){
    FILE *f=std::fopen(file,"wbx");
    if(!f)return false;
    std::fprintf(f,"{\"native_status\":\"%s\",",status(w));
    fields(f,w);
    std::fputs("}\n",f);
    bool ok=!std::ferror(f);
    return std::fclose(f)==0&&ok;
}
inline bool eligible(size_t n,size_t m,size_t nnz){
    return n<=262144 && m<=262144 && nnz<=1048576;
}
template<class V,class R,class Visit,class Exclude>
IHPRCertificate screen(size_t n,size_t m,const double *c,V box,R row,Visit entries,Exclude exclude) {
    ihpr_time::route("unit_screen");
    ihpr_time::Span verify(ihpr_time::Verify);
    // Initial candidates need only one byte per variable. The two
    // interval endpoints per row include outward binary64 rounding.
    std::vector<signed char> ray(n);
    std::vector<Bounds> sum(m,{0.,0.});
    for(size_t j=0;j<n;++j){
        auto b=box(j);
        if(std::isfinite(c[j]))ray[j]=c[j]<0.&&b.hi==INFINITY ? 1 :
                                       c[j]>0.&&b.lo==-INFINITY ? -1 : 0;
    }
    exclude(ray);
    auto upper=[](double t,double a,double x){
        if(!std::isfinite(t)||!std::isfinite(x))return double(INFINITY);
        double product=std::nextafter(a*x,INFINITY);
        return std::nextafter(t+product,INFINITY);
    };
    entries([&](size_t i,size_t j,double a){
        if(!a)return;
        auto r=row(i),b=box(j);
        auto &v=sum[i];
        if(!std::isfinite(a)){v={-INFINITY,INFINITY};ray[j]=0;return;}
        v.hi=upper(v.hi,a,a>0.?b.hi:b.lo);
        v.lo=-upper(-v.lo,-a,a>0.?b.lo:b.hi);
        if((a*ray[j]>0.&&std::isfinite(r.hi))||(a*ray[j]<0.&&std::isfinite(r.lo)))ray[j]=0;
    });
    IHPRCertificate w{};
    w.n=n;w.m=m;
    for(size_t i=0;i<m;++i){
        auto b=row(i);
        double low=b.lo-sum[i].hi,high=sum[i].lo-b.hi;
        double gap=std::nextafter(std::max(low,high),-INFINITY);
        if(std::isfinite(gap)&&gap>0.){
            w.row=i;w.multiplier=low>0.?1:-1;w.gap_lower=gap;break;
        }
    }
    for(size_t j=0;j<n;++j)if(ray[j]){
        w.column=j;w.direction=ray[j];w.cost=c[j]*ray[j];break;
    }
    return w;
}
}
