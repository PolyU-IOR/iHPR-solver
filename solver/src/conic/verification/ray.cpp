#include "ray.hpp"
#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <climits>

namespace conic::ray {
using I=std::vector<int>;
using R=long double;
using V=std::vector<R>;
static constexpr double inset=1.e-3;

#include "../presolve/homogeneous.inc"
#include "../postsolve/ray.inc"
static R up(R x){return nextafterl(x,INFINITY);}
bool certify(const Data& a,const std::vector<double>& d,double tol,Proof &p){
    // For fewer than one million products per row, extended arithmetic
    // has gamma_(2n)<1.1e-13. Include rounding of the absolute sum.
    const int n=a.n,m=a.m;
    if(LDBL_MANT_DIG<64||LDBL_MIN_EXP>=-2200||LDBL_MAX_EXP<=2200||
       std::fegetround()!=FE_TONEAREST||a.quadratic||a.sense!=1||n>=1000000||
       d.size()!=size_t(n)||!(tol>0.)||!std::isfinite(tol))return false;
    I degree(n),cnt(m),solo(m,-1),tail(n),fixed(n),pivot(m,-1),uses(n);
    for(double x:d)if(!std::isfinite(x))return false;
    for(const auto &e:a.edges){
        ++degree[e.col];++cnt[e.row-n];
        if(e.value!=0.)solo[e.row-n]=e.col;
    }
    for(int i=0;i<m;++i)if(cnt[i]==1&&solo[i]>=0)fixed[solo[i]]=1;
    for(auto g:a.groups){
        int j=g.start;
        if(j>=n){if(g.kind!=Free)return false;continue;}
        if(g.kind==Positive){if(d[j]<0.)return false;continue;}
        if(g.kind!=Lorentz)return false;
        if(fixed[j]){
            for(int k=j;k<j+g.size;++k)if(d[k]!=0.)return false;
        }else for(int k=j+1;k<j+g.size;++k)tail[k]=1;
    }
    p={};
    V residual(m),mag(m),bound(m),amount(n),coef(m);
    for(const auto &e:a.edges){
        int i=e.row-n,j=e.col;
        R term=R(e.value)*d[j];
        residual[i]+=term;mag[i]+=std::abs(term);
        if(tail[j]&&degree[j]==1&&a.q[j]==0.&&std::abs(e.value)>coef[i]){
            pivot[i]=j;coef[i]=std::abs(e.value);
        }
    }
    R worst=0.;
    for(int i=0;i<m;i++){
        if(cnt[i]>=1000000||cnt[i]==0)return false;
        worst=std::max(worst,std::abs(residual[i]));
        bound[i]=up(std::abs(residual[i])+up(mag[i]*1.e-12L));
    }
    // Eliminate uncovered rows first using tails unique among those
    // rows. Compensate their effects on the rows with private pivots.
    I second(m,-1);
    for(const auto &e:a.edges)if(pivot[e.row-n]<0)++uses[e.col];
    for(const auto &e:a.edges){
        int i=e.row-n,j=e.col;
        if(pivot[i]<0&&tail[j]&&uses[j]==1&&a.q[j]==0.&&std::abs(e.value)>coef[i]){
            second[i]=j;coef[i]=std::abs(e.value);
        }
    }
    for(int i=0;i<m;i++)if(pivot[i]<0){
        if(second[i]>=0){amount[second[i]]=up(bound[i]/coef[i]);++p.coupled;}
        else if(cnt[i]==1&&solo[i]>=0&&d[solo[i]]==0.&&!tail[solo[i]])++p.fixed;
        else return false;
    }
    for(const auto &e:a.edges)if(pivot[e.row-n]>=0&&amount[e.col]>0)
        bound[e.row-n]=up(bound[e.row-n]+up(std::abs(R(e.value))*amount[e.col]));
    for(int i=0;i<m;i++)if(pivot[i]>=0){amount[pivot[i]]=up(bound[i]/coef[i]);++p.local;}
    R c=0,scale=0;
    for(int j=0;j<n;j++){
        R t=R(a.q[j])*d[j];c+=t;scale+=std::abs(t);
        if(amount[j]&&a.q[j]!=0.)return false;
    }
    R upper=up(c+up(scale*1.e-12L)),margin=INFINITY;
    if(!(upper<0.&&worst<=-tol*c))return false;
    for(auto g:a.groups)if(g.kind==Lorentz&&!fixed[g.start]){
        R t=0.;
        for(int j=g.start+1;j<g.start+g.size;++j){
            R x=up(std::abs(R(d[j]))+amount[j]);
            t=up(t+up(x*x));
        }
        R h=d[g.start],lo=nextafterl(h*h,-INFINITY);
        if(!(h>0.&&lo>t))return false;
        margin=std::min(margin,nextafterl(lo-t,-INFINITY));
    }
    p.residual=double(worst);p.cost=double(c);
    p.upper=std::nextafter(double(upper),INFINITY);
    p.margin=std::nextafter(double(margin),-INFINITY);
    return std::isfinite(p.upper)&&std::isfinite(p.cost)&&std::isfinite(p.margin)&&
           p.upper<0.&&p.margin>0.;
}
void print(const Proof& p){
    std::printf("\"side\":\"dual\",\"certificate\":\"recession_direction_f64\","
                "\"verified\":true,\"max_abs_Ad\":%.17g,\"cost\":%.17g,\"cost_upper\":%.17g,"
                "\"margin_lower\":%.17g,\"fixed\":%d,\"coupled\":%d,\"local\":%d",
                p.residual,p.cost,p.upper,p.margin,p.fixed,p.coupled,p.local);
}
void save(const char *file,const std::vector<double>& d){
    FILE *f=std::fopen(file,"wbx");
    need(f,"cannot open direction output");
    bool ok=std::fwrite(d.data(),8,d.size(),f)==d.size();
    need(std::fclose(f)==0&&ok,"direction output failed");
}
}
