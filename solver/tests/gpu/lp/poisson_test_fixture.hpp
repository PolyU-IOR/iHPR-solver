#pragma once
#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/presolve/row_sparsify.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace hprlp_test::poisson {
using Host=std::unique_ptr<LP_info_cpu,hprlp::row_sparsify::ModelDeleter>;
inline void require(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
inline int temperature(int i,int q) {int p=q+2;return (i/(q*q)+1)*p*p+(i/q%q+1)*p+i%q+1;}
// Independent spectral sum of the finite Dirichlet matrix, without a periodic
// grid, odd images, FFTs, or production code.
inline double inverse_entry(int a,int b,int q,double scale) {
    const double pi=std::acos(-1.0);double result=0;
    int ax=a%q+1,ay=a/q%q+1,az=a/(q*q)+1;
    int bx=b%q+1,by=b/q%q+1,bz=b/(q*q)+1;
    for(int i=1;i<=q;++i)for(int j=1;j<=q;++j)for(int k=1;k<=q;++k) {
        double x=pi*i/(q+1),y=pi*j/(q+1),z=pi*k/(q+1);
        result+=std::sin(ax*x)*std::sin(bx*x)*std::sin(ay*y)*std::sin(by*y)*std::sin(az*z)*std::sin(bz*z)/
            (scale*(6-2*std::cos(x)-2*std::cos(y)-2*std::cos(z)));
    }
    return result*8/std::pow(q+1,3);
}
struct Fixture {
    int q,m,nt,n;double scale=7.25;
    std::vector<int> obs,src;
    std::vector<double> x,y,z,response;
    Host host;
    explicit Fixture(int q_,bool wide=false,bool pipeline=false,double coefficient=7.25,double amplitude=1):q(q_),m(q*q*q),nt((q+2)*(q+2)*(q+2)),n(nt+m) {
        scale=coefficient;
        src=q==1?std::vector<int>{0}:std::vector<int>{0,m/3,m-1};
        obs=q==1?std::vector<int>{0}:std::vector<int>{1,m/4,m/2,m-2};
        if (pipeline) {
            // Underdetermined response with permutation-symmetric sources:
            // folding could merge columns. Main remains meaningful without
            // eliminating this complete fixture to 0x0.
            src={0,1,4,16,2,8,32,63};obs={21,42};
        }
        std::sort(obs.begin(),obs.end());obs.erase(std::unique(obs.begin(),obs.end()),obs.end());
        x.resize(src.size());z.resize(src.size());y.resize(obs.size());
        for(int j=0;j<int(src.size());++j) {x[j]=amplitude*(pipeline ? (j==0?1:2) : 1+0.25*j);z[j]=j==0?0.4:-0.3;}
        for(int i=0;i<int(obs.size());++i)y[i]=(i%2?-1:1)*(0.7+0.2*i);
        std::vector<double> al(m,0),l(n,0),u(n,0),c(n,0),a;
        std::vector<int> col;std::vector<std::int64_t> ptr{0};
        for(int i=0;i<m;++i) {
            int t=temperature(i,q),p=q+2;
            std::vector<int> ids{t,t-1,t+1,t-p,t+p,t-p*p,t+p*p,nt+i};
            for(int k=0;k<8;++k){col.push_back(ids[k]);a.push_back(k==0?-6*scale:(k==7?1:scale));}
            ptr.push_back(a.size());l[t]=-INFINITY;u[t]=INFINITY;
        }
        for(int i=0;i<int(obs.size());++i) {
            double b=0;
            for(int j=0;j<int(src.size());++j) {
                double v=inverse_entry(obs[i],src[j],q,scale);response.push_back(v);b+=v*x[j];c[nt+src[j]]+=v*y[i];
            }
            l[temperature(obs[i],q)]=u[temperature(obs[i],q)]=b;
        }
        for(int j=0;j<int(src.size());++j) {
            l[nt+src[j]]=j==0?x[j]:0;u[nt+src[j]]=j==0?INFINITY:x[j];c[nt+src[j]]+=z[j];
        }
        if(wide)host.reset(create_model_from_arrays64_with_obj_constant(m,n,a.size(),ptr.data(),col.data(),a.data(),al.data(),al.data(),l.data(),u.data(),c.data(),3.5,false));
        else {std::vector<int> p(ptr.begin(),ptr.end());host.reset(create_model_from_arrays_with_obj_constant(m,n,a.size(),p.data(),col.data(),a.data(),al.data(),al.data(),l.data(),u.data(),c.data(),3.5,false));}
        require(bool(host),"fixture creation");
        // The public constructor deliberately narrows small models. Exercise
        // both native kernel ABIs explicitly, irrespective of that policy.
        if(wide && !host->A->rowPtr64) {
            host->A->rowPtr64=static_cast<std::int64_t*>(std::malloc(ptr.size()*sizeof(std::int64_t)));
            require(host->A->rowPtr64,"wide offsets malloc");
            std::copy(ptr.begin(),ptr.end(),host->A->rowPtr64);
            std::free(host->A->rowPtr);host->A->rowPtr=nullptr;
        }
    }
};
} // namespace hprlp_test::poisson
