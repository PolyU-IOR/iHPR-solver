// Separate original-model evaluation. Only the exported point is used.
#include "../../include/ihpr/lp.h"
#include "../../src/reporting/lp/solver_output.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

// Keep the small addends when an adjoint cancels a large bound price.
struct Compensated {
    long double sum=0,tail=0;
    void add(long double x){
        const auto t=sum+x;
        tail+=std::abs(sum)>=std::abs(x)?(sum-t)+x:(x-t)+sum;
        sum=t;
    }
    void product(double a,double b){
        double v=a*b;
        if(!std::isfinite(v)){add((long double)a*b);return;}
        add(v);add(std::fma(a,b,-v));
    }
    long double value() const {return sum+tail;}
};

// Independent interval-only specialization of the lifted MPS check.
// Work on the file bytes without adjusting x, y or z. Keep the legacy
// two-norm result for comparison, including when it disagrees.
static bool lifted(const LP_info_cpu &a,const HPRLP_results &r) {
    const auto &A=*a.A;
    if(!A.rowPtr && !A.rowPtr64)return false;
    auto start=[&](int i)->int64_t{return A.rowPtr64?A.rowPtr64[i]:A.rowPtr[i];};
    std::vector<Compensated> adjoint(a.n);
    Compensated p,d;
    long double pr=0,du=0,ps=0,ds=0;
    bool domain=true;
    auto support=[&](double y,double l,double u){
        if(!(l<=u && l<INFINITY && u>-INFINITY))domain=false;
        if(!y)return;
        const double b=y>0?l:u;
        if(std::isfinite(b))d.product(y,b);else domain=false;
    };
    for(int i=0;i<a.m;++i){
        Compensated row;
        for(auto k=start(i);k<start(i+1);++k){
            const auto j=A.colIndex[k];
            row.product(A.value[k],r.x[j]);adjoint[j].product(A.value[k],r.y[i]);
        }
        const auto ax=row.value();
        if(!std::isfinite(ax))return false;
        support(r.y[i],a.AL[i],a.AU[i]);
        ps=std::max(ps,std::abs(ax));
        for(double b:{a.AL[i],a.AU[i]})if(std::isfinite(b))ps=std::max(ps,std::abs((long double)b));
        pr=std::max({pr,a.AL[i]-ax,ax-a.AU[i]});
    }
    for(int j=0;j<a.n;++j){
        if(!(a.l[j]<=r.x[j] && r.x[j]<=a.u[j]))domain=false;
        support(r.z[j],a.l[j],a.u[j]);
        const long double c=a.c[j],v=adjoint[j].value();
        if(!std::isfinite(v))return false;
        p.product(a.c[j],r.x[j]);
        ds=std::max({ds,std::abs(v),std::abs(c)});
        adjoint[j].add(r.z[j]);adjoint[j].add(-c);
        du=std::max(du,std::abs(adjoint[j].value()));
    }
    Compensated gap=p;gap.add(-d.sum);gap.add(-d.tail);
    const auto ep=pr/(1+ps),ed=du/(1+ds),eg=std::abs(gap.value())/(1+std::max(std::abs(p.value()),std::abs(d.value())));
    for(auto v:{ep,ed,eg,p.value(),d.value()})if(!std::isfinite(double(v)))return false;
    std::printf("\"eta_p\":%.17Lg,\"eta_d\":%.17Lg,\"eta_gap\":%.17Lg,"
                "\"finite_support\":%s,\"lifted_pass\":%s,",ep,ed,eg,domain?"true":"false",
                domain && std::max({ep,ed,eg})<=1e-6L?"true":"false");
    return true;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    std::unique_ptr<LP_info_cpu, decltype(&free_model)> a(create_model_from_mps(argv[1]), free_model);
    std::unique_ptr<FILE, decltype(&fclose)> f(fopen(argv[2], "rb"), fclose);
    uint64_t shape[2];
    if (!a || !a->A || !f || fread(shape,sizeof(shape),1,f.get())!=1 ||
        shape[0]!=uint64_t(a->n) || shape[1]!=uint64_t(a->m)) return 2;
    std::vector<double> point(2*shape[0]+shape[1]);
    if (fread(point.data(),sizeof(double),point.size(),f.get())!=point.size() ||
        fgetc(f.get())!=EOF || ferror(f.get())) return 2;
    for (double v: point) if (!std::isfinite(v)) return 2;
    HPRLP_results r{};
    r.x=point.data(); r.y=r.x+a->n; r.z=r.y+a->m;
    const auto s=evaluate_solution_summary(a.get(),r);
    if (!s.valid) return 2;
    auto kkt=std::max({s.primal_residual,s.dual_residual,s.objective_gap});
    std::putchar('{');
    if(!lifted(*a,r))return 2;
    printf("\"p\":%.17g,\"d\":%.17g,\"rp\":%.17g,\"rd\":%.17g,\"rg\":%.17g,\"pass\":%s}\n",
           s.primal_objective,s.dual_objective,s.primal_residual,s.dual_residual,s.objective_gap,
           kkt<1e-6 ? "true" : "false");
}
