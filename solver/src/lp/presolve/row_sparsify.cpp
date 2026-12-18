#include "row_sparsify.h"
#include "row_sparsify_device.h"
#include "../state/preprocessing/preprocess.h"
#include "../kernels/row_sparsify_kernels.cuh"
#include "../state/solver.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace hprlp { namespace row_sparsify {
namespace {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point start) {return std::chrono::duration<double>(Clock::now()-start).count();}
std::int64_t offset(const sparseMatrix* a,int row) {return a->rowPtr64?a->rowPtr64[row]:a->rowPtr[row];}
void check(cudaError_t error) {if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));}
template<class T> struct Buffer {
    T* data=nullptr;
    Buffer()=default;
    explicit Buffer(std::size_t count) {allocate(count);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer() {reset();}
    void reset() {if(data) {cudaFree(data);data=nullptr;}}
    void allocate(std::size_t count) {
        reset();if(count>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::bad_alloc();
        if(count) check(cudaMalloc(reinterpret_cast<void**>(&data),count*sizeof(T)));
    }
    void upload(const T* input,std::size_t count) {if(count) check(cudaMemcpy(data,input,count*sizeof(T),cudaMemcpyHostToDevice));}
    void download(T* output,std::size_t count) const {if(count) check(cudaMemcpy(output,data,count*sizeof(T),cudaMemcpyDeviceToHost));}
};
bool equality(const LP_info_cpu* model,int row) {return std::isfinite(model->AL[row]) && model->AL[row]==model->AU[row];}
std::vector<Candidate> screen(const LP_info_cpu* model,const Options& options,Stage& stage) {
    std::vector<Candidate> pairs;
    const auto* a=model->A;
    if(model->m<=0 || model->n<=0 || model->m==INT32_MAX || !a || !a->colIndex || !a->value || (!a->rowPtr && !a->rowPtr64)) {
        stage.reason="unsupported_layout";return pairs;
    }
    if(offset(a,0)!=0 || offset(a,model->m)!=a->numElements) {stage.reason="invalid_offsets";return pairs;}
    if(options.max_chain<1 || options.max_candidates<1 || options.max_pair_entries<0 || !std::isfinite(options.min_gain) || options.min_gain<0 || options.min_gain>=1) {stage.reason="invalid_options";return pairs;}
    std::int64_t budget=options.max_pair_entries;
    if(!budget) budget=a->numElements>INT64_MAX/4?INT64_MAX:a->numElements*4;
    std::int64_t work=0;
    // No n-sized first-column array. Sparse keys only for eligible rows.
    std::unordered_map<int,int> last;
    for(int row=0;row<model->m;++row) {
        auto begin=offset(a,row),end=offset(a,row+1),length=end-begin;
        if(begin<0 || end<begin || end>a->numElements) {stage.reason="invalid_offsets";return {};}
        // Stencil/network rows usually exit here without touching coefficients.
        if(length<16 || !equality(model,row)) continue;
        if(++stage.eligible_rows>options.max_candidates) {stage.reason="screen_budget";return {};}
        int key=a->colIndex[begin];
        if(key<0 || key>=model->n) {stage.reason="invalid_column";return {};}
        auto found=last.find(key);
        if(found!=last.end()) {
            int parent=found->second;auto other=offset(a,parent+1)-offset(a,parent);
            if(length>budget-work || other>budget-work-length || int(pairs.size())>=options.max_candidates) {
                stage.reason="pair_budget";return {};
            }
            work+=length+other;
            pairs.push_back({row,parent,model->AL[row],model->AL[parent]});
            found->second=row;
        } else last.emplace(key,row);
    }
    stage.candidate_pairs=pairs.size();
    stage.reason=pairs.empty()?"no_candidates":"candidates";
    return pairs;
}
Decision cpu_decision(const LP_info_cpu* model,const Candidate& pair) {
    const auto* a=model->A;
    auto p=offset(a,pair.row),end=offset(a,pair.row+1);
    auto q=offset(a,pair.parent),qend=offset(a,pair.parent+1);
    double x=a->value[p],y=a->value[q];
    Decision out{0,0,x==y?1:x==-y?-1:0,0};if(!out.alpha) return out;
    if(pair.rhs==out.alpha*pair.parent_rhs) out.rhs=0;
    else if(pair.parent_rhs==0) out.rhs=pair.rhs;
    else if(pair.rhs==0) out.rhs=-out.alpha*pair.parent_rhs;
    else return out;
    for(int row:{pair.row,pair.parent}) {
        auto begin=offset(a,row);
        for(auto k=begin;k<offset(a,row+1);++k)
            if(!std::isfinite(a->value[k]) || a->colIndex[k]<0 || a->colIndex[k]>=model->n ||
               (k>begin && a->colIndex[k-1]>=a->colIndex[k])) return out;
    }
    while(p<end || q<qend) {
        int pi=p<end?a->colIndex[p]:INT32_MAX,qi=q<qend?a->colIndex[q]:INT32_MAX;
        if(pi<qi) {out.nnz+=a->value[p++]!=0;}
        else if(qi<pi) {out.nnz+=a->value[q++]!=0;}
        else {if(a->value[p]!=out.alpha*a->value[q]) return out;++p;++q;}
    }
    out.valid=out.nnz>0 && out.nnz<=(end-offset(a,pair.row))/2;
    return out;
}
void cpu_fill(const LP_info_cpu* model,const std::vector<int>& parents,
              const std::vector<int>& alpha,const std::vector<std::int64_t>& ptr,
              int* ids,double* values) {
    const auto* a=model->A;
    for(int row=0;row<model->m;++row) {
        auto p=offset(a,row),end=offset(a,row+1),destination=ptr[row];
        if(parents[row]<0) {
            std::copy(a->colIndex+p,a->colIndex+end,ids+destination);
            std::copy(a->value+p,a->value+end,values+destination);continue;
        }
        auto q=offset(a,parents[row]),qend=offset(a,parents[row]+1);
        while(p<end || q<qend) {
            int pi=p<end?a->colIndex[p]:INT32_MAX,qi=q<qend?a->colIndex[q]:INT32_MAX;
            int col;double v;
            if(pi<qi) {col=pi;v=a->value[p++];}
            else if(qi<pi) {col=qi;v=-alpha[row]*a->value[q++];}
            else {++p;++q;continue;}
            if(v!=0) {ids[destination]=col;values[destination++]=v;}
        }
        if(destination!=ptr[row+1]) throw std::runtime_error("CPU count/fill mismatch");
    }
}
}
void ModelDeleter::operator()(LP_info_cpu* model) const {free_model(model);}
Stage presolve(const LP_info_cpu* original,const Options& options) {
    Stage stage;stage.source=original;
    if(original && original->A) stage.old_nnz=stage.new_nnz=original->A->numElements;
    if(options.backend==Backend::Off || !original) return stage;
    auto start=Clock::now();
    if(options.backend==Backend::Gpu) {
        LP_info_gpu device{};
        try {
            check(cudaSetDevice(options.device));stage.gpu_used=true;
            upload_raw_device(original,&device);
            auto resident=presolve_device(&device,options);
            const auto& r=resident.report;
            stage.reason=r.reason;stage.old_nnz=r.old_nnz;stage.new_nnz=r.new_nnz;
            stage.eligible_rows=r.eligible_rows;stage.candidate_pairs=r.candidate_pairs;stage.max_depth=r.max_depth;
            stage.screen_seconds=r.screen_seconds;stage.validation_seconds=r.validation_seconds;stage.materialize_seconds=r.materialize_seconds;
            if(resident.changed()) {stage.owned.reset(download_resident_model(&device));if(!stage.owned) throw std::runtime_error("device model download failed");download_device_edges(resident,stage.edges);}
        } catch(const std::exception& e) {
            stage.owned.reset();stage.edges.clear();stage.new_nnz=stage.old_nnz;stage.max_depth=0;stage.reason="fallback";
            std::cerr<<"[warning] GPU reference adapter reused its input: "<<e.what()<<'\n';
        }
        free_lp_info_on_error(&device);stage.total_seconds=seconds(start);return stage;
    }
    try {
        auto pairs=screen(original,options,stage);stage.screen_seconds=seconds(start);
        if(pairs.empty()) {stage.total_seconds=seconds(start);return stage;}
        auto* a=original->A;int m=original->m;
        auto validation_start=Clock::now();
        std::vector<Decision> decisions(pairs.size());
        for(std::size_t i=0;i<pairs.size();++i) decisions[i]=cpu_decision(original,pairs[i]);
        // At this point only candidate data exists, never a full output model.
        stage.validation_seconds=seconds(validation_start);
        bool any=false;for(const auto& decision:decisions) any|=bool(decision.valid);
        if(!any) {stage.reason="no_cancellations";stage.total_seconds=seconds(start);return stage;}
        auto materialize_start=Clock::now();
        std::vector<int> parents(m,-1),depth(m,0),alpha(m,0),child(m,-1);
        std::vector<std::int64_t> lengths(std::size_t(m)+1,0);
        std::vector<double> lower(original->AL,original->AL+m),upper(original->AU,original->AU+m);
        for(int i=0;i<m;++i) lengths[i]=offset(a,i+1)-offset(a,i);
        for(std::size_t k=0;k<pairs.size();++k) {
            auto pair=pairs[k];auto decision=decisions[k];
            if(!decision.valid || depth[pair.parent]>=options.max_chain) continue;
            if(pair.parent>=pair.row || child[pair.parent]>=0) throw std::runtime_error("non-acyclic or non-unique source plan");
            parents[pair.row]=pair.parent;alpha[pair.row]=decision.alpha;child[pair.parent]=pair.row;
            depth[pair.row]=depth[pair.parent]+1;stage.max_depth=std::max(stage.max_depth,depth[pair.row]);
            lower[pair.row]=upper[pair.row]=decision.rhs;lengths[pair.row]=decision.nnz;
            stage.edges.push_back({pair.row,pair.parent,decision.alpha});
        }
        if(stage.edges.empty()) {stage.reason="chain_limit";stage.total_seconds=seconds(start);return stage;}
        std::int64_t total=0;
        for(int i=0;i<m;++i) {if(lengths[i]>INT64_MAX-total) throw std::overflow_error("CSR offset overflow");total+=lengths[i];}
        if(static_cast<double>(a->numElements-total)/a->numElements<options.min_gain) {
            stage.edges.clear();stage.max_depth=0;stage.reason="low_gain";stage.total_seconds=seconds(start);return stage;
        }
        std::vector<std::int64_t> ptr(std::size_t(m)+1);
        std::vector<int> ids(total);std::vector<double> values(total);
        ptr[0]=0;for(int i=0;i<m;++i) ptr[i+1]=ptr[i]+lengths[i];
        cpu_fill(original,parents,alpha,ptr,ids.data(),values.data());
        stage.owned.reset(create_model_from_arrays64_with_obj_constant(m,original->n,total,ptr.data(),ids.data(),values.data(),
            lower.data(),upper.data(),original->l,original->u,original->c,original->obj_constant,false));
        if(!stage.owned || stage.owned->m!=m || stage.owned->n!=original->n) throw std::runtime_error("unexpected row/model compaction");
        stage.new_nnz=total;stage.reason="applied";stage.materialize_seconds=seconds(materialize_start);
    } catch(const std::exception& error) {
        stage.owned.reset();stage.edges.clear();stage.new_nnz=stage.old_nnz;stage.max_depth=0;stage.reason="fallback";
        std::cerr<<"[warning] Row sparsification skipped safely: "<<error.what()<<'\n';
    }
    stage.total_seconds=seconds(start);return stage;
}
void print_stage(const Stage& s,Backend backend) {
    auto flags=std::cout.flags();auto precision=std::cout.precision();
    std::cout<<std::defaultfloat<<std::setprecision(12)<<"ROW_SPARSIFY backend="<<(backend==Backend::Gpu?"gpu":"cpu")<<" reason="<<s.reason
             <<" eligible_rows="<<s.eligible_rows<<" candidates="<<s.candidate_pairs<<" changed_rows="<<s.edges.size()
             <<" old_nnz="<<s.old_nnz<<" new_nnz="<<s.new_nnz<<" max_chain="<<s.max_depth
             <<" borrowed_original="<<!s.changed()<<" gpu_used="<<s.gpu_used
             <<" screen_seconds="<<s.screen_seconds<<" validation_seconds="<<s.validation_seconds
             <<" materialize_seconds="<<s.materialize_seconds<<" total_seconds="<<s.total_seconds<<'\n';
    std::cout.flags(flags);std::cout.precision(precision);
}
bool postsolve(const Stage& stage,HPRLP_results* result,Backend backend,int device) {
    if(!result || !result->y) return false;
    if(stage.edges.empty()) return true;
    const int m=stage.source->m;
    if(backend==Backend::Gpu) {
        try {
            check(cudaSetDevice(device));std::vector<int> rows,parents,alpha;
            for(auto edge:stage.edges) {rows.push_back(edge.row);parents.push_back(edge.parent);alpha.push_back(edge.alpha);}
            Buffer<int> dr(rows.size()),dp(parents.size()),da(alpha.size());Buffer<double> input(m),output(m);
            dr.upload(rows.data(),rows.size());dp.upload(parents.data(),parents.size());da.upload(alpha.data(),alpha.size());
            input.upload(result->y,m);check(cudaMemcpy(output.data,input.data,std::size_t(m)*sizeof(double),cudaMemcpyDeviceToDevice));
            check(restore_dual_gpu(rows.size(),dr.data,dp.data,da.data,input.data,output.data));
            // Commit host output only after a successful transfer; a failed
            // download must leave immutable y_new available to CPU fallback.
            std::vector<double> recovered(m);
            output.download(recovered.data(),m);
            std::copy(recovered.begin(),recovered.end(),result->y);return true;
        } catch(const std::exception& error) {std::cerr<<"[warning] Row-dual recovery uses host fallback: "<<error.what()<<'\n';}
    }
    try {
        std::vector<double> recovered(result->y,result->y+m);
        for(auto edge:stage.edges) recovered[edge.parent]-=edge.alpha*result->y[edge.row];
        std::copy(recovered.begin(),recovered.end(),result->y);return true;
    } catch(...) {return false;}
}
bool Validation::passes_primal_dual_gap(double tolerance) const {
    return summary.valid && summary.primal_residual<=tolerance && summary.dual_residual<=tolerance &&
        summary.objective_gap<=tolerance;
}
bool Validation::passed(double tolerance) const {
    return passes_primal_dual_gap(tolerance) && cone_violation<=tolerance && complementarity<=tolerance;
}
Validation validate_original(const LP_info_cpu* model,const HPRLP_results& result) {
    Validation out;
    if(!model || !model->A || !result.x || (!result.y && model->m) || !result.z) return out;
    const int m=model->m,n=model->n;
    std::vector<long double> aty(n,0);
    long double row2=0,bound2=0,rhs2=0,cost2=0,dual2=0,primal=0,dual=0,complement=0,cone=0;
    long double rp=0,rd=0,ps=0,ds=0;
    bool domain=true;
    auto cone_error=[](double y,double l,double u) {
        long double v=0;if(!std::isfinite(l)) v=std::max(v,(long double)y);
        if(!std::isfinite(u)) v=std::max(v,-(long double)y);return v;
    };
    auto violation=[](long double x,double l,double u) {
        long double v=0;if(std::isfinite(l)) v=std::max(v,(long double)l-x);
        if(std::isfinite(u)) v=std::max(v,x-(long double)u);return v;
    };
    for(int j=0;j<n;++j) if(!std::isfinite(result.x[j]) || !std::isfinite(result.z[j])) return out;
    for(int i=0;i<m;++i) {
        if(!std::isfinite(result.y[i])) return out;
        long double ax=0;
        for(auto k=offset(model->A,i);k<offset(model->A,i+1);++k) {
            int j=model->A->colIndex[k];long double value=model->A->value[k];ax+=value*result.x[j];aty[j]+=value*result.y[i];
        }
        auto v=violation(ax,model->AL[i],model->AU[i]);row2+=v*v;
        if(!std::isfinite(ax)) return {};
        domain &= model->AL[i]<=model->AU[i] && model->AL[i]<INFINITY && model->AU[i]>-INFINITY;
        long double rhs=std::max(std::isfinite(model->AL[i])?std::abs((long double)model->AL[i]):0.0L,
                                 std::isfinite(model->AU[i])?std::abs((long double)model->AU[i]):0.0L);rhs2+=rhs*rhs;
        rp=std::max(rp,v);
        ps=std::max({ps,rhs,std::abs(ax)});
        cone=std::max(cone,cone_error(result.y[i],model->AL[i],model->AU[i]));
        double support=result.y[i]>=0?model->AL[i]:model->AU[i];
        if(std::isfinite(support)) {dual+=(long double)result.y[i]*support;complement+=std::abs((long double)result.y[i]*(ax-support));}
    }
    for(int j=0;j<n;++j) {
        auto v=violation(result.x[j],model->l[j],model->u[j]);bound2+=v*v;
        cost2+=(long double)model->c[j]*model->c[j];
        auto residual=(long double)model->c[j]-aty[j]-result.z[j];dual2+=residual*residual;
        if(!std::isfinite(residual)) return {};
        domain &= model->l[j]<=result.x[j] && result.x[j]<=model->u[j];
        rd=std::max(rd,std::abs(residual));
        ds=std::max({ds,std::abs((long double)model->c[j]),std::abs(aty[j])});
        primal+=(long double)model->c[j]*result.x[j];cone=std::max(cone,cone_error(result.z[j],model->l[j],model->u[j]));
        double support=result.z[j]>=0?model->l[j]:model->u[j];
        if(std::isfinite(support)) {dual+=(long double)result.z[j]*support;complement+=std::abs((long double)result.z[j]*(result.x[j]-support));}
    }
    auto scale=1+std::abs(primal)+std::abs(dual);
    out.summary.primal_objective=primal+model->obj_constant;out.summary.dual_objective=dual+model->obj_constant;
    out.summary.primal_residual=std::max(std::sqrt(row2),std::sqrt(bound2))/(1+std::sqrt(rhs2));
    out.summary.dual_residual=std::sqrt(dual2)/(1+std::sqrt(cost2));out.summary.objective_gap=std::abs(primal-dual)/scale;
    out.cone_violation=cone;out.complementarity=complement/scale;
    out.summary.valid=std::isfinite(out.summary.primal_objective) && std::isfinite(out.summary.dual_objective) &&
        std::isfinite(out.summary.primal_residual) && std::isfinite(out.summary.dual_residual) &&
        std::isfinite(out.summary.objective_gap);
    out.summary.lifted={double(rp/(1+ps)),double(rd/(1+ds)),
        double(std::abs(primal-dual)/(1+std::max(std::abs(primal),std::abs(dual)))),
        out.summary.valid && domain && cone==0, double(rp),double(rd),
        out.summary.primal_objective,out.summary.dual_objective};
    return out;
}
}}
