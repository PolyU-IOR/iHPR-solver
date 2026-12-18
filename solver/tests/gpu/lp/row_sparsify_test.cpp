#include "../../../src/lp/state/solver.hpp"
#include "../../../src/reporting/lp/solver_output.h"
#include <cstring>
#include "../../../src/lp/presolve/row_sparsify.h"
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <cmath>
namespace rs=hprlp::row_sparsify;
static rs::Backend test_backend=rs::Backend::Cpu;
static std::int64_t off(const sparseMatrix* a,int i) {return a->rowPtr64?a->rowPtr64[i]:a->rowPtr[i];}
#include <map>

using Row=std::map<int,double>;
static void require(bool ok,const char* message) {if(!ok) throw std::runtime_error(message);}
static std::vector<Row> unpack(const LP_info_cpu* m) {
    std::vector<Row> out(m->m);
    for(int i=0;i<m->m;++i) for(int k=off(m->A,i);k<off(m->A,i+1);++k)
        out[i][m->A->colIndex[k]]=m->A->value[k];
    return out;
}
static Row prefix(int count,double sign=1,int first=0) {
    Row out;for(int j=first;j<first+count;++j) out[j]=sign;return out;
}
static int total_tests=0;
static void test(const std::string& name,const std::vector<Row>& rows,
                 const std::vector<double>& lo,const std::vector<double>& hi,
                 int limit,int expected_changed=-1) {
    const int n=256,m=rows.size();
    std::vector<int> ptr{0},ids;
    std::vector<double> values,l(n,0),u(n,INFINITY),c(n,1);
    for(const auto& row:rows) {
        for(auto [j,v]:row) {ids.push_back(j);values.push_back(v);}
        ptr.push_back(ids.size());
    }
    auto* original=create_model_from_arrays_with_obj_constant(m,n,ids.size(),ptr.data(),ids.data(),values.data(),lo.data(),hi.data(),l.data(),u.data(),c.data(),17.5,false);
    require(original && original->m==m,"input dimension changed");
    auto before=unpack(original);
    rs::Options options;options.backend=test_backend;options.max_chain=limit;
    auto stage=rs::presolve(original,options);
    struct View {const LP_info_cpu* model;std::vector<int> parent;std::vector<double> alpha;};
    View t{stage.model(),std::vector<int>(m,-1),std::vector<double>(m,0)};
    for(auto edge:stage.edges) {t.parent[edge.row]=edge.parent;t.alpha[edge.row]=edge.alpha;}
    if(stage.edges.empty()) require(stage.model()==original,"no-hit model not borrowed");
    if(test_backend==rs::Backend::Cpu && stage.candidate_pairs==0) require(!stage.gpu_used,"CPU no-candidate path initialized GPU");
    auto after=unpack(t.model);
    require(before==unpack(original),"presolve mutated original matrix");
    require(t.model->m==m && t.model->n==n,"dimensions changed");
    require(t.model->obj_constant==17.5,"objective constant changed");
    int changed=0;
    std::vector<long double> dual_new(m),dual_original(m),at_new(n),at_original(n);
    for(int i=0;i<m;++i) dual_new[i]=dual_original[i]=(i*37)%19-9;
    for(int i=0;i<m;++i) {
        Row expected=before[i];double rhs=lo[i];
        int parent=t.parent[i];
        if(parent>=0) {
            ++changed;
            require(parent<i,"cyclic or forward parent");
            require(std::isfinite(lo[i]) && lo[i]==hi[i] && lo[parent]==hi[parent],"non-equality transformed");
            for(auto [j,v]:before[parent]) expected[j]-=t.alpha[i]*v;
            rhs-=t.alpha[i]*lo[parent];
            dual_original[parent]-=t.alpha[i]*dual_new[i];
        }
        for(auto it=expected.begin();it!=expected.end();) {
            if(it->second==0) it=expected.erase(it);else ++it;
        }
        require(after[i]==expected,"dense independent coefficient check failed");
        require(original->AL[i]==lo[i] && original->AU[i]==hi[i],"original RHS mutated");
        require(t.model->AL[i]==rhs && (parent<0?t.model->AU[i]==hi[i]:t.model->AU[i]==rhs),"RHS mismatch");
    }
    for(int j=0;j<n;++j) require(t.model->c[j]==c[j] && t.model->l[j]==l[j] && t.model->u[j]==u[j],"objective/bounds changed");
    for(int i=0;i<m;++i) {
        for(auto [j,v]:before[i]) at_original[j]+=(long double)v*dual_original[i];
        for(auto [j,v]:after[i]) at_new[j]+=(long double)v*dual_new[i];
    }
    require(at_original==at_new,"postsolve adjoint identity failed");
    std::vector<double> recovered(dual_new.begin(),dual_new.end());
    HPRLP_results result{};result.y=recovered.data();
    require(rs::postsolve(stage,&result,test_backend,0),"actual postsolve failed");
    for(int i=0;i<m;++i) require(recovered[i]==dual_original[i],"actual postsolve disagrees with adjoint");
    if(expected_changed>=0) require(changed==expected_changed,"unexpected trigger count");
    std::cout<<"REVIEW_TEST name="<<name<<" max_chain="<<limit<<" changed="<<changed<<" PASS\n";
    ++total_tests;free_model(original);
}
static LP_info_cpu* solver_fixture() {
    std::vector<int> ptr{0},ids;std::vector<double> values;
    for(int length:{16,32,48}) {for(int j=0;j<length;++j) {ids.push_back(j);values.push_back(1);}ptr.push_back(ids.size());}
    std::vector<double> b(3,1),l(48,0),u(48,INFINITY),c(48,2);c[0]=1;
    return create_model_from_arrays(3,48,ids.size(),ptr.data(),ids.data(),values.data(),b.data(),b.data(),l.data(),u.data(),c.data(),false);
}
static void solver_checks(bool device_faults) {
    auto* original=solver_fixture();require(original,"solver fixture failed");
    for(const char* mode:{"off","cpu","gpu"}) {
        setenv("HPRLP_ROW_SPARSIFY",mode,1);
        HPRLP_parameters p;p.use_presolve=false;p.presolver=HPRLP_PRESOLVER_NONE;p.print_debug_info=false;p.stop_tol=1e-8;p.time_limit=10;
        auto result=solve(original,&p);auto check=rs::validate_original(original,result);
        require(std::string(result.status)=="OPTIMAL" && check.passed(1e-8),"solver/postsolve convergence check failed");
        require(std::abs(check.summary.primal_objective-1)<1e-7,"wrong known optimum");
        if (std::string(mode)=="cpu") {
            auto check_status=[&](const char* start,double residual,double gap,bool valid,const char* want){
                auto r=result;
                std::strcpy(r.status,start);
                r.residuals=residual;
                r.gap=gap;
                hprlp_guard_optimum(r,original->m,p.stop_tol,valid);
                require(!std::strcmp(r.status,want) && r.x==result.x && r.y==result.y && r.z==result.z,
                        "wrong original status or diagnostic owner");
            };
            check_status("OPTIMAL",p.stop_tol,0.,true,"OPTIMAL");
            check_status("OPTIMAL",std::nextafter(p.stop_tol,INFINITY),0.,true,"POSTSOLVE_FAILED");
            check_status("OPTIMAL",0.,NAN,true,"POSTSOLVE_FAILED");
            check_status("OPTIMAL",0.,0.,false,"POSTSOLVE_FAILED");
            check_status("OPTIMAL",0.,0.,true,"OPTIMAL");
            for(const auto* status:{"ITER_LIMIT","TIME_LIMIT","PRIMAL_INFEASIBLE","DUAL_INFEASIBLE"})
                check_status(status,INFINITY,INFINITY,false,status);
            std::cout<<"POSTSOLVE_STATUS_GUARD PASS\n";
        }
        free(result.x);free(result.y);free(result.z);
        p.max_iter=1;result=solve(original,&p);
        require(std::string(result.status)=="ITER_LIMIT","iteration limit lost during postsolve");
        free(result.x);free(result.y);free(result.z);
        p.max_iter=INT32_MAX;p.time_limit=1e-12;result=solve(original,&p);
        require(std::string(result.status)=="TIME_LIMIT","time limit lost during postsolve");
        free(result.x);free(result.y);free(result.z);
    }
    unsetenv("HPRLP_ROW_SPARSIFY");
    for(auto backend:{rs::Backend::Cpu,rs::Backend::Gpu}) {
        for(int fault=0;fault<6;++fault) {
            auto* malformed=solver_fixture();auto* a=malformed->A;
            const int k=16+7;
            if(fault==0) std::swap(a->colIndex[k],a->colIndex[k+1]);
            if(fault==1) a->colIndex[k]=a->colIndex[k-1];
            if(fault==2) a->value[k]=INFINITY;
            if(fault==3) a->value[k]=NAN;
            if(fault==4) a->colIndex[k]=malformed->n;
            if(fault==5) a->colIndex[k]=-1;
            rs::Options options;options.backend=backend;
            auto rejected=rs::presolve(malformed,options);
            require(rejected.model()==malformed && rejected.edges.empty(),
                    "invalid merge input was transformed");
            free_model(malformed);
        }
    }
    std::cout<<"INVALID_CSR_COEFFICIENT_CHECKS PASS\n";
    for(auto budget:{0,1}) {
        rs::Options options;options.backend=rs::Backend::Gpu;
        if(budget==0) options.max_candidates=1;else options.max_pair_entries=1;
        auto stage=rs::presolve(original,options);
        require(stage.model()==original && !stage.changed() && stage.gpu_used,"GPU budget fallback did not reuse the source");
    }
    // Exercise the 64-bit offset representation without a multi-billion-entry allocation.
    auto* matrix=original->A;matrix->rowPtr64=(std::int64_t*)std::malloc(4*sizeof(std::int64_t));
    for(int i=0;i<4;++i) matrix->rowPtr64[i]=matrix->rowPtr[i];
    free(matrix->rowPtr);matrix->rowPtr=nullptr;
    rs::Options options;options.backend=rs::Backend::Gpu;
    auto wide=rs::presolve(original,options);
    require(wide.changed() && wide.new_nnz==48,"64-bit-offset stage failed");
    if(device_faults) {
    options.device=INT32_MAX;
    auto skipped=rs::presolve(original,options);
    require(skipped.model()==original && skipped.reason=="fallback" && skipped.edges.empty(),
            "device failure did not preserve the source model");
    cudaGetLastError();
    std::vector<double> recovered{1,2,3},expected=recovered;
    for(auto edge:wide.edges) expected[edge.parent]-=edge.alpha*recovered[edge.row];
    HPRLP_results fallback{};fallback.y=recovered.data();
    require(rs::postsolve(wide,&fallback,rs::Backend::Gpu,INT32_MAX) && recovered==expected,
            "device recovery failure did not use exact CPU fallback");
    cudaGetLastError();
        std::cout<<"DEVICE_FAULT_FALLBACK_CHECKS PASS\n";
    } else std::cout<<"DEVICE_FAULT_FALLBACK_CHECKS SKIP (memory-only sanitizer run)\n";
    HPRLP_results bad{};std::vector<double> x(48),y(3),z(48);bad.x=x.data();bad.y=y.data();bad.z=z.data();
    require(!rs::validate_original(original,bad).passed(1e-6),"invalid solution certified");
    free_model(original);
    std::cout<<"SOLVER_BOUNDARY_BUDGET_WIDE_CHECKS PASS\n";
}
int main(int argc,char** argv) {
    try {
        int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0) return 77;
        for(auto backend:{rs::Backend::Cpu,rs::Backend::Gpu}) {
        test_backend=backend;
        test("positive_exact_half",{prefix(16),prefix(32)},{1,1},{1,1},INT32_MAX,1);
        auto negative=prefix(16,-1);for(int j=16;j<32;++j) negative[j]=1;
        test("negative_alpha",{prefix(16),negative},{1,-1},{1,-1},INT32_MAX,1);
        auto unequal=prefix(32);unequal[7]=2;
        test("shared_mismatch_rejected",{prefix(16),unequal},{1,1},{1,1},INT32_MAX,0);
        test("unsafe_rhs_rejected",{prefix(16),prefix(32)},{1,3},{1,3},INT32_MAX,0);
        test("zero_rhs_copy",{prefix(16),prefix(32)},{0,3},{0,3},INT32_MAX,1);
        test("zero_rhs_negation",{prefix(16),prefix(32)},{3,0},{3,0},INT32_MAX,1);
        test("inequality_target_unchanged",{prefix(16),prefix(32)},{1,-INFINITY},{1,1},INT32_MAX,0);
        test("inequality_source_unchanged",{prefix(16),prefix(32)},{-INFINITY,1},{1,1},INT32_MAX,0);
        test("short_rows_unchanged",{prefix(8),prefix(15)},{1,1},{1,1},INT32_MAX,0);
        test("empty_replacement_rejected",{prefix(16),prefix(16)},{1,1},{1,1},INT32_MAX,0);
        auto partial=prefix(5);for(int j=30;j<45;++j) partial[j]=1;
        test("fill_in_rejected",{prefix(16),partial},{1,1},{1,1},INT32_MAX,0);
        test("no_candidate_unchanged",{prefix(16),prefix(32,1,40)},{1,1},{1,1},INT32_MAX,0);
        std::vector<Row> chain;for(int i=0;i<40;++i) {auto row=prefix(16);row[32+i]=1;chain.push_back(row);}
        std::vector<double> rhs(40,1);
        test("chain_unlimited",chain,rhs,rhs,INT32_MAX,39);
        test("chain_16",chain,rhs,rhs,16,37);
        test("chain_1",chain,rhs,rhs,1,20);
        std::mt19937 rng(20261018);
        for(int run=0;run<64;++run) {
            std::vector<Row> a;std::vector<double> b;
            for(int i=0;i<50;++i) {
                double sign=(rng()%2)?1:-1;auto row=prefix(16,sign);
                row[32+i]=sign;
                if(rng()%5==0) row[3]*=2;
                a.push_back(row);b.push_back(sign);
            }
            test("seeded_mixed_"+std::to_string(run),a,b,b,run%2?16:INT32_MAX);
        }
        }
        unsetenv("ROWSPARSE_MAX_CHAIN");
        const bool algebra_only=argc==2 && std::string(argv[1])=="--algebra-only";
        require(argc==1 || algebra_only ||
                (argc==2 && std::string(argv[1])=="--skip-device-faults"),"unknown test option");
        if(!algebra_only) solver_checks(argc==1);
        else std::cout<<"SOLVER_CHECKS SKIP (algebra-only race instrumentation)\n";
        std::cout<<"REVIEW_TEST_SUMMARY passed="<<total_tests<<" failed=0\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"REVIEW_TEST_FAILED "<<e.what()<<'\n';return 1;}
}
