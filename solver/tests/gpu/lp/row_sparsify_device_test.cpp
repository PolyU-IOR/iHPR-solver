#include "../../../src/lp/state/solver.hpp"
#include "../../../src/lp/presolve/row_sparsify_device.h"
#include "../../../src/lp/state/preprocessing/preprocess.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace rs=hprlp::row_sparsify;
void require(bool ok,const char* what) {if(!ok) throw std::runtime_error(what);}
void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
struct DeviceModel {LP_info_gpu m{};~DeviceModel() {free_lp_info_on_error(&m);}};
struct Vector {
    double* p=nullptr;
    explicit Vector(const std::vector<double>& v) {check(cudaMalloc(&p,v.size()*sizeof(double)));check(cudaMemcpy(p,v.data(),v.size()*sizeof(double),cudaMemcpyHostToDevice));}
    ~Vector() {if(p) cudaFree(p);}
    void get(std::vector<double>& v) {check(cudaMemcpy(v.data(),p,v.size()*sizeof(double),cudaMemcpyDeviceToHost));}
};
using Host=std::unique_ptr<LP_info_cpu,rs::ModelDeleter>;
Host prefix_model(int short_rows=0,bool distinct=false) {
    int n=std::max(48,short_rows+2);std::vector<int> ptr{0},ids;std::vector<double> values;
    for(int i=0;i<short_rows;++i) {ids.push_back(i);values.push_back(1);ptr.push_back(ids.size());}
    for(int length:{16,32,48}) {
        for(int j=0;j<length;++j) {ids.push_back(distinct?(j+length)%n:j);values.push_back(1);}ptr.push_back(ids.size());
    }
    int m=ptr.size()-1;std::vector<double> b(m,1),l(n,0),u(n,INFINITY),c(n,0);
    for(int j=0;j<48;++j) c[j]=(j<16?3:j<32?2:1)+(j!=0);
    return Host(create_model_from_arrays_with_obj_constant(m,n,ids.size(),ptr.data(),ids.data(),values.data(),b.data(),b.data(),l.data(),u.data(),c.data(),17.5,false));
}
void policy_and_offset_cases() {
    unsetenv("HPRLP_ROW_SPARSIFY");unsetenv("HPRLP_ROW_SPARSIFY_MAX_CHAIN");
    require(rs::environment_options(0).backend==rs::Backend::Gpu,"GPU policy is not default on");
    for(const char* mode:{"off","0","false","invalid"}) {
        setenv("HPRLP_ROW_SPARSIFY",mode,1);
        require(rs::environment_options(0).backend==rs::Backend::Off,"explicit disable rejected");
    }
    setenv("HPRLP_ROW_SPARSIFY","cpu",1);
    require(rs::environment_options(0).backend==rs::Backend::Cpu,"CPU reference selection lost");
    unsetenv("HPRLP_ROW_SPARSIFY");
    auto host=prefix_model();
    for(int width:{4,8}) {
        auto* p=rs::upload_checked_offsets(host->A,width);check(cudaFree(p));
        auto saved=host->A->rowPtr[1];host->A->rowPtr[1]=-1;
        bool rejected=false;
        try {p=rs::upload_checked_offsets(host->A,width);check(cudaFree(p));} catch(const std::exception&) {rejected=true;}
        host->A->rowPtr[1]=saved;require(rejected,"GPU offset certificate accepted negative position");
    }
    std::cout<<"DEVICE_POLICY_OFFSET_CERTIFICATE PASS\n";
}
void pointer_cases() {
    rs::Options options;options.backend=rs::Backend::Gpu;
    for(int mode=0;mode<4;++mode) {
        auto host=prefix_model(mode==0?8000:0);DeviceModel device;rs::upload_raw_device(host.get(),&device.m);
        auto* matrix=device.m.A;auto* values=matrix->value;auto* bounds=device.m.AL;
        auto selected=options;
        if(mode==1) selected.max_candidates=1;
        if(mode==2) selected.max_pair_entries=1;
        if(mode==3) selected.min_gain=0.9;
        auto stage=rs::presolve_device(&device.m,selected);
        require(!stage.changed() && device.m.A==matrix && device.m.A->value==values && device.m.AL==bounds,"skip changed device pointers");
        require(stage.report.reason==(mode==1?"screen_budget":mode==2?"pair_budget":"low_gain"),"wrong device gate");
    }
    auto host=prefix_model();
    // Make all stored rows too short for eligibility without changing values.
    host->A->rowPtr[1]=8;host->A->rowPtr[2]=16;host->A->rowPtr[3]=24;host->A->numElements=24;
    DeviceModel device;rs::upload_raw_device(host.get(),&device.m);auto* original=device.m.A;
    auto stage=rs::presolve_device(&device.m,options);
    require(!stage.changed() && device.m.A==original && stage.report.reason=="no_eligible_rows","short-row GPU filter failed");
    std::cout<<"DEVICE_POINTER_GATES PASS\n";
}
void recovery_case() {
    auto host=prefix_model();DeviceModel device;rs::upload_raw_device(host.get(),&device.m);
    rs::Options options;options.backend=rs::Backend::Gpu;
    auto stage=rs::presolve_device(&device.m,options);
    require(stage.changed() && device.m.A->numElements==48 && stage.report.changed_rows==2,"resident reduction failed");
    std::vector<double> x(48,0),y{3,2,1},z(48,1);x[0]=1;z[0]=0;
    Vector dx(x),dy(y),dz(z);
    auto gpu=rs::postsolve_device(stage,dx.p,dy.p,dz.p);dy.get(y);
    require(y==std::vector<double>({1,1,1}),"resident dual recovery failed");
    HPRLP_results result{};result.x=x.data();result.y=y.data();result.z=z.data();
    auto cpu=rs::validate_original(host.get(),result);
    require(gpu.passed(1e-12) && cpu.passed(1e-12),"known exact GPU KKT failed");
    require(gpu.summary.primal_objective==20.5 && gpu.summary.dual_objective==20.5,"objective constant lost");
    std::cout<<"DEVICE_RECOVERY_KKT PASS\n";
}
void metric_cases() {
    for(int run=0;run<16;++run) {
        int m=5,n=64;std::vector<int> ptr{0},ids;std::vector<double> a;
        for(int i=0;i<m;++i) {for(int j=i;j<i+20;++j) {ids.push_back(j);a.push_back((j%3-1)*0.5+0.25);}ptr.push_back(ids.size());}
        std::vector<double> al(m),au(m),l(n),u(n),c(n),x(n),y(m),z(n);
        for(int i=0;i<m;++i) {al[i]=(i+run)%3?-2:-INFINITY;au[i]=(i+run)%4?3:INFINITY;y[i]=(i-2)*0.3;}
        for(int j=0;j<n;++j) {l[j]=(j+run)%3?-1:-INFINITY;u[j]=(j+run)%4?2:INFINITY;c[j]=(j%7-3)*0.2;x[j]=(j%11-5)*0.25;z[j]=(j%9-4)*0.15;}
        Host host(create_model_from_arrays_with_obj_constant(m,n,ids.size(),ptr.data(),ids.data(),a.data(),al.data(),au.data(),l.data(),u.data(),c.data(),run*13.,false));
        DeviceModel device;rs::upload_raw_device(host.get(),&device.m);Vector dx(x),dy(y),dz(z);
        auto gpu=rs::validate_device(&device.m,dx.p,dy.p,dz.p);
        HPRLP_results r{};r.x=x.data();r.y=y.data();r.z=z.data();auto cpu=rs::validate_original(host.get(),r);
        require(gpu.summary.valid==cpu.summary.valid,"GPU validation validity mismatch");
        auto near=[](double p,double q) {return std::abs(p-q)<=1e-11*(1+std::max(std::abs(p),std::abs(q)));};
        require(near(gpu.summary.primal_residual,cpu.summary.primal_residual) && near(gpu.summary.dual_residual,cpu.summary.dual_residual)
             && near(gpu.summary.objective_gap,cpu.summary.objective_gap) && near(gpu.cone_violation,cpu.cone_violation)
             && near(gpu.complementarity,cpu.complementarity) && near(gpu.summary.primal_objective,cpu.summary.primal_objective)
             && near(gpu.summary.dual_objective,cpu.summary.dual_objective),"GPU raw KKT disagrees with long-double CPU reference");
        if(run==0) {x[0]=NAN;Vector bad(x);require(!rs::validate_device(&device.m,bad.p,dy.p,dz.p).summary.valid,"GPU certified NaN vector");}
    }
    std::cout<<"DEVICE_RAW_KKT_REFERENCE cases=16 PASS\n";
}
void primal_dual_gap_case() {
    int ptr[]{0, 1, 2, 3}, ids[]{0, 0, 0};
    double a[]{1, 1, 1}, al[]{0, 2, -INFINITY}, au[]{INFINITY, INFINITY, 1e8};
    double l[]{-INFINITY}, u[]{INFINITY}, c[]{2};
    Host host(create_model_from_arrays(3, 1, 3, ptr, ids, a, al, au, l, u, c, false));
    // The first two rows give cancelling gap contributions, while the large
    // third RHS keeps the normalized primal violation within tolerance.
    std::vector<double> x{1}, y{1, 1, 0}, z{0};
    HPRLP_results result{};
    result.x=x.data();result.y=y.data();result.z=z.data();
    DeviceModel device;rs::upload_raw_device(host.get(),&device.m);
    Vector dx(x),dy(y),dz(z);
    const auto cpu=rs::validate_original(host.get(),result);
    const auto gpu=rs::validate_device(&device.m,dx.p,dy.p,dz.p);
    constexpr double tolerance=1e-6;
    for (const auto* validation : {&cpu, &gpu}) {
        require(validation->complementarity > tolerance && validation->passes_primal_dual_gap(tolerance),
                "complementarity changed the final primal/dual/gap check");
        require(!validation->passed(tolerance),"full diagnostics missed complementarity");
        require(!validation->passes_primal_dual_gap(1e-10),"primal violation was ignored");
    }
}
void metric_overflow_cases() {
    for(int which=0;which<3;++which) {
        std::vector<int> ptr{0,1},ids{0};
        std::vector<double> a{1},al{-INFINITY},au{INFINITY},l{1},u{2},c{1e308};
        std::vector<double> x{1.7},y{0},z{1e308};
        if(which==1) {
            // Finite stationarity error / overflowed cost norm used to be zero.
            al[0]=au[0]=0;l[0]=-INFINITY;u[0]=INFINITY;
            c[0]=1e155;x[0]=0;y[0]=9e154;z[0]=0;
        } else if(which==2) {
            // Finite row error / overflowed RHS norm used to be zero.
            al[0]=au[0]=1e155;l[0]=-INFINITY;u[0]=INFINITY;
            c[0]=0;x[0]=9e154;y[0]=z[0]=0;
        }
        Host h(create_model_from_arrays(1,1,1,ptr.data(),ids.data(),a.data(),al.data(),au.data(),l.data(),u.data(),c.data(),false));
        DeviceModel d;rs::upload_raw_device(h.get(),&d.m);Vector dx(x),dy(y),dz(z);
        auto gpu=rs::validate_device(&d.m,dx.p,dy.p,dz.p);
        // Analytic relative violations are 7/27 (gap/complementarity), 1/10
        // (stationarity), and 1/10 (row feasibility), respectively.
        require(!gpu.summary.valid && !gpu.passed(1e-6),"GPU certified an overflowed KKT normalization");
    }
    std::cout<<"DEVICE_RAW_KKT_OVERFLOW_REJECTION cases=3 PASS\n";
}
bool partial_dictionary(LP_info_gpu* d) {
    check(cudaMalloc(&d->coefficient_dictionary,4*1024*1024));
    d->has_original_coefficient_dictionary=true;d->coefficient_dictionary_size=1;
    return true;
}
bool partial_operator_failure(LP_info_gpu* d) {
    d->signed_unit_operator=new HPRLP_signed_unit_operator_gpu{};
    check(cudaMalloc(&d->signed_unit_operator->A_entries_u32,4*1024*1024));
    d->unit_coltile=new HPRLP_unit_coltile_gpu{};
    check(cudaMalloc(&d->unit_coltile->local_cols,4*1024*1024));
    throw std::bad_alloc();
}
bool real_metadata_oom(LP_info_gpu*) {
    std::size_t available=0,total=0;check(cudaMemGetInfo(&available,&total));void* impossible=nullptr;
    auto status=cudaMalloc(&impossible,total+1024*1024);
    if(impossible) cudaFree(impossible);
    require(status==cudaErrorMemoryAllocation,"real OOM injection did not fail as expected");
    throw std::runtime_error("expected optional metadata allocation OOM");
}
void metadata_failure_cases(bool real_oom) {
    auto host=prefix_model();DeviceModel device;rs::upload_raw_device(host.get(),&device.m);
    auto* a=device.m.A;auto* cost=device.m.c;auto* bounds=device.m.AL;
    rs::prepare_resident_model_with_builders(&device.m,partial_dictionary,
                                             real_oom?real_metadata_oom:partial_operator_failure);
    check(cudaDeviceSynchronize());std::size_t before=0,total=0;check(cudaMemGetInfo(&before,&total));
    for(int k=0;k<(real_oom?1:32);++k) {
        rs::prepare_resident_model_with_builders(&device.m,partial_dictionary,
                                                 real_oom?real_metadata_oom:partial_operator_failure);
        require(device.m.A==a && device.m.c==cost && device.m.AL==bounds && device.m.AT,
                "optional metadata failure modified mandatory model");
        require(!device.m.has_original_coefficient_dictionary && !device.m.coefficient_dictionary &&
                !device.m.signed_unit_operator && !device.m.unit_coltile,
                "failed metadata was committed");
    }
    check(cudaDeviceSynchronize());std::size_t after=0;check(cudaMemGetInfo(&after,&total));
    require(before<=after+1024*1024,"optional metadata rollback leaked GPU memory");
    std::vector<double> x(48,0),y(3,1),z(48,1);x[0]=1;z[0]=0;
    Vector dx(x),dy(y),dz(z);
    require(rs::validate_device(&device.m,dx.p,dy.p,dz.p).passed(1e-12),
            "general GPU model invalid after metadata rollback");
    std::cout<<"DEVICE_OPTIONAL_METADATA_ROLLBACK real_oom="<<real_oom<<" PASS\n";
}
void invalid_solver_case() {
    auto host=prefix_model();host->c[0]=NAN;
    HPRLP_parameters p;p.use_presolve=false;p.presolver=HPRLP_PRESOLVER_NONE;
    p.print_debug_info=false;p.max_iter=1;p.time_limit=10;
    setenv("HPRLP_ROW_SPARSIFY","gpu",1);
    auto r=solve(host.get(),&p);unsetenv("HPRLP_ROW_SPARSIFY");
    bool rejected=std::string(r.status)!="OPTIMAL";
    free(r.x);free(r.y);free(r.z);
    require(rejected,"GPU solver accepted nonfinite cost");
    std::cout<<"DEVICE_SOLVER_NONFINITE_REJECTION PASS\n";
}
void price_recovery_cases() {
    // x0 <= 0, x1 <= 1000*x0, 100*x1+x2-5*x3 = 1, min x2.
    // The returned row price is valid, but both x1 and x3 need new prices.
    for (int test=0; test<3; ++test) {
        int ptr[]={0,1,3,6}, ids[]={0,0,1,1,2,3};
        double v[]={1.,-1000.,1.,100.,1.,test==1 ? 5. : -5.};
        double al[]={-INFINITY,-INFINITY,1.}, au[]={0.,0.,1.};
        double l[]={0.,0.,0.,0.},u[]={INFINITY,INFINITY,INFINITY,1.},c[]={0.,0.,1.,0.};
        Host host(create_model_from_arrays_with_obj_constant(3,4,6,ptr,ids,v,al,au,l,u,c,0.,false));
        require(host && host->n==4 && host->m==3,"fixture was altered");
        DeviceModel device;
        rs::upload_raw_device(host.get(),&device.m);
        std::vector<double> x{test==2 ? 1.e-14 : 0.,0.,1.,0.},y{0.,0.,1.},z(4,0.);
        auto old_y=y,old_z=z;
        Vector dx(x),dy(y),dz(z);
        auto pre=rs::validate_device(&device.m,dx.p,dy.p,dz.p);
        require(pre.summary.valid && pre.summary.dual_residual>1.,"missing severe residual");
        bool changed=ihpr_zero_price::reconstruct(device.m,dx.p,dy.p,dz.p,pre,1.e-6);
        dy.get(y); dz.get(z);
        HPRLP_results result{};result.x=x.data();result.y=y.data();result.z=z.data();
        auto cpu=rs::validate_original(host.get(),result);
        if (test==0)
            require(changed && z[3]==5. && pre.passed(1.e-6) && cpu.passed(1.e-6),
                    "joint recovery failed");
        if (test==1)
            require(changed && z[3]==0. && !pre.passed(1.e-6) && !cpu.passed(1.e-6),
                    "support loss accepted");
        if (test==2)
            require(!changed && y==old_y && z==old_z,"failed lift modified prices");
    }
    std::cout<<"DEVICE_PRICE_RECOVERY PASS\n";
}
int main(int argc,char** argv) {
    try {
        int n=0;if(cudaGetDeviceCount(&n)!=cudaSuccess || n==0) return 77;
        if(argc==2 && std::string(argv[1])=="--price-recovery"){price_recovery_cases();return 0;}
        if(argc>1) {metadata_failure_cases(true);return 0;}
        metadata_failure_cases(false);policy_and_offset_cases();pointer_cases();recovery_case();metric_cases();
        primal_dual_gap_case();metric_overflow_cases();invalid_solver_case();price_recovery_cases();
        std::cout<<"DEVICE_ROW_TESTS PASS\n";return 0;
    } catch(const std::exception& e) {std::cerr<<"DEVICE_ROW_TESTS FAIL "<<e.what()<<'\n';return 1;}
}
