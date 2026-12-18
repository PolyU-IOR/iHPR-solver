#include "gpu_preprocessor/lp/presolve/gpu_postsolve.hpp"
#include "gpu_preprocessor/lp/presolve/device_recovery.hpp"
#include "gpu_preprocessor/lp/folding/folding.hpp"
#include "gpu_preprocessor/lp/presolve/transpose64.hpp"
#include <cuda_runtime.h>
#include <cuda.h>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace gp=gpu_preprocessor::lp::presolve;
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class T> T* upload(std::vector<T> h){T* d=nullptr;check(cudaMalloc(&d,sizeof(T)*h.size()));check(cudaMemcpy(d,h.data(),sizeof(T)*h.size(),cudaMemcpyHostToDevice));return d;}
std::vector<double> download(double* d){std::vector<double> h(6);check(cudaMemcpy(h.data(),d,48,cudaMemcpyDeviceToHost));return h;}
struct Fixture {
 gp::LPInfoGpu lp{};gp::PresolveRecordGpu record{};double* x=nullptr;
 std::vector<double> initial;
 Fixture(bool active=false,bool infeasible=false,double error=1e-5){
  lp.A={2,6,10,upload<NnzOffset>({0,4,10}),upload<int>({0,1,3,4,0,1,2,3,4,5}),upload<double>({1,-1,-1,1,1,1,-1,-1,-1,1})};
  lp.AL=upload<double>({0,0});lp.AU=upload<double>({0,0});lp.c=upload<double>({1,1,1,1,1,1});
  std::vector<double> l(6,100),u(6,110);initial={100.3,100.3,100.6+error,100,100,100};
  if(active)for(int i:{0,1,3,4})l[i]=u[i]=initial[i];
  if(infeasible)l=u=initial;
  lp.l=upload(l);lp.u=upload(u);x=upload(initial);
  record.n0=6;record.m0=2;record.device=std::make_shared<gp::DeviceRecoveryState>();
  gp::DeviceRecoveryGroup g;
  for(std::vector<int> v: {std::vector<int>{0,1,2},{3,4,5},{0,0,2},{3,3,5}}){gp::RecoveryArray<int> a;a.count=3;a.data=upload(v);g.ids.push_back(std::move(a));}
  for(int start:{0,3}){gp::RecoveryArray<double> a;a.count=3;a.data=upload(std::vector<double>(l.begin()+start,l.begin()+start+3));g.values.push_back(std::move(a));}
  record.device->piecewise_linear_reformulation_variable_pair.push_back(std::move(g));
 }
 ~Fixture(){for(void* p:{(void*)lp.A.rowPtr,(void*)lp.A.colVal,(void*)lp.A.nzVal,(void*)lp.AL,(void*)lp.AU,(void*)lp.c,(void*)lp.l,(void*)lp.u,(void*)x})cudaFree(p);}
 bool run(double tol=1e-6){return gp::polish_variable_pair_primal_gpu(x,record,lp,tol);}
};

// Two identical components force real folding after real pair aggregation.
// An inexact reduced vector must be corrected only after both inverses.
void startup_folding_pair_recovery() {
 namespace gf=gpu_preprocessor::lp::folding;
 struct Model {
  gp::LPInfoGpu lp{};
  Model() {
   lp.A={4,12,20,upload<NnzOffset>({0,4,10,14,20}),
     upload<int>({0,1,6,7,0,1,2,6,7,8,3,4,9,10,3,4,5,9,10,11}),
     upload<double>({1,-1,-1,1,1,1,-1,-1,-1,1,1,-1,-1,1,1,1,-1,-1,-1,1})};
   lp.AT=gp::transpose_csr64(lp.A);
   lp.AL=upload<double>({0,0,0,0});lp.AU=upload<double>({0,0,0,0});
   lp.l=upload(std::vector<double>(12,100));lp.u=upload(std::vector<double>(12,110));
   lp.c=upload(std::vector<double>(12,1));
  }
  ~Model() {for(void* p:{(void*)lp.A.rowPtr,(void*)lp.A.colVal,(void*)lp.A.nzVal,
    (void*)lp.AT.rowPtr,(void*)lp.AT.colVal,(void*)lp.AT.nzVal,
    (void*)lp.AL,(void*)lp.AU,(void*)lp.l,(void*)lp.u,(void*)lp.c})cudaFreeAsync(p,0);}
 } model;
 gp::PresolveParams params;
 params.enable_folding=true;params.max_iters=1;
 params.enable_column_domination=params.enable_two_row_variable_elimination=false;
 params.enable_zero_cost_product_variables=params.enable_piecewise_linear_reformulation_absolute_value=false;
 params.enable_infeasible_and_fixed_variables=params.enable_empty_columns=params.enable_empty_rows=false;
 params.enable_singleton_rows=params.enable_singleton_columns=false;
 params.enable_infeasible_and_redundant_rows=params.enable_bound_strengthening=false;
 params.enable_doubleton_equations=params.enable_dual_fix=false;
 params.enable_parallel_rows=params.enable_parallel_columns=false;
 params.piecewise_linear_reformulation_variable_pair_shifted_antipodal_min_pairs=1;
 params.piecewise_linear_reformulation_variable_pair_shifted_antipodal_probe_pairs=6;
 auto pipeline=gf::run_gpu_presolve_with_folding(model.lp,params,true,true);
 require(pipeline.startup && pipeline.startup_cols==8,"pair aggregation did not run before folding");
 require(pipeline.folding_applied && pipeline.folded_cols<8,"pair recovery test needs actual folding");
 require(pipeline.startup->summary.record.device->piecewise_linear_reformulation_variable_pair.size()==1,"original pair record missing");
 require(pipeline.presolve.record.device->piecewise_linear_reformulation_variable_pair.empty(),"pair record moved into Main coordinates");
 gp::export_recovery_record(pipeline.startup->summary.record);
 gp::export_recovery_record(pipeline.presolve.record);
 std::vector<double> original{100.3,100.3,100.60001,100.3,100.3,100.60001,100,100,100,100,100,100};
 std::vector<double> startup_x;
 for(int col:pipeline.startup->summary.record.col_red2org)startup_x.push_back(original[col]-100);
 auto map=gf::copy_map_to_host(pipeline.folding.map);
 auto folded_x=gf::fold_initial_vector(&startup_x,map.col_color_id,map.reduced_cols);
 std::vector<double> reduced_x;
 for(int col:pipeline.presolve.record.col_red2org)reduced_x.push_back(folded_x[col]);
 auto* x=upload(reduced_x);
 auto* y=upload(std::vector<double>(pipeline.presolve.reduced_rows,0));
 auto* z=upload(std::vector<double>(pipeline.presolve.reduced_cols,0));
 gp::free_gpu_presolve_reduced_lp(pipeline.presolve);
 auto raw=gf::postsolve_and_unfold_to_host(x,y,z,pipeline,&model.lp,0);
 auto residual=[](const std::vector<double>& v) {
  long double sum=0;
  for(int offset:{0,3}) {
   long double a=(long double)v[offset]-v[offset+6],b=(long double)v[offset+1]-v[offset+7],c=(long double)v[offset+2]-v[offset+8];
   sum+=(a-b)*(a-b)+(a+b-c)*(a+b-c);
  }
  return std::sqrt(sum);
 };
 require(residual(raw.x)>1e-6,"pipeline candidate unexpectedly feasible before correction");
 for(int repeat=0;repeat<2;++repeat) {
  auto fixed=gf::postsolve_and_unfold_to_host(x,y,z,pipeline,&model.lp,1e-6);
  require(residual(fixed.x)<1e-6,"original residual after Startup/folding correction");
  for(double value:fixed.x)require(value>=100 && value<=110,"corrected original bound");
  require(std::abs(fixed.x[0]-100.3)<1e-4,"fractional pair solution was not preserved");
 }
 std::vector<double> after(reduced_x.size());check(cudaMemcpy(after.data(),x,8*after.size(),cudaMemcpyDeviceToHost));
 require(after==reduced_x,"postsolve changed the reduced candidate");
 cudaFree(x);cudaFree(y);cudaFree(z);gf::free_folded_lp(pipeline.folding);
 std::cout<<"STARTUP_FOLDING_PAIR_PRIMAL_CORRECTION PASS\n";
}
int main(){
 // Retain the forward-compatibility driver in DT_NEEDED for this isolated test.
 if(cuInit(0)!=CUDA_SUCCESS){std::cerr<<"CUDA driver initialization failed\n";return 1;}
 int count=0;auto device_status=cudaGetDeviceCount(&count);
 if(device_status!=cudaSuccess||!count){std::cerr<<"GPU availability: "<<cudaGetErrorString(device_status)<<" count="<<count<<'\n';return device_status==cudaErrorNoDevice||device_status==cudaSuccess?77:1;}
 try {
  for(bool active:{false,true}) for(double tol:{1e-6,1e-9}) {
   Fixture f(active,false,std::min(1e-5,10*tol));require(f.run(tol),"fractional projection not accepted");auto x=download(f.x);
   long double d0=(long double)x[0]-x[3],d1=(long double)x[1]-x[4],d2=(long double)x[2]-x[5];
   require(std::hypot(d0-d1,d0+d1-d2)<tol,"original equality residual");
   require(std::abs(d0-0.3)<1e-4 && std::abs(d2-0.6)<1e-4,"fractional values rounded/moved too far");
   if(active)require(x[0]==f.initial[0]&&x[1]==f.initial[1]&&x[3]==f.initial[3]&&x[4]==f.initial[4],"active bounds moved");
   auto before=x;require(!f.run(tol),"already feasible solution polished again");require(download(f.x)==before,"already feasible solution changed");
  }
  {
   Fixture f(true);auto perturbed=f.initial;
   for(int j:{0,1})perturbed[j]=std::nextafter(perturbed[j],INFINITY);
   check(cudaMemcpy(f.x,perturbed.data(),sizeof(double)*perturbed.size(),cudaMemcpyHostToDevice));
   require(f.run(),"unfolding roundoff at an active endpoint rejected");auto fixed=download(f.x);
   require(fixed[0]==f.initial[0] && fixed[1]==f.initial[1],"active endpoint not restored exactly");
  }
  for(int mode=0;mode<10;++mode) {
   Fixture f(mode==9,mode==0,mode==1?0.1:1e-5);
   if(mode==2){double rhs=1;check(cudaMemcpy(f.lp.AU,&rhs,8,cudaMemcpyHostToDevice));}
   if(mode==3){double value=2;check(cudaMemcpy(f.lp.A.nzVal,&value,8,cudaMemcpyHostToDevice));}
   if(mode==4){int bad=3;check(cudaMemcpy(f.record.device->piecewise_linear_reformulation_variable_pair[0].ids[2].data,&bad,4,cudaMemcpyHostToDevice));}
   if(mode==5)f.record.device->piecewise_linear_reformulation_variable_pair[0].ids[0].count=2;
   if(mode==6)f.record.device.reset();
   if(mode==8){double upper=f.initial[0]+1e-7;check(cudaMemcpy(f.lp.u,&upper,8,cudaMemcpyHostToDevice));}
   require(!f.run(mode==7?0:mode==9?1e-9:1e-6),"unsupported or infeasible candidate accepted");
   require(download(f.x)==f.initial,"rejected projection changed the original candidate");
  }
  startup_folding_pair_recovery();
  check(cudaDeviceSynchronize());std::cout<<"PAIR_POSTSOLVE_FRACTIONAL_BOUNDS_REJECTION PASS\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
