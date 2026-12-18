// Host control test. Device math is substituted. The recognition predicate,
// handoff gate and method body are extracted from production by the test.
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstdio>
#include <string>
#include "../../include/ihpr/lp_diagnostics.hpp"
struct Matrix { long long numElements; };
struct LP_info_cpu { int m,n; Matrix *A; };
struct LP_info_gpu { int m,n; };
struct HPRLP_results { int published=0; double incumbent=17; };
struct HPRLP_solution_summary {
 bool valid=false;
 double primal_residual=0,dual_residual=0,objective_gap=0;
 HPRLP_lifted lifted{};
};
static int failure,live;
static std::string trace;
namespace ihpr_device {
template<class T> struct Buffer {
  T data=0,*p=&data;
  explicit Buffer(int){++live;}
  ~Buffer(){--live;}
};
}
namespace ihpr_path {
#include "plausible.inc"
struct Workspace { bool init(const LP_info_gpu&){trace+='I';return failure!=1;} };
namespace master {
struct PriceNewton {
 bool prepare(Workspace&){trace+='P';return failure!=2;}
 bool iterate(Workspace&){trace+='N';return failure!=3;}
 bool recover(Workspace&,double*x,double*y,double*z){
     trace+='R';*x=1;*y=2;*z=3;return failure!=4;
 }
};
}
}
namespace hprlp::row_sparsify {
struct Validation {
 HPRLP_solution_summary summary;
 double cone_violation=0,complementarity=0;
 bool passes_primal_dual_gap(double)const;
 bool passed(double)const;
};
#include "gate.inc"
Validation validate_device(const LP_info_gpu*,double*x,double*y,double*z){
 assert(*x==1&&*y==2&&*z==3);
 trace+='V';
 Validation v{};
 v.summary.valid=failure!=5;
 v.summary.lifted.valid=v.summary.valid && failure!=7;
 v.summary.lifted.eta_gap=failure==6 ? std::nextafter(1e-6,1.) : 1e-6;
 if(failure==7)v.cone_violation=1.e-30;
 return v;
}
}
namespace ihpr_cert {
void publish(HPRLP_results&r,const HPRLP_solution_summary&s,const double*x,const double*y,const double*z,int,int){
 trace+='C'; assert(s.valid&&*x==1&&*y==2&&*z==3);++r.published;r.incumbent=*x;
}
}
#include "method.inc"
int main(){
 Matrix a{32};LP_info_cpu cpu{8,15,&a};assert(!ihpr_path::plausible(&cpu));
 cpu.n=16; assert(ihpr_path::plausible(&cpu)); a.numElements=129;assert(!ihpr_path::plausible(&cpu));
 const char *expected[]={"IPNRVC","I","IP","IPN","IPNR","IPNRV","IPNRV","IPNRV","IPNRV"};
 for(failure=0;failure<9;++failure){
  trace.clear();HPRLP_results out;HPRLP_solution_summary trial;LP_info_gpu raw{8,16};
  bool ok=ihpr_cert::separable_paths(raw,failure==8?9.9e-7:1.e-6,out,trial);
  assert(ok==(failure==0)&&out.published==ok&&out.incumbent==(ok?1:17)&&live==0);
  assert(trace==expected[failure]);
  std::printf("case %d %s published %d incumbent %.0f live %d\n",failure,trace.c_str(),out.published,out.incumbent,live);
 }
}
