#include "../../src/reporting/ihpr_console.hpp"
using namespace ihpr_console;
int main(int argc,char **argv){
    // Invented zero-offset values for a renderer test. No model is solved.
    Console c("synthetic.mps",1e-6,1000,nullptr,Options::env(),stdout);
    c.original={512000,1024000,8192000};c.reduced={480000,960000,7168000};
    c.family="Convex QP";c.quadratic=true;c.algorithm="HPR + Newton correction";
    c.device=label("SYNTHETIC HOST TEST");
    Result r;
    r.status=argc>1?argv[1]:"OPTIMAL";
    r.examined=r.candidate=true;r.passed=same(r.status,"OPTIMAL");
    r.hpr=500;r.newton=3;r.peak=2.14;
    auto metrics=[](double rp,double ap,double rd,double ad,double p,double d){
        return Values{rp,ap,rd,ad,p,d,std::fabs(p-d)/(1+std::fmax(std::fabs(p),std::fabs(d)))};
    };
    r.v=metrics(2.85e-8,1.71e-5,1.37e-8,2.74e-6,10000.0004,9999.99960);
    c.solve=.7637;
    if(argc>2){
        if(same(argv[2],"proof")){r.witness.multiplier=1;r.witness.gap_lower=1;r.witness.row=3;}
        if(same(argv[2],"dual")){r.witness.direction=-1;r.witness.cost=-1;}
        if(same(argv[2],"native"))r.native=true;
        if(same(argv[2],"none")){r.examined=r.candidate=false;r.v={};c.solve=na;r.peak=na;}
        if(same(argv[2],"overflow"))r.v=metrics(1e-125,1e102,0,0,-1e-301,1e+105);
    }
    if(r.passed && r.examined){
        r.passed=std::fmax(r.v.gap,std::fmax(r.v.rp,r.v.rd))<=1e-6;
        if(!r.passed)r.status="POSTSOLVE_FAILED";
    }
    c.sample("HPR",0,metrics(.821,493,.953,191,15000,5000),.021);
    c.sample("HPR",100,metrics(2.37e-3,1.42,4.12e-3,.824,10100,9900),.180);
    c.sample("HPR",500,metrics(1.65e-5,.0099,3.28e-5,.00656,10000.1,9999.9),.620);
    c.sample("Newton",3,r.v,.734);
    c.sample("Newton",3,r.v,.734);
    c.note(Text("  Timing details (s)"));
    c.timer("Read",.124);c.timer("Upload",.032);c.timer("Presolve (included)",.0124);
    c.finish(r);
}
