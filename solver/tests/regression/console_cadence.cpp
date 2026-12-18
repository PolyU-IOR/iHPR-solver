// Deterministic host-only display controls. No device or sleeping.
#include "../../src/reporting/ihpr_console.hpp"
#include <cassert>
using namespace ihpr_console;
int main(int argc,char **argv){
    Console c("example.mps",1e-6,1000,nullptr,Options::env(),stdout);
    c.device=label("SYNTHETIC HOST TEST");
    c.family="Convex QP";
    c.original=c.reduced={9,4,15,0};
    Result r;
    r.status="OPTIMAL";r.examined=r.passed=true;
    r.v={1e-9,1e-5,2e-9,2e-4,100.00000303,100,3e-8};
    r.trials=60;r.linear=199;r.factors=14;
    assert(next_row("HPR",LLONG_MAX-1)==LLONG_MAX);
    assert(next_row("Newton",LLONG_MAX-1)==LLONG_MAX);
    assert(next_row("HPR",1000000)==2000000);
    assert(next_row("HPR",100001)==200000);
    assert(next_row("HPR",99999)==100000);
    if(argc>1&&same(argv[1],"gap")){
        // Time jumps by 10 s and then 900 s without crossing a milestone.
        c.sample("HPR",0,r.v,0);c.sample("HPR",1,r.v,10);
        c.sample("HPR",2,r.v,910);c.sample("HPR",3,r.v,911);
        c.sample("Newton",21,r.v,912);c.sample("Newton",22,r.v,950);
        c.sample("Newton",23,r.v,973);c.sample("Newton",23,r.v,980);
        r.hpr=3;r.newton=23;c.solve=980;
    }else if(argc>1&&same(argv[1],"screen")){
        for(int k=1;k<=115;++k){
            c.first_order(k,0);
            if(k==100||k==115)c.sample("HPR",k,r.v,.001*k);
        }
        for(int j=1;j<=27;++j){
            c.correction(115+j,j);
            if(j==2||j==25||j==27)c.sample("Newton",j,r.v,.2+.001*j);
        }
        r.hpr=115;r.newton=27;c.solve=.3;
    }else if(argc>1&&same(argv[1],"resumed")){
        c.sample("HPR",0,r.v,.02);c.sample("HPR",48,r.v,.03);
        c.restart(48,"test");
        c.sample("HPR",96,r.v,.04);c.sample("HPR",104,r.v,.05);
        c.sample("HPR",200,r.v,.06);c.sample("HPR",227,r.v,.07);
        c.sample("Newton",1,r.v,.08);c.sample("Newton",2,r.v,.09);
        change("retry");
        {Offsets off(227,2);
         observe("HPR",0,r.v);observe("HPR",73,r.v);observe("HPR",76,r.v);
         observe("Newton",1,r.v);observe("Newton",2,r.v);}
        assert(!c.hpr_base&&!c.newton_base);
        r.hpr=303;r.newton=4;c.solve=.2;
    }else{
        for(int k=0;k<=200013;++k)c.sample("HPR",k,r.v,k*.001);
        for(int k=1;k<=1241;++k)c.sample("Newton",k,r.v,201+k*.001);
        for(int k=1;k<=114;++k)c.sample("IPM",k,r.v,203+k*.001);
        r.hpr=200013;r.newton=1241;r.interior=114;c.solve=204;
    }
    c.trial("yes",1.,1.,19,1e-9);
    c.note(Text("  Regularization 1.0e-06"));
    c.finish(r);c.finish(r);
}
