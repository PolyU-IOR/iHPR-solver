#pragma once
// Host observer for the three command-line drivers. No device API, streams,
// allocations, solver callbacks or policy decisions belong in the renderer.
#include "../common/ihpr_clock.hpp"
#include "../../include/ihpr/version.h"
#include "../../include/ihpr/certificate.h"
#include <cmath>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#ifndef _WIN32
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace ihpr_console {
constexpr double na = std::numeric_limits<double>::quiet_NaN();
constexpr const char *dash = "—";
inline bool same(const char *a,const char *b){return a&&b&&!std::strcmp(a,b);}
inline int setting(const char *key,int fallback,int hi,int lo=0) {
    auto p=std::getenv(key);
    if(!p)return fallback;
    if(!*p||std::strspn(p,"0123456789")!=std::strlen(p))throw std::invalid_argument(key);
    auto n=std::strtoll(p,nullptr,10);
    if(n<lo||n>hi)throw std::invalid_argument(key);
    return int(n);
}
inline int columns(){
    int n=110;
#ifndef _WIN32
    winsize sz{};
    if(!ioctl(STDERR_FILENO,TIOCGWINSZ,&sz)&&sz.ws_col)n=sz.ws_col;
#endif
    return setting("IHPR_LOG_WIDTH",n,INT_MAX,24);
}
struct Options {
    int level, interval, width;
    static Options env(){return {setting("IHPR_LOG_LEVEL",2,3),
        setting("IHPR_LOG_INTERVAL",-1,INT_MAX),columns()};}
};
// Anchor to multiples, including when checks skip the target. No time trigger.
inline long long next_row(const char *phase,long long k,int interval=-1){
    if(interval==0)return LLONG_MAX;
    long long step=interval;
    if(step<0){
        if(same(phase,"Newton")||same(phase,"IPM"))
            step=k<20?1:k<100?5:k<1000?10:100;
        else{
            step=100;
            while(step<=k/10)step*=10;
        }
    }
    long long delta=step-k%step;
    return k>LLONG_MAX-delta?LLONG_MAX:k+delta;
}
inline int length(const char *p){
    int n=0;
    for(;*p;++p)n+=(*p&0xc0)!=0x80;
    return n;
}
struct Text {
    char v[512]{};
    Text()=default;
    explicit Text(const char *fmt,...){
        va_list args;
        va_start(args,fmt);
        std::vsnprintf(v,sizeof v,fmt,args);
        va_end(args);
    }
    void add(const char *p){
        size_t used=std::strlen(v);
        std::snprintf(v+used,sizeof v-used,"%s",p);
    }
    void at(int column,const char *p,bool right=false){
        int spaces=column-length(v)-(right?length(p):0);
        if(spaces<1 && *v)spaces=1;
        size_t n=std::strlen(v);
        while(spaces-->0&&n+1<sizeof v)v[n++]=' ';
        v[n]=0;add(p);
    }
};
inline Text number(double x,const char *fmt="%.2e"){
    return std::isfinite(x)?Text(fmt,x):Text("%s",dash);
}
inline Text seconds(double x){return x>=0?number(x,"%.4f s"):number(na);}
inline Text integer(long long n){
    if(n<0)return number(na);
    Text raw("%lld",n),t;
    auto size=std::strlen(raw.v);
    for(size_t i=0,k=0;i<size;++i){
        if(i&&(size-i)%3==0)t.v[k++]=',';
        t.v[k++]=raw.v[i];
    }
    return t;
}
// Only untrusted text is escaped. Never emit a filename as terminal control.
inline Text label(const char *p,bool basename=false){
    if(!p||!*p)return number(na);
    if(basename)if(auto slash=std::strrchr(p,'/'))p=slash+1;
    Text t;
    size_t i=0;
    for(;p[i]&&i<112;++i){
        unsigned char c=p[i];
        t.v[i]=(c>=32&&c<=126)?char(c):'?';
    }
    if(p[i])t.add("...");
    return t;
}
struct Dims {long long m=-1,n=-1,a=-1,q=-1;};
struct Values {
    double rp=na,ap=na,rd=na,ad=na,p=na,d=na,gap=na;
};
// Both LP objectives already include the constant.
template<class Grade> inline Values lp_values(const Grade& v) {
    return {v.eta_p, v.abs_p, v.eta_d, v.abs_d, v.primal, v.dual, v.eta_gap};
}
// The private lifted grade carries the infinity-norm numerators in the
// two slots reserved for direct-only diagnostics. Read before sanitizing.
template<class Grade> inline Values mps_values(const Grade &g,double offset){
    const auto &v=g.lifted;
    return g.valid?Values{v.eta_p,v.eta_qc,v.eta_d,v.eta_comp,
                          v.objective,v.dual+offset,v.eta_gap}:Values{};
}
struct Sample {const char *phase=nullptr; long long k=0; Values v; double solve=na;};
struct Result {
    const char *status="UNKNOWN", *route=nullptr;
    Values v;
    long long hpr=0, newton=0, trials=0, factors=0, linear=0;
    long long interior=0, generation=0, projection=0;
    bool examined=false, passed=false, native=false, candidate=false;
    IHPRCertificate witness{};
    bool ray=false;
    double residual=na, cost=na, upper=na, margin=na, norm=na;
    double peak=na, kkt=na;
};
struct Console;
inline thread_local Console *active=nullptr;
inline bool debug(){return !active;} // standalone library diagnostics
struct Console {
    Options config;
    FILE *stream;
    Text file, device=number(na), output;
    const char *family=dash,*algorithm="HPR",*fallback=nullptr;
    Dims original,reduced;
    bool quadratic=false, started=false, suspended=false, finished=false, columns_shown=false;
    double tol, limit, solve=na, presolve=na, dispatch=0;
    Values lp,mps;
    const ihpr_time::Phases *clock=nullptr;
    ihpr_time::Clock::time_point before{};
    Sample last;
    bool printed=false,due=false,lp_driver=false;
    long long next=0,hpr_base=0,newton_base=0;
    Console *previous;
    // Keep diagnostics bounded even for long jobs. Stream full batches.
    Text notes[48];
    unsigned count=0;
    long long restarts=0, attempts=0;
    size_t corrections=0;
    bool device_restart=false;
    long long reported_restarts() const { return device_restart ? -1 : restarts; }
    Console(const char *path,double tolerance,double seconds_limit,const char *out=nullptr,
            Options options=Options::env(),FILE *to=stderr)
        : config(options),stream(to),file(label(path,true)),output(label(out)),
          tol(tolerance),limit(seconds_limit),previous(active){active=this;}
    ~Console(){active=previous;}
    Console(const Console&)=delete;
    bool detailed()const{return config.level==3;}
    bool full()const{return config.width>=110;}
    int width()const{return full()?110:config.width>=80?80:config.width;}
    void line(const char *s="")const{
        // All generated multibyte glyphs are single-cell. Never divide UTF-8.
        const int w=width();
        while(length(s)>w){
            const char *p=s,*space=nullptr;
            for(int i=0;i<w;++i){
                if(*p==' ')space=p;
                ++p;
                while((*p&0xc0)==0x80)++p;
            }
            if(*p!=' '&&space&&space>s+2)p=space;
            const char *end=p;
            while(end>s&&end[-1]==' ')--end;
            std::fprintf(stream,"%.*s\n",int(end-s),s);
            s=p;while(*s==' ')++s;
        }
        std::fprintf(stream,"%s\n",s);
    }
    void rule(bool cross=false)const{
        char s[331];int n=0;
        for(int i=1;i<=width();++i){
            bool joint=cross&&(i==16||i==36||i==56||(full()&&i==91));
            std::memcpy(s+n,joint?"┼":"─",3);n+=3;
        }
        s[n]=0;line(s);
    }
    void pair(const char *a,const char *v,const char *b,const char *u,bool header=false)const{
        Text row("  %s",a);
        row.at(header?14:22,v);
        if(length(row.v)>=(header?76:54)){line(row.v);row=Text();}
        row.at(header?78:56,b);row.at(header?108:78,u,header);line(row.v);
    }
    void dimensions()const{
        const long long a[]={original.m,original.n,original.a,original.q};
        const long long b[]={reduced.m,reduced.n,reduced.a,reduced.q};
        const char *keys[]={"Rows","Columns","NNZ(A)","NNZ(Q)"};
        const char *rows[]={"Presolve","Original","Presolved","Removed","Reduction"};
        bool split=width()<80;
        int n=quadratic?4:3;
        for(int j=0;j<n;++j)
            split|=length(integer(a[j]).v)>14||length(integer(b[j]).v)>14;
        for(int i=split?1:0;i<5;++i){
            Text row("%s%s",full()?"  ":"",rows[i]);
            for(int j=0;j<n;++j){
                bool known=a[j]>=0&&b[j]>=0;
                long long delta=a[j]-b[j];
                Text v=i==0?Text("%s",keys[j]):i==1?integer(a[j]):i==2?integer(b[j]):
                    i==3?(known&&delta<0?Text("-%s",integer(-delta).v):integer(known?delta:-1)):
                    number(known&&a[j]?100.*delta/a[j]:na,"%.2f%%");
                if(split)row.add(Text("  %s %s",keys[j],v.v).v);
                else row.at(full()?42+22*j:28+16*j,v.v,true);
            }
            line(row.v);
        }
    }
    void heading(){
        if(columns_shown)return;
        columns_shown=true;
        if(width()<80)return;
        line(full()?"               │  Primal Residual  │   Dual Residual   │            Objective             │":
                    "               │  Primal Residual  │   Dual Residual   │");
        line(full()?"  Phase   Iter │ Relative Absolute │ Relative Absolute │          Primal             Dual │ Rel. Gap Solve (s)":
                    "  Phase   Iter │ Relative Absolute │ Relative Absolute │ Rel. Gap      Solve (s)");
        rule(true);
    }
    void begin(){
        if(started||config.level<2)return;
        started=true;rule();
        Text title("%siHPR  v" IHPR_VERSION "     GPU-Accelerated Convex Optimization Solver",full()?"  ":"");
        Text gpu(full()?"%s  ·  FP64":"%s · FP64",device.v);
        int end=full()?108:80;
        if(length(title.v)+length(gpu.v)>=end||width()<80){
            line(title.v);line(gpu.v);
        }else{title.at(end,gpu.v,true);line(title.v);}
        rule();line();
        Text model("%s  ·  %s",file.v,family),t=number(tol),l=number(limit,"%.1f s");
        if(full()){
            pair("Model",model.v,"Tolerance",t.v,true);
            pair("Algorithm",algorithm,"Time limit",l.v,true);
        }else{
            line(Text("%s   ·   Tolerance %s   ·   Time limit %s",model.v,t.v,l.v).v);
            line(algorithm);
        }
        if(fallback)line(Text("  Fallback    %s",fallback).v);
        line();dimensions();line();rule();
    }
    void row(const Sample& s)const{
        auto &v=s.v;
        Text k("%lld",s.k),rp=number(v.rp),ap=number(v.ap),rd=number(v.rd),ad=number(v.ad),
             p=number(v.p,"%+.8e"),d=number(v.d,"%+.8e"),gap=number(v.gap),sec=number(s.solve,"%.3f");
        if(width()<80||length(s.phase)+length(k.v)>11||length(sec.v)>9||
           length(rp.v)>8||length(ap.v)>8||length(rd.v)>8||length(ad.v)>8||
           length(gap.v)>8||length(p.v)>15||length(d.v)>15){
            line(Text("  %s  Iter %lld  Solve (s) %s",s.phase,s.k,sec.v).v);
            line(Text("  Primal  Relative %s  Absolute %s",rp.v,ap.v).v);
            line(Text("  Dual    Relative %s  Absolute %s",rd.v,ad.v).v);
            line(Text("  Primal obj %s  Dual obj %s",p.v,d.v).v);
            line(Text("  Relative gap %s",gap.v).v);
            return;
        }
        Text a("  %s",s.phase);a.at(14,k.v,true);
        a.add(" │");a.at(25,rp.v,true);a.at(34,ap.v,true);
        a.add(" │");a.at(45,rd.v,true);a.at(54,ad.v,true);a.add(" │");
        if(full()){
            a.at(72,p.v,true);a.at(89,d.v,true);a.add(" │");
        }
        a.at(full()?100:65,gap.v,true);a.at(width(),sec.v,true);line(a.v);
        if(!full()){
            Text b("               │ Primal obj");b.at(44,p.v,true);
            b.add("     Dual obj");b.at(74,d.v,true);line(b.v);
        }
    }
    double elapsed()const{
        using namespace ihpr_time;
        if(!clock||clock->ready==Clock::time_point{})return na;
        double pre=dispatch;
        if(before!=Clock::time_point{})pre+=std::chrono::duration<double>(clock->begin-before).count();
        return pre<0?na:pre+std::chrono::duration<double>(Clock::now()-clock->ready).count();
    }
    void flush(){
        if(last.phase&&!printed){heading();row(last);printed=true;}
    }
    void phase_end(){flush();last={};}
    void sample(const char *phase,long long k,Values v={},double stamp=na,bool defer=false){
        if(config.level<2||suspended)return;
        begin();
        bool changed=!same(phase,last.phase)||k<last.k;
        if(changed){phase_end();if(columns_shown)line();}
        else if(k==last.k&&printed)return;
        else if(k!=last.k&&due)flush();
        if(changed||k!=last.k){
            due=changed||(config.interval&&k>=next);
            if(due)next=next_row(phase,k,config.interval);
        }
        last={phase,k,v,std::isfinite(stamp)?stamp:elapsed()};
        printed=false;
        if(due&&!defer)flush();
    }
    // Some reduced Newton steps are screened without a recovered point.
    // Wait one observation so a real check at this step can fill the row.
    void correction(long long steps,long long j){
        if(config.level<2||suspended)return;
        if(same(last.phase,"HPR")&&steps-j>last.k)sample("HPR",steps-j);
        sample("Newton",j,{},na,true);
        trial(dash);
    }
    void first_order(long long steps,long long j){
        if(config.level<2||suspended)return;
        corrections=j;
        if(!same(last.phase,"HPR"))sample("HPR",steps-j-1);
        sample("HPR",steps-j,{},na,true);
    }
    void terminal(Values v,long long h,long long j){
        if(config.level<2)return;
        if(!last.phase)sample(j?"Newton":"HPR",j?j:h,v,solve);
        else if(!printed&&last.k==(same(last.phase,"Newton")?j:h))last.v=v;
    }
    void drain(){
        if(!count)return;
        for(unsigned i=0;i<count;++i)line(notes[i].v);
        count=0;
    }
    void note(const Text &t){
        if(!detailed())return;
        if(count==sizeof(notes)/sizeof(notes[0])){
            begin();rule();drain();rule();columns_shown=false;
        }
        notes[count++]=t;
    }
    void restart(long long k,const char *reason,double from=na,double to=na){
        ++restarts;
        if(detailed())note(Text("  HPR restart  Iter %lld   %s   Step %s -> %s",hpr_base+k,reason,
                                 number(from,"%.6g").v,number(to,"%.6g").v));
    }
    void trial(const char *accepted,double primal=na,double dual=na,long long steps=-1,double residual=na){
        ++attempts;
        if(detailed())note(Text("  Newton trial %lld  Step P %s  D %s  Linear iterations %s  Residual %s  Accepted %s",
                 attempts,number(primal,"%.4g").v,number(dual,"%.4g").v,integer(steps).v,number(residual).v,accepted));
    }
    void timer(const char *key,double value){
        if(detailed())note(Text("    %-23s %s",key,seconds(value).v));
    }
    void proof(const Result &r)const{
        const auto &w=r.witness;
        line(Text("  Status              %s",r.status).v);
        line(Text("  Primal infeasibility  %s    Dual infeasibility  %s",
                  w.multiplier?"VERIFIED":"unknown",w.direction||r.ray?"VERIFIED":"unknown").v);
        if(w.multiplier)line(Text("  Row %zu   Multiplier %+d   Gap lower %.8e   Norm 1   Residual 0",w.row,w.multiplier,w.gap_lower).v);
        if(w.direction)line(Text("  Column %zu   Direction %+d   Cost %+.8e   Norm 1   Curvature 0   Residual 0",w.column,w.direction,w.cost).v);
        if(r.ray){
            line(Text("  Recession direction   Residual %.8e   Norm %.8e   Cost %+.8e",r.residual,r.norm,r.cost).v);
            line(Text("  Upper bound %+.8e   Margin %.8e",r.upper,r.margin).v);
        }
        line(Text("  Certificate %s   Tolerance %.2e",output.v,tol).v);
    }
    void finish(const Result &r,const char *point_info=nullptr){
        if(finished||!config.level)return;
        finished=true;
        const char *status=r.status&&*r.status?r.status:"UNKNOWN";
        bool optimal=same(status,"OPTIMAL");
        bool valid=optimal&&r.examined&&r.passed&&!r.native;
        bool primal=r.witness.multiplier,dual=r.witness.direction||r.ray;
        bool certified=(primal||dual)&&same(status,primal?(dual?"PRIMAL_DUAL_INFEASIBLE":"PRIMAL_INFEASIBLE"):"DUAL_INFEASIBLE");
        const auto &v=r.v;
        Text work("%lld HPR",r.hpr);
        if(r.newton)work.add(Text(" + %lld Newton",r.newton).v);
        if(r.interior)work.add(Text(" + %lld IPM",r.interior).v);
        Text time=seconds(solve),peak=number(r.peak,"%.2f GiB");
        if(config.level==1){
            line(Text(IHPR_LABEL "  ·  %s  ·  %s",file.v,family).v);
            Text dims("Rows %s   Columns %s   NNZ(A) %s",integer(original.m).v,integer(original.n).v,integer(original.a).v);
            if(quadratic)dims.add(Text("   NNZ(Q) %s",integer(original.q).v).v);
            line(dims.v);
        }else{
            begin();
            if(!last.phase&&!certified&&(r.examined||r.native))
                sample(r.newton?"Newton":r.hpr?"HPR":"Pre",r.newton?r.newton:r.hpr,v,solve);
            phase_end();if(columns_shown)rule();line();
            if(r.route)line(Text("  Route  %s",r.route).v);
            if(detailed()){
                line(Text("  HPR restarts  %s",integer(reported_restarts()).v).v);
                if(r.trials||attempts||r.newton)
                    line(Text("  Newton corrections  %lld    Correction trials  %lld",r.newton,r.trials).v);
                drain();
                line("  GPU timing (ms)");
                line("    Host to device  —     HPR kernels  —     Newton kernels  —");
                line("    Device to host  —     Verification —");
                if(!std::getenv("IHPR_LAUNCH_NS"))line("    Wall  —  (reference only)");
                line();
            }
        }
        if(config.level==1&&fallback&&!optimal)line(Text("Reason  %s",fallback).v);
        if(point_info)line(point_info);
        if(detailed()&&(r.interior||r.generation||r.projection))
            line(Text("  Interior steps %lld   Generation rounds %lld   Price projections %lld",
                      r.interior,r.generation,r.projection).v);
        if(detailed()&&(r.linear||r.factors||r.trials))
            line(Text("  Inner work    Factors %lld   Linear solves %lld   Correction trials %lld",r.factors,r.linear,r.trials).v);
        if(certified)proof(r);
        else{
            const char *mark=valid?"VERIFIED":r.native?"NATIVE ONLY":r.passed?"NOT ACCEPTED":
                             r.examined?"FAILED":"NOT CHECKED";
            double measure=std::isfinite(r.kkt)?r.kkt:
                std::isfinite(v.rp)&&std::isfinite(v.rd)&&std::isfinite(v.gap)?
                    std::fmax(std::fmax(v.rp,v.rd),v.gap):na;
            Text check("%s  ·  %s",number(measure).v,mark);
            Text p=number(v.p,"%+.12e"),d=number(v.d,"%+.12e"),gap=number(v.gap);
            if(!valid&&!r.native&&r.candidate)line("  Candidate only");
            if(config.level>1&&full()){
                pair("Status",status,"KKT error",check.v);
                pair("Iterations",work.v,"Solve time",time.v);
                pair("Primal relative",number(v.rp).v,"Primal absolute",number(v.ap).v);
                pair("Dual relative",number(v.rd).v,"Dual absolute",number(v.ad).v);
                pair("Primal objective",p.v,"Dual objective",d.v);
                pair("Relative gap",gap.v,"Peak GPU memory",peak.v);
            }else{
                line(Text("%s   KKT error %s   Rel. gap %s",status,check.v,gap.v).v);
                line(Text("Primal relative %s   Primal absolute %s",number(v.rp).v,number(v.ap).v).v);
                line(Text("Dual relative %s   Dual absolute %s",number(v.rd).v,number(v.ad).v).v);
                line(Text("Primal %s   Dual %s",p.v,d.v).v);
            }
        }
        if(certified||config.level==1||!full())
            line(Text("%s   Peak GPU %s   Solve time %s",work.v,peak.v,time.v).v);
        if(config.level>1)rule();
    }
};
struct Attempt {
    bool accepted=false;
    double p=na,d=na;
    ~Attempt(){if(active&&!active->suspended)active->trial(accepted?"yes":"no",p,d);}
};
inline bool verbose(){return !active||active->detailed();}
// A subsolver owns a fresh local report. Its parent keeps cumulative counts.
struct Offsets {
    Console *c=active;
    long long h=0,j=0;
    Offsets(long long first,long long second){
        if(c){h=c->hpr_base;j=c->newton_base;c->hpr_base+=first;c->newton_base+=second;}
    }
    ~Offsets(){if(c){c->hpr_base=h;c->newton_base=j;}}
};
inline void observe(const char *phase,long long k,Values values={}){
    if(active)active->sample(phase,k+(same(phase,"Newton")?active->newton_base:active->hpr_base),values);
}
inline void change(const char *name){
    if(active&&active->config.level>=2&&!active->suspended){
        active->phase_end();
        if(active->detailed())active->note(Text("  Stage  %s",name));
    }
}
template<class R> inline Values values(const R &r){
    return r.bad||!std::isfinite(r.score)?Values{}:
        Values{r.rp,r.ap,r.rd,r.ad,r.pobj,r.dobj,r.rg};
}
} // namespace ihpr_console
