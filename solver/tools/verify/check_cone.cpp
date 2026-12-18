// Independent raw CBF check. Does not link either solver or their parsers.
// Uses the input order, long double products/sums and direct cone distance.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using Real=long double;
using Vec=std::vector<Real>;
using std::max;
using std::abs;
void check(bool ok){if(!ok)throw std::runtime_error("invalid input, vector or arithmetic");}
struct File {
    const char *s,*p,*e;
    explicit File(const char *file){
        int fd=open(file,O_RDONLY);
        struct stat st; check(fd>=0&&fstat(fd,&st)==0&&st.st_size>0);
        s=p=(const char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
        check(p!=MAP_FAILED);
        e=p+st.st_size; close(fd);
    }
    ~File(){munmap((void*)s,e-s);}
    bool more(){
        do{
            while(p!=e&&*p<=' ')++p;
            if(p==e)return false;
            if(*p!='#')return true;
            while(p!=e&&*p!='\n')++p;
        }while(true);
    }
    std::string word(){check(more()); auto q=p;while(p!=e&&*p>' ')++p;return {q,p};}
    template<class T=int> T get(){
        check(more());
        if(*p=='+')++p;
        T v;
        auto r=std::from_chars(p,e,v);
        check(r.ec==std::errc()&&(r.ptr==e||*r.ptr<=' ')&&std::isfinite(v));
        p=r.ptr;return v;
    }
    int index(int n){int i=get();check(i>=0&&i<n);return i;}
};
enum Type{Free,Zero,Plus,Minus,Soc,Rot};
struct Block{Type t;int i,n;};
using Blocks=std::vector<Block>;
Blocks read_layout(File& f,int n){
    check(f.get()==n);
    int nb=f.get(),i=0;
    Blocks blocks;
    for(int k=0;k<nb;++k){
        auto name=f.word(); int d=f.get();
        Type t=name=="F"?Free:name=="L="?Zero:name=="L+"?Plus:name=="L-"?Minus:
               name=="Q"?Soc:name=="QR"?Rot:throw std::runtime_error("unsupported domain");
        check(d>0&&d<=n-i&&(t!=Rot||d>=2));
        blocks.push_back({t,i,d});i+=d;
    }
    check(i==n);return blocks;
}
Real norm(const Real *v,int n){
    Real r=0;
    for(int j=0;j<n;++j){check(std::isfinite(v[j]));r=max(r,abs(v[j]));}
    return r;
}
// In the middle branch of a Lorentz projection the tail defect has
// Euclidean norm equal to the head defect. Rotate back before taking max.
Real distance(Type t, const Real *v,int n){
    if(t<Soc){
        Real r=0;
        for(int i=0;i<n;++i)
            r=max(r,t==Zero?abs(v[i]):t==Minus?v[i]:t==Plus?-v[i]:0.L);
        return r;
    }
    Real h=v[0],a=0,q=std::sqrt(0.5L),tmax=0,s=0;
    if(t==Rot){h=(v[0]+v[1])*q; a=(v[0]-v[1])*q; s=a*a;}
    for(int j=1+(t==Rot);j<n;++j){s+=v[j]*v[j];tmax=max(tmax,abs(v[j]));}
    Real r=sqrtl(s);
    if(h>=r)return 0;
    if(h<=-r)return norm(v,n);
    Real g=(r-h)/2;
    return t==Soc?g:g*max(q*(1+abs(a)/r),tmax/r);
}
struct Audit{Real primal=0,dual=0,comp=0;};
Audit test(const Blocks& blocks,const Vec& v,const Vec& z){
    Audit a;
    for(auto b:blocks){
        Type d=b.t==Free?Zero:b.t==Zero?Free:b.t;
        auto x=v.data()+b.i,y=z.data()+b.i;
        a.primal=max(a.primal,distance(b.t,x,b.n));
        a.dual=max(a.dual,distance(d,y,b.n)/(1+norm(y,b.n)));
        Real dot=0;
        for(int j=0;j<b.n;++j){
            Real term=x[j]*y[j];
            if(b.t>=Soc)dot+=term;
            else a.comp=max(a.comp,abs(term));
        }
        a.comp=max(a.comp,abs(dot));
    }
    return a;
}
int main(int argc,char **argv)try{
    if(argc!=4)throw std::runtime_error("usage: check file.cbf point.bin tol");
    Real tol=std::stold(argv[3]);check(tol>0&&std::isfinite(tol));
    std::ifstream in(argv[2],std::ios::binary);
    uint64_t shape[2];
    check(bool(in.read((char*)shape,16))&&shape[0]<=INT32_MAX&&shape[1]<=INT32_MAX);
    const int n=shape[0],m=shape[1];
    auto read=[&](int size){
        std::vector<double> v(size);
        check(bool(in.read((char*)v.data(),8LL*size)));
        for(auto t:v)check(std::isfinite(t));
        return Vec(v.begin(),v.end());
    };
    Vec x=read(n),y=read(m),z=read(n);
    check(in.peek()==EOF);
    Vec ax(m),ay(n),c(n),b(m);
    Blocks X,K;int sense=0;
    Real offset=0;
    File f(argv[1]);
    while(f.more()){
        auto key=f.word();
        if(key=="VER"){int v=f.get();check(v>=1&&v<=4);}
        else if(key=="VAR")X=read_layout(f,n);
        else if(key=="CON")K=read_layout(f,m);
        else if(key=="OBJSENSE"){auto s=f.word();check(s=="MIN"||s=="MAX");sense=s=="MIN"?1:-1;}
        else if(key=="OBJBCOORD")offset=f.get<double>();
        else {
            auto nz=f.get<int64_t>();check(nz>=0);
            if(key=="ACOORD")for(int64_t k=0;k<nz;++k){
                int i=f.index(m),j=f.index(n);
                Real a=f.get<double>();ax[i]+=a*x[j];ay[j]+=a*y[i];
            }else if(key=="OBJACOORD"||key=="BCOORD"){
                auto &a=key=="OBJACOORD"?c:b;
                for(int64_t k=0;k<nz;++k){int j=f.index(a.size());a[j]+=f.get<double>();}
            }else if(nz)throw std::runtime_error("unsupported coordinate section");
        }
    }
    check(sense&&(!n||!X.empty())&&(!m||!K.empty()));
    Real p=0,d=0,rd=0;
    for(int i=0;i<n;++i){
        p+=sense*c[i]*x[i];rd=max(rd,abs(sense*c[i]-ay[i]-z[i]));
    }
    rd/=1+max(norm(c.data(),n),norm(ay.data(),n));
    Real rscale=1+max(norm(ax.data(),m),norm(b.data(),m));
    for(int i=0;i<m;++i){d-=b[i]*y[i];ax[i]+=b[i];}
    Audit var=test(X,x,z),row=test(K,ax,y);
    Real scale=1+max(abs(p),abs(d));
    Real rp=row.primal/rscale,rk=max(var.dual,row.dual);
    Real rc=max(var.comp,row.comp)/scale,rg=abs(p-d)/scale;
    // A finite indicator and finite supports require feasible cone directions.
    auto member=[](const Blocks& cone,const Vec& v,bool dual) {
        for(auto g:cone){
            Type kind=dual?(g.t==Zero?Free:g.t==Free?Zero:g.t):g.t;
            const auto *a=v.data()+g.i;
            if(kind<Soc){
                if(distance(kind,a,g.n)>0)return false;
                continue;
            }
            int h=1+(kind==Rot);
            Real t=0.;
            for(int j=h;j<g.n;++j)t+=a[j]*a[j];
            if(a[0]<0 || (h==2&&a[1]<0) || t>(h==2?2*a[0]*a[1]:a[0]*a[0]))return false;
        }
        return true;
    };
    bool domain=member(X,x,false)&&member(X,z,true)&&member(K,y,true);
    Real score=std::max({rp,rd,rg});
    for(Real a:{p,d,sense*p+offset,sense*d+offset,rp,rd,rk,rc,rg,score,rscale,scale})
        check(std::isfinite(double(a)));
    printf("{\"pass\":%s,\"finite_support\":%s,\"score\":%.17Lg,\"p\":%.17Lg,\"d\":%.17Lg,\"rp\":%.17Lg,"
           "\"rd\":%.17Lg,\"rk\":%.17Lg,\"rc\":%.17Lg,\"rg\":%.17Lg,"
           "\"var\":%.17Lg,\"row\":%.17Lg,\"row_scale\":%.17Lg}\n",
           domain&&score<=tol?"true":"false",domain?"true":"false",score,sense*p+offset,sense*d+offset,
           rp,rd,rk,rc,rg,var.primal,row.primal,rscale);
    return 0;
}catch(std::exception &e){fprintf(stderr,"%s\n",e.what());return 2;}
