// Read continuous CBF from disk. Numeric fields are parsed in input coordinates.
#include "../model/cbf.hpp"
#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstring>
#include <string_view>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
namespace conic {
namespace {
struct Mapping {
    const char *p;
    size_t bytes;
    explicit Mapping(const char *file) {
        int fd=open(file,O_RDONLY);
        need(fd>=0,"cannot open CBF");
        struct stat st{};
        if(fstat(fd,&st)!=0||st.st_size<=0){close(fd);throw std::runtime_error("empty CBF");}
        bytes=st.st_size;
        p=static_cast<const char*>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        need(p!=MAP_FAILED,"cannot map CBF");
    }
    ~Mapping(){munmap((void*)p,bytes);}
};
struct Reader {
    const char *p,*end;
    bool skip(){
        for(;;){
            while(p<end&&*p<=' ')++p;
            if(p==end)return false;
            if(*p!='#')return true;
            while(p<end&&*p!='\n')++p;
        }
    }
    std::string_view word(){
        need(skip(),"missing token");
        auto first=p;
        while(p<end&&*p>' ')++p;
        return {first,size_t(p-first)};
    }
    template<typename T> T number(){
        need(skip(),"missing coefficient");
        if(*p=='+'){
            ++p;need(p!=end&&*p!='-',"bad coefficient sign");
        }
        T v;
        auto r=std::from_chars(p,end,v);
        need(r.ec==std::errc()&&(r.ptr==end||*r.ptr<=' ')&&std::isfinite(v),"bad coefficient");
        p=r.ptr;
        return v;
    }
    int count(){int v=number<int>();need(v>=0,"negative count");return v;}
    int index(int n){int j=count();need(j<n,"invalid CBF index");return j;}
    void layout(Data& a,bool col){
        int n=count(),blocks=count(),i=0;
        need(n<=INT_MAX-256-(col?a.m:a.n),"model too large");
        (col?a.n:a.m)=n;
        for(int k=0;k<blocks;k++){
            auto t=word();
            int d=count();
            int kind=t=="F"?Free:t=="L="?Zero:t=="L+"?Positive:t=="L-"?Negative:
                     t=="Q"?Lorentz:t=="QR"?Rotated:-1;
            need(kind>=0&&d>0&&d<=n-i&&(kind!=Rotated||d>=2),"bad CBF domain");
            if(!col&&kind<Positive)kind=Free+Zero-kind;
            int base=col?i:a.n+i;
            if(kind>=Lorentz)a.groups.push_back({base,d,kind});
            else for(int j=0;j<d;++j)a.groups.push_back({base+j,1,kind});
            i+=d;
        }
        need(i==n,"incomplete CBF domains");
    }
    void matrix(Data& a){
        int nz=count();
        need(nz<=(INT_MAX-256)/2 && size_t(nz)<=size_t(end-p)/5,"invalid coordinate count");
        // Keep room for one normalization row on dense equality models.
        if(a.m<4096&&a.n<1000000&&nz>8LL*a.n)a.edges.reserve(size_t(nz)+a.n);
        a.edges.resize(nz);
        if(!nz)return;
        // Split at line boundaries. Count the rows in parallel, stopping
        // at the next section. Disjoint writes preserve duplicate order.
        constexpr size_t chunk=1<<20;
        std::vector<const char*> ptr{p};
        for(size_t offset=chunk;offset<size_t(end-p);offset+=chunk){
            auto next=static_cast<const char*>(memchr(p+offset,'\n',end-p-offset));
            if(next&&next+1>ptr.back()&&next+1<end)ptr.push_back(next+1);
        }
        int parts=int(ptr.size());
        ptr.push_back(end);
        std::vector<int> base(parts+1);
        std::vector<const char*> last(parts);
        #pragma omp parallel for schedule(static)
        for(int l=0;l<parts;l++){
            Reader r{ptr[l],ptr[l+1]};
            int rows=0;
            while(r.skip()&&((*r.p>='0'&&*r.p<='9')||*r.p=='+')){
                ++rows;
                auto next=static_cast<const char*>(memchr(r.p,'\n',r.end-r.p));
                r.p=next?next+1:r.end;
            }
            base[l+1]=rows;last[l]=r.p;
        }
        for(int l=0;l<parts;l++){
            need(base[l+1]<=nz-base[l],"extra ACOORD rows");
            base[l+1]+=base[l];
            if(last[l]<ptr[l+1])parts=l+1;
        }
        need(base[parts]==nz,"missing ACOORD rows");
        p=last[parts-1];
        int invalid=0;
        #pragma omp parallel for reduction(|:invalid) schedule(static)
        for(int l=0;l<parts;l++){
            Reader r{ptr[l],last[l]};
            try{
                for(int k=base[l];k<base[l+1];k++){
                    int i=r.index(a.m),j=r.index(a.n);
                    a.edges[k]={a.n+i,j,r.number<double>()};
                }
                if(r.skip())invalid=1;
            }catch(...){invalid=1;}
        }
        need(!invalid,"bad ACOORD");
    }
};
}
Data read_cbf(const char *file){
    Mapping filemap(file);
    Reader r{filemap.p,filemap.p+filemap.bytes};
    Data a;
    std::set<std::string_view> seen;
    bool fields=false;
    while(r.skip()){
        auto key=r.word();
        need(seen.insert(key).second,"duplicate CBF section");
        if(key=="VER"){int v=r.count();need(v>0&&v<=4,"unsupported CBF version");}
        else if(key=="OBJSENSE"){
            auto s=r.word();need(s=="MIN"||s=="MAX","bad objective sense");a.sense=s=="MIN"?1:-1;
        }else if(key=="VAR"||key=="CON"){
            need(!fields&&(key=="VAR"||seen.count("VAR")),"place VAR before CON and data");
            r.layout(a,key=="VAR");
        }else if(key=="OBJBCOORD")a.offset=r.number<double>();
        else if(key=="INT"||key=="PSDVAR"||key=="PSDCON"){
            need(r.count()==0,"continuous linear and second-order cones only");
        }else{
            need(seen.count("VAR"),"missing VAR");
            if(!fields){a.q.assign(a.size(),0);fields=true;}
            if(key=="ACOORD")r.matrix(a);
            else{
                bool cost=key=="OBJACOORD";
                need(cost||key=="BCOORD","unsupported CBF section");
                int entries=r.count();
                for(int k=0;k<entries;k++){
                    int i=r.index(cost?a.n:a.m)+(cost?0:a.n);
                    a.q[i]+=r.number<double>();
                    need(std::isfinite(a.q[i]),"coordinate sum overflow");
                }
            }
        }
    }
    need(seen.count("VER")&&seen.count("OBJSENSE")&&a.n>0,"invalid CBF header");
    if(!fields)a.q.assign(a.size(),0);
    if(a.sense<0)for(int j=0;j<a.n;j++)a.q[j]=-a.q[j];
    return a;
}
}
