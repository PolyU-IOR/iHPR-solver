#define main replay_main
#include "check_cone.cpp"
#undef main
#include <cstdlib>
// Independent streaming read. Validate the unadjusted direction in the
// homogeneous equations of the original CBF. Never load the auxiliary file.
int main(int argc,char **argv)try{
    check(argc==4);
    char *end=nullptr;
    auto eps=std::strtod(argv[3],&end);
    check(end&&!*end&&std::isfinite(eps)&&eps>0);
    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    check(in&&in.tellg()>0&&in.tellg()%8==0&&in.tellg()/8<1000000);
    int n=int(in.tellg()/8);in.seekg(0);
    std::vector<double> u(n);check(bool(in.read((char*)u.data(),8*n)));
    Vec d(u.begin(),u.end()),r;
    norm(d.data(),n);
    File f(argv[1]);
    Real c=0;
    Blocks X;
    bool sense=false,have=false;
    while(f.more()){
        auto key=f.word();
        if(key=="VER")f.get();
        else if(key=="OBJSENSE"){check(f.word()=="MIN");sense=true;}
        else if(key=="VAR")X=read_layout(f,n);
        else if(key=="CON"){
            int m=f.get(),k=f.get(),s=0;
            r.resize(m);
            while(k--){check(f.word()=="L=");s+=f.get();}
            check(s==m);
        }else if(key=="OBJBCOORD")f.get<double>();
        else{
            int nz=f.get();
            if(key=="ACOORD"){
                have=true;
                for(int k=0;k<nz;++k){
                    int i=f.index(r.size()),j=f.index(n);
                    r[i]+=f.get<double>()*d[j];
                }
            }else if(key=="OBJACOORD"||key=="BCOORD"){
                for(int k=0;k<nz;++k){
                    int j=f.index(key=="OBJACOORD"?n:int(r.size()));
                    Real val=f.get<double>();
                    if(key=="OBJACOORD")c+=d[j]*val;
                }
            }else check(!nz);
        }
    }
    check(have&&sense&&!X.empty());
    Real v=0;
    for(auto b:X)v=max(v,distance(b.t,d.data()+b.i,b.n));
    Real err=norm(r.data(),r.size());
    check(std::isfinite(c)&&std::isfinite(err)&&c<0&&v==0&&err<=eps*(-c));
    std::printf("{\"side\":\"dual\",\"verified\":true,\"cost\":%.17Lg,\"max_abs_Ad\":%.17Lg,\"domain\":0}\n",c,err);
    return 0;
}catch(const std::exception&){std::puts("{\"verified\":false}");return 1;}
