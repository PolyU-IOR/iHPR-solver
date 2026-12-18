// Recompute the enclosure from the exported n-vector and original CBF.
#include "../../src/conic/verification/ray.hpp"
#include <fstream>
#include <cstdlib>
#include <cstdio>
using namespace conic;
int main(int argc,char **argv)try{
    if(argc!=4)return 2;
    Data a=read_cbf(argv[1]);
    std::ifstream in(argv[2],std::ios::binary);
    std::vector<double> d(a.n);
    need(in.read(reinterpret_cast<char*>(d.data()),8*a.n)&&in.peek()==EOF,"bad direction size");
    ray::Proof proof{};
    char *end=nullptr;
    auto eps=std::strtod(argv[3],&end);
    if(!end||*end||!ray::certify(a,d,eps,proof))throw std::runtime_error("unverified");
    std::printf("{");ray::print(proof);std::puts("}");
    return 0;
}catch(const std::exception&){std::puts("{\"verified\":false}");return 1;}
