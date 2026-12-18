#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace conic {
inline void need(bool ok,const char *reason){
    if(!ok) throw std::runtime_error(reason);
}
enum Kind : int { Free,Zero,Positive,Negative,Lorentz,Rotated };
struct Group { int start, size, kind; };
struct Edge {
    int row,col; double value;
    Edge(){} // The parallel reader writes every field before use.
    Edge(int i,int j,double v):row(i),col(j),value(v){}
};
// Indices use u=(x,y), with y in the dual of the affine row cone.
struct Data {
    int n=0,m=0,sense=1;
    double offset=0;
    std::vector<Group> groups;
    std::vector<Edge> edges;
    std::vector<double> q;
    bool quadratic=false;
    int size() const {return n+m;}
};
Data read_cbf(const char *file);
}
