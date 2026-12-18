#pragma once
#include "../../model/cbf.hpp"
#include <cstddef>

// A dual-infeasibility witness for min c'x over Ax+b=0, x in K.
// A feasible anchor is not needed. The exported vector and two-stage
// enclosure prove existence of a nearby d in K with Ad=0 and c'd<0.
namespace conic::ray {
struct Proof {
    double residual=0., cost=0., upper=0., margin=0.;
    int fixed=0, coupled=0, local=0;
};
bool certify(const Data&,const std::vector<double>&,double,Proof&);
void print(const Proof&);
void save(const char*,const std::vector<double>&);

// Borrow the input entries. The objective row is appended temporarily.
// Release restores every original entry before verification or fallback.
class Search {
    Data &a;
    const std::size_t count;
    std::vector<int> heads;
    bool borrowed=false;
public:
    Data model;
    explicit Search(Data &input):a(input),count(input.edges.size()){}
    Search(const Search&)=delete;
    ~Search(){release();}
    bool prepare();
    void recover(std::vector<double>&);
    void release(){
        if(!borrowed)return;
        model.edges.resize(count);
        a.edges.swap(model.edges);
        borrowed=false;
    }
};
}
