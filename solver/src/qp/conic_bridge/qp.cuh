#pragma once
#include "../state/model.cuh"
#include "../verification/certificate.cuh"
#include <functional>
#include "../dispatch/density.cuh"
namespace gd {
bool cartesian(const Model&,Point,double,double,int,CCDeviceStats&,size_t&,std::function<bool()>);
bool normal_sparse(const Model&,Point,Point,double,int,CCDeviceStats&,double,bool,const char*&,std::function<bool()>);
bool condensed(const Model&,Point,double,double,int,CCDeviceStats&,const char*&,std::function<bool()>);
HPRQPStatus quadratic_metric(const Model&,Point,const Grade*,double,double,int,CCDeviceStats&,bool,std::function<bool()>);
}
