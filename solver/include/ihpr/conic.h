#pragma once
#include <cmath>
#include <stddef.h>

// Host values used by the conic driver. The file API is declared in ihpr.hpp.
namespace conic {
struct Result {
    double rp,rd,rk,rc,rg,score,pobj,dobj;
    int bad;
    bool blocked=false;
    double ap=NAN,ad=NAN;
};
struct Options {double tol,seconds; int maxiter; bool verbose;};
struct Report {
    Result check{};
    int iter=0, factors=0, solves=0, corrections=0, trials=0;
    size_t workspace=0;
    const char *status="NUMERICAL_ERROR";
    const char *route="hpr";
    double analysis=0,solve=0,setup=0;
};
}
