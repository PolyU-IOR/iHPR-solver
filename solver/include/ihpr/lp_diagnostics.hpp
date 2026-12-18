#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

// Only populated at a full original-model evaluation on the published
// coordinates. Intermediate HPR diagnostics do not carry this decision.
struct HPRLP_lifted {
    double eta_p=0.,eta_d=0.,eta_gap=0.;
    bool valid=false;
    double abs_p=0.,abs_d=0.,primal=0.,dual=0.;

    double error() const {
        if (!valid || !std::isfinite(primal) || !std::isfinite(dual)) return INFINITY;
        for (double v : {eta_p, eta_d, eta_gap, abs_p, abs_d})
            if (!std::isfinite(v) || v < 0.) return INFINITY;
        return std::max({eta_p, eta_d, eta_gap});
    }

    bool passes(double tolerance) const {
        return std::isfinite(tolerance) && tolerance > 0. && error() <= tolerance;
    }
};

// The exported HPR point always uses one double per coordinate. A signed
// residual expansion can explain lost bits on a zero bound. It can never
// turn a failed ordinary point into an optimal solver return.
namespace ihpr_price {
struct Term { int column; double value; };
struct Report {
    bool attempted = false, valid = false;
    double fp64_rd = INFINITY, expanded_rd = INFINITY, lower_bound = NAN;
    std::vector<Term> tail;
};
}

namespace ihpr::extended {
struct Check {
    bool attempted=false, valid=false, legacy_pass=false;
    double p=NAN,d=NAN,rp=NAN,rd=NAN,rg=NAN,strict_p=NAN,strict_d=NAN,strict_gap=NAN;
    double abs_p=NAN,abs_d=NAN;
    double original() const { return std::max({rp,rd,rg}); }
    double strict() const { return std::max({strict_p,strict_d,strict_gap}); }
    HPRLP_lifted lifted() const {
        return {strict_p,strict_d,strict_gap,valid,abs_p,abs_d,p,d};
    }
};
}
