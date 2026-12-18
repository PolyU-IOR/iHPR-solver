#pragma once
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

// Development-only trace. Empty environment means no per-iteration I/O.
struct HPRLP_algorithm_trace {
    std::ofstream file;
    HPRLP_algorithm_trace() {
        const char *path = std::getenv("HPRLP_ALGORITHM_TRACE");
        if (!path || !*path) return;
        file.open(path);
        if (!file) throw std::runtime_error("cannot open HPRLP_ALGORITHM_TRACE");
        file << "iteration,inner,kind,direction,retained,sigma,lambda,global_lambda,restart,phase2\n";
        file << std::setprecision(17);
    }
    void pair(int iteration, int inner, const char *kind, bool rows, int retained,
              double sigma, double lambda, double global_lambda, int restart, bool phase2) {
        if (!file.is_open()) return;
        file << iteration << ',' << inner << ',' << kind << ',' << (rows ? "rows" : "columns")
             << ',' << retained << ',' << sigma << ',' << lambda << ',' << global_lambda
             << ',' << restart << ',' << phase2 << '\n';
    }
};
