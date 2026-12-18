#include <ihpr/ihpr.hpp>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: example lp.mps qp.mps qcqp.mps socp.cbf\n";
        return 2;
    }
    using ihpr::Family;
    const ihpr::Model models[] = {
        {argv[1], Family::LP}, {argv[2], Family::QP},
        {argv[3], Family::QCQP}, {argv[4], Family::SOCP}
    };
    ihpr::Options options;
    options.log_level = 0;
    std::cout << std::defaultfloat << std::setprecision(17);
    bool all_optimal = true;
    for (const auto& model : models) {
        const auto result = ihpr::solve(model, options);
        std::cout << model.file << ' ' << result.mode << ' ' << result.route << ' ';
        if (result.call != ihpr::CallStatus::Ok) {
            std::cout << "call failed " << result.message << ' ' << result.status;
        } else {
            std::cout << result.status;
            if (result.optimal())
                std::cout << "  objective " << result.metrics.primal
                          << "  gap " << result.metrics.relative_gap;
        }
        std::cout << '\n';
        all_optimal &= result.optimal();
    }
    return all_optimal ? 0 : 1;
}
