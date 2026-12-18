#pragma once
#include <chrono>

// Wall clock for the ordered phases of one synchronous file solve.
// Synchronize the GPU before both timestamps. Later input reloads, including
// a rejected trial's retry, are part of the same solve.
namespace ihpr_time {
using Clock = std::chrono::steady_clock;
struct Phases {
    Clock::time_point begin{}, ready{}, point{};
    void uploading() { if (begin == Clock::time_point{}) begin = Clock::now(); }
    void uploaded() { if (ready == Clock::time_point{}) ready = Clock::now(); }
    void recovered() { point = Clock::now(); }
    double upload_seconds() const {
        return begin != Clock::time_point{} && ready >= begin
            ? std::chrono::duration<double>(ready - begin).count() : -1.;
    }
    double solve_seconds() const {
        return ready != Clock::time_point{} && point >= ready
            ? std::chrono::duration<double>(point - ready).count() : -1.;
    }
};
} // namespace ihpr_time
