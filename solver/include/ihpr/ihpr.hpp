#pragma once
#include "certificate.h"
#include <climits>
#include <limits>
#include <string>
#include <vector>

namespace ihpr {

// Automatic uses the same file-extension and build rules as the launcher.
// QP and QCQP share a reader and the lifted QP driver.
enum class Family { Automatic, LP, QP, QCQP, SOCP };
struct Model {
    std::string file;
    Family family = Family::Automatic;
};

struct Options {
    double tolerance = 1e-6;
    double seconds = 1000.;
    int max_iterations = INT_MAX;
    int log_level = 2;
    int log_interval = -1;  // -1 uses the method cadence, 0 retains phase endpoints
    int log_width = 0;      // 0 uses the existing display width selection
    std::string mode;       // empty selects the family default
    std::string output;     // empty skips export. Use a fresh path for a point or proof.
};

enum class CallStatus { Ok, InvalidArgument, Unsupported, Failed };
enum class Artifact { None, Point, ExtendedPoint, UnitCertificate, Direction };
inline constexpr double unavailable = std::numeric_limits<double>::quiet_NaN();

struct Metrics {
    double primal = unavailable, dual = unavailable;  // displayed objectives, including offset
    double primal_relative = unavailable, primal_absolute = unavailable;
    double dual_relative = unavailable, dual_absolute = unavailable;
    double relative_gap = unavailable;                // excludes the common objective constant
};
struct Work {
    long long hpr = 0, newton = 0;
    long long interior = 0;  // includes interior Newton corrections, overlaps newton
    long long trials = 0;
    long long generation = 0, projection = 0, factorizations = 0, linear_solves = 0;
    long long restarts = 0;  // -1 when the device controls the restart count
    long long audits = 0, confirmations = 0, unconfirmed = 0, rhs = 0;
    std::vector<std::string> attempts;
    unsigned omitted_attempts = 0;
};
struct Timing {
    double read = unavailable, upload = unavailable, pre_upload_work = unavailable;
    double overlap = unavailable, context = unavailable;
    double device = unavailable, solve = unavailable, wall = unavailable;
    long long recovered_ns = 0;  // steady clock, zero if no recorded recovery
};
struct Result {
    CallStatus call = CallStatus::Failed;
    std::string message, status, mode, route, finish, fallback;
    bool examined = false, passed = false, candidate = false, direction = false;
    Metrics metrics;
    Work work;
    Timing timing;
    IHPRCertificate certificate{};
    Artifact artifact = Artifact::None;  // describes a successfully written file only
    std::string output;
    bool optimal() const { return call == CallStatus::Ok && status == "OPTIMAL" && passed; }
};

namespace detail {
// The string parameter also makes a mismatched standard library ABI a link error.
Result solve_file(const std::string& path, Family family, const Options& options);
}

// Synchronous. Returned data is owned by the caller. A completed call can end
// at a limit, with a rejected point, or with a certificate instead of an optimum.
inline Result solve(const Model& model, const Options& options = {}) {
    return detail::solve_file(model.file, model.family, options);
}
} // namespace ihpr
