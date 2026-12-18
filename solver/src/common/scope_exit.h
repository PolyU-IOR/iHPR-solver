#ifndef HPRLP_SCOPE_EXIT_H
#define HPRLP_SCOPE_EXIT_H
#include <cstdio>
#include <utility>

namespace hprlp {
template<class F> class ScopeExit {
    F cleanup_;
    bool active_ = true;
public:
    explicit ScopeExit(F cleanup) : cleanup_(std::move(cleanup)) {}
    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ~ScopeExit() noexcept {
        if (!active_) return;
        try { cleanup_(); }
        catch (...) { std::fputs("[warning] exception during resource cleanup\n", stderr); }
    }
    void release() noexcept { active_ = false; }
};
template<class F> ScopeExit<F> make_scope_exit(F cleanup) {
    return ScopeExit<F>(std::move(cleanup));
}
}
#endif
