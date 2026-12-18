#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../../src/lp/scaling/rms_policy.h"
#include "../../../src/common/scope_exit.h"
#include <cassert>
#include <climits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace hprlp::rms;
    assert(virtual_dimensions_supported(0, 0));
    assert(checked_virtual_size(INT_MAX - 1, 0) == INT_MAX);
    assert(checked_virtual_size(INT_MAX / 2, INT_MAX / 2) == INT_MAX);
    for (auto dims : {std::pair<int,int>{INT_MAX, 0}, {INT_MAX, INT_MAX}, {-1, 2}}) {
        assert(!virtual_dimensions_supported(dims.first, dims.second));
        bool threw = false;
        try { (void)checked_virtual_size(dims.first, dims.second); }
        catch (const std::overflow_error &) { threw = true; }
        assert(threw);
    }
    assert(launch_blocks(INT_MAX, 256) == 8388608);
    assert(launch_blocks(0, 256) == 1);
    std::vector<int> released;
    try {
        auto model = hprlp::make_scope_exit([&] { released.push_back(3); });
        auto scaling = hprlp::make_scope_exit([&] { released.push_back(2); });
        auto workspace = hprlp::make_scope_exit([&] { released.push_back(1); });
        throw std::runtime_error("injected setup failure");
    } catch (const std::runtime_error &) {}
    assert((released == std::vector<int>{1, 2, 3}));
    released.clear();
    {
        auto completed = hprlp::make_scope_exit([&] { released.push_back(0); });
        completed.release();
    }
    assert(released.empty());
    try {
        auto next = hprlp::make_scope_exit([&] { released.push_back(1); });
        auto failing = hprlp::make_scope_exit([] { throw std::runtime_error("cleanup failure"); });
        throw std::logic_error("original failure");
    } catch (const std::logic_error &) { released.push_back(2); }
    assert((released == std::vector<int>{1, 2}));
}
