    if (difference.before && !checkpoint.original_ready) {
        const auto phase = time_now();
        auto on_failure = hprlp::make_scope_exit([&] { release_host_point(result); });
        difference.restore(result);
        on_failure.release();
        result.timing.total_time += time_since(phase);
    }
