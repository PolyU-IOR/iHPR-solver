    struct D1Limits {
        bool bounded, sparse;
        int examine;
    };

    // Cap symbolic work before the factorization memory estimate.
    // The D1 sweep itself uses linear storage, even with high fill.
    static D1Limits d1_limits(size_t rows, size_t nnz) {
        const bool bounded = rows <= 131072 && nnz <= 4000000 &&
                             (rows <= 16384 || nnz <= 64 * rows);
        const bool sparse = rows <= (1u << 22) && nnz <= 16000000 && nnz <= 8 * rows;
        int examine = 32768;
        if (bounded || sparse) examine = (!bounded || nnz > 1000000) ? 4096 : 1024;
        return {bounded, sparse, examine};
    }
