struct MpsMode {
    const char* requested;
    CCMethod method = CC_MAP_AUTO;
    bool file_lp = false, prefix = false, valid = false;

    explicit MpsMode(const char* name) : requested(name) {
        std::string mode = name;
        if (mode == "gpu-d1") method = CC_MAP_D1;
        else if (mode == "gpu-d2") method = CC_MAP_D2;
        else if (mode == "gpu-p1") method = CC_MAP_P1;
        else if (mode == "gpu-d2-sgs") method = CC_MAP_D2_SGS;
        else if (mode == "gpu-d1-sgs") method = CC_MAP_D1_SGS;
        else if (mode == "gpu-d1-block") method = CC_MAP_D1_BLOCK;
        else if (mode == "gpu-d1-scaled") method = CC_MAP_D1_SCALED;
#ifdef CC_DIRECT
        else if (mode == "gpu-metric") method = CC_MAP_METRIC;
#endif
        else if (mode == "gpu-hpr" || mode == "gpu") method = CC_MAP_HPR;
#ifdef CC_WITH_HPRLP
        file_lp = mode == "gpu-lp" || mode == "gpu-auto-lp" || mode == "gpu-lp-extended";
        if (file_lp) method = CC_MAP_HPR;
        prefix = mode == "gpu-prefix";
        if (prefix) mode = "gpu-plain";
#endif
        valid = method != CC_MAP_AUTO || mode == "gpu-plain";
    }
};
