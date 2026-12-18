// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Entry/restart options, including retained legacy-row configuration.

HPRLP_FLOAT sieved_enter_residual() {
    static const HPRLP_FLOAT threshold = []() {
        const char *value =
            std::getenv("HPRLP_SIEVED_ENTER_RESIDUAL_OVERRIDE");
        if (value == nullptr || *value == '\0') {
            return HPRLP_SIEVED_ENTER_RESIDUAL;
        }
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) ||
            parsed <= 0.0) {
            std::cerr
                << "Ignoring invalid HPRLP_SIEVED_ENTER_RESIDUAL_OVERRIDE='"
                << value << "'; using " << HPRLP_SIEVED_ENTER_RESIDUAL
                << std::endl;
            return HPRLP_SIEVED_ENTER_RESIDUAL;
        }
        std::cout << "Sieved matrix entry residual override: "
                  << parsed << " (default "
                  << HPRLP_SIEVED_ENTER_RESIDUAL << ")" << std::endl;
        return static_cast<HPRLP_FLOAT>(parsed);
    }();
    return threshold;
}

bool recompute_sieved_prebuild_mask() {
    static const bool enabled = []() {
        const char *value =
            std::getenv("HPRLP_SIEVED_RECOMPUTE_PREBUILD_MASK");
        if (value == nullptr) return false;
        const std::string setting(value);
        const bool result = setting == "1" || setting == "true" ||
            setting == "TRUE" || setting == "yes" || setting == "YES";
        if (result) {
            std::cout << "Sieved matrix prebuild mask recomputation: enabled"
                      << std::endl;
        }
        return result;
    }();
    return enabled;
}

HPRLP_FLOAT sieved_prebuild_enter_ratio() {
    static const HPRLP_FLOAT ratio = []() {
        const char *value =
            std::getenv("HPRLP_SIEVED_PREBUILD_ENTER_RATIO_OVERRIDE");
        if (value == nullptr || *value == '\0') {
            return HPRLP_SIEVED_ENTER_RATIO;
        }
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) ||
            parsed <= 0.0 || parsed >= 1.0) {
            std::cerr
                << "Ignoring invalid "
                   "HPRLP_SIEVED_PREBUILD_ENTER_RATIO_OVERRIDE='"
                << value << "'; using " << HPRLP_SIEVED_ENTER_RATIO
                << std::endl;
            return HPRLP_SIEVED_ENTER_RATIO;
        }
        std::cout << "Sieved matrix prebuild entry ratio override: "
                  << parsed << " (default " << HPRLP_SIEVED_ENTER_RATIO
                  << ")" << std::endl;
        return static_cast<HPRLP_FLOAT>(parsed);
    }();
    return ratio;
}

bool sieved_restart_mask_reset_enabled() {
    static const bool enabled = []() {
        const char *value =
            std::getenv("HPRLP_SIEVED_RESET_MASK_ON_RESTART");
        if (value == nullptr) {
            return constants::DEFAULT_SIEVED_RESET_MASK_ON_RESTART;
        }
        const std::string setting(value);
        const bool result = setting == "1" || setting == "true" ||
            setting == "TRUE" || setting == "yes" || setting == "YES";
        if (result) {
            std::cout << "Sieved matrix restart mask reset: enabled"
                      << std::endl;
        }
        return result;
    }();
    return enabled;
}

HPRLP_FLOAT sieved_restart_mask_min_recovery() {
    static const HPRLP_FLOAT recovery = []() {
        const char *value =
            std::getenv("HPRLP_SIEVED_RESTART_MASK_MIN_RECOVERY");
        if (value == nullptr || *value == '\0') {
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_RECOVERY;
        }
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) ||
            parsed < 0.0 || parsed >= 1.0) {
            std::cerr
                << "Ignoring invalid "
                   "HPRLP_SIEVED_RESTART_MASK_MIN_RECOVERY='"
                << value << "'; using "
                << constants::DEFAULT_SIEVED_RESTART_MASK_MIN_RECOVERY
                << std::endl;
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_RECOVERY;
        }
        return static_cast<HPRLP_FLOAT>(parsed);
    }();
    return recovery;
}

long long sieved_restart_mask_min_saved_columns() {
    static const long long min_saved_columns = []() {
        const char *value = std::getenv(
            "HPRLP_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS");
        if (value == nullptr || *value == '\0') {
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS;
        }
        char *end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || parsed < 0) {
            std::cerr
                << "Ignoring invalid "
                   "HPRLP_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS='"
                << value << "'; using "
                << constants::DEFAULT_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS
                << std::endl;
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS;
        }
        return parsed;
    }();
    return min_saved_columns;
}

long long sieved_restart_mask_min_current_columns() {
    static const long long min_current_columns = []() {
        const char *value = std::getenv(
            "HPRLP_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS");
        if (value == nullptr || *value == '\0') {
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS;
        }
        char *end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || parsed < 0) {
            std::cerr
                << "Ignoring invalid "
                   "HPRLP_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS='"
                << value << "'; using "
                << constants::DEFAULT_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS
                << std::endl;
            return constants::DEFAULT_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS;
        }
        return parsed;
    }();
    return min_current_columns;
}

bool sieved_rows_enabled() {
    static const bool enabled = []() {
        const char *value = std::getenv("HPRLP_USE_ROW_SIEVING");
        if (value == nullptr || *value == '\0') {
            std::cout << "Legacy row candidate setting retained; Note row/column selection is owned by the restart-epoch dispatcher"
                      << std::endl;
            return constants::DEFAULT_USE_ROW_SIEVING;
        }
        const std::string setting(value);
        if (setting == "0" || setting == "false" || setting == "FALSE" ||
            setting == "no" || setting == "NO") {
            std::cout << "Adaptive row/column sieving: row candidate "
                         "disabled by HPRLP_USE_ROW_SIEVING"
                      << std::endl;
            return false;
        }
        if (setting == "1" || setting == "true" || setting == "TRUE" ||
            setting == "yes" || setting == "YES") {
            std::cout << "Legacy row candidate setting retained; Note row/column selection is owned by the restart-epoch dispatcher"
                      << std::endl;
            return true;
        }
        std::cerr << "Ignoring invalid HPRLP_USE_ROW_SIEVING='" << value
                  << "'; adaptive row/column sieving remains enabled"
                  << std::endl;
        return constants::DEFAULT_USE_ROW_SIEVING;
    }();
    return enabled;
}

HPRLP_FLOAT sieved_row_enter_ratio() {
    static const HPRLP_FLOAT ratio = []() {
        constexpr HPRLP_FLOAT default_ratio = 0.40;
        const char *value = std::getenv(
            "HPRLP_SIEVED_ROW_ENTER_RATIO_OVERRIDE");
        if (value == nullptr || *value == '\0') return default_ratio;
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) ||
            parsed <= 0.0 || parsed >= 1.0) {
            std::cerr << "Ignoring invalid "
                "HPRLP_SIEVED_ROW_ENTER_RATIO_OVERRIDE='" << value
                      << "'; using " << default_ratio << std::endl;
            return default_ratio;
        }
        std::cout << "Row sieving entry ratio override: " << parsed
                  << " (default " << default_ratio << ")" << std::endl;
        return static_cast<HPRLP_FLOAT>(parsed);
    }();
    return ratio;
}

HPRLP_FLOAT sieved_row_y_nnz_ratio() {
    static const HPRLP_FLOAT ratio = []() {
        constexpr HPRLP_FLOAT default_ratio = 0.50;
        const char *value = std::getenv(
            "HPRLP_SIEVED_ROW_Y_NNZ_RATIO");
        if (value == nullptr || *value == '\0') return default_ratio;
        char *end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) ||
            parsed < 0.0 || parsed > 1.0) {
            std::cerr << "Ignoring invalid "
                "HPRLP_SIEVED_ROW_Y_NNZ_RATIO='" << value
                      << "'; using " << default_ratio << std::endl;
            return default_ratio;
        }
        return static_cast<HPRLP_FLOAT>(parsed);
    }();
    return ratio;
}

bool sieved_adaptive_row_rebase_enabled() {
    const char *value = std::getenv("HPRLP_DISABLE_ADAPTIVE_ROW_REBASE");
    return value == nullptr || std::string(value) != "1";
}

bool sieved_row_backend_profile_enabled() {
    const char *value = std::getenv("HPRLP_PROFILE_ROW_BACKEND_AUTOTUNE");
    return value != nullptr && std::string(value) != "0";
}

bool sieved_row_compressed_autotune_enabled() {
    const char *value =
        std::getenv("HPRLP_USE_ROW_COMPRESSED_AUTOTUNE");
    if (value == nullptr) {
        return constants::DEFAULT_USE_ROW_COMPRESSED_AUTOTUNE;
    }
    const std::string setting(value);
    return setting != "0" && setting != "false" && setting != "FALSE" &&
        setting != "no" && setting != "NO";
}
