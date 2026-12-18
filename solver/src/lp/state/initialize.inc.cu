static int initialize_device(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        std::cerr << "[error] Failed to set CUDA device " << device_id << ": "
                  << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    // Leave context cleanup to the CUDA runtime; resetting it here can
    // invalidate resources still owned by language bindings.

    return 0;
}

static HPRLP_results make_error_result(const char *status) {
    HPRLP_results result;
    std::strncpy(result.status, status, sizeof(result.status) - 1);
    result.status[sizeof(result.status) - 1] = '\0';
    result.iter = 0;
    result.time = 0.0;
    result.primal_obj = 0.0;
    result.residuals = 0.0;
    result.gap = 0.0;
    result.x = nullptr;
    result.y = nullptr;
    result.z = nullptr;
    return result;
}
