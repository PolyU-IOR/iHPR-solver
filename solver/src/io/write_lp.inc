HPRQPStatus FileSolution::save(const char *output) const {
    if(output&&*output&&ihpr_certify::found(certificate))
        return ihpr_certify::save(output,certificate)?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
    if (!output || !recovered()) return HPRQP_STATUS_INVALID_ARGUMENT;
    if (fallback) return cc_gpu_save(device.get(), output);
    // A zero dimension forces legacy readers to reject an extended file.
    const auto &terms=price_terms();
    const std::uint64_t shape[] = {n, m}, header[]={0,0x3130505852504849ULL,n,m,terms.size()};
    bool xp=format==PriceFormat::Extended;
    auto *file = std::fopen(output, "wbx");
    if (!file) return HPRQP_STATUS_INVALID_ARGUMENT;
    bool ok = std::fwrite(xp?header:shape, xp?sizeof(header):sizeof(shape), 1, file) == 1 &&
              std::fwrite(lp.x, sizeof(double), n, file) == n &&
              (!m || std::fwrite(lp.y, sizeof(double), m, file) == m) &&
              std::fwrite(lp.z, sizeof(double), n, file) == n;
    for (auto v:terms) {
        std::uint64_t j=v.column;
        ok=ok && std::fwrite(&j,sizeof j,1,file)==1 &&
                 std::fwrite(&v.value,sizeof v.value,1,file)==1;
    }
    if (std::fclose(file) || !ok) {
        std::remove(output);
        return HPRQP_STATUS_INVALID_ARGUMENT;
    }
    return HPRQP_STATUS_OK;
}
