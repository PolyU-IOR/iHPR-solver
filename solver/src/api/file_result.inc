const std::vector<ihpr_price::Term> &FileSolution::price_terms() const {
    static const std::vector<ihpr_price::Term> none;
    return format==PriceFormat::Extended && prices.valid && !std::strcmp(lp.status,"POSTSOLVE_FAILED")
           ? prices.tail : none;
}

FileSolution::~FileSolution() {
    std::free(lp.x);
    std::free(lp.y);
    std::free(lp.z);
}

bool FileSolution::recovered() const {
    return fallback ? general.checked != 0 : lp.x && (!m || lp.y) && lp.z;
}
