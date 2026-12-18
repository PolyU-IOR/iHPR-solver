#include "row_sparsify.h"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace hprlp { namespace row_sparsify {
Options environment_options(int device) {
    Options options;options.device=device;
    const char* value=std::getenv("HPRLP_ROW_SPARSIFY");
    if(!value || !*value) value="gpu";
    if(!std::strcmp(value,"0") || !std::strcmp(value,"off") || !std::strcmp(value,"false")) {options.backend=Backend::Off;return options;}
    if(!std::strcmp(value,"cpu")) options.backend=Backend::Cpu;
    else if(!std::strcmp(value,"gpu") || !std::strcmp(value,"1") || !std::strcmp(value,"true")) options.backend=Backend::Gpu;
    else {std::cerr<<"[warning] Unknown HPRLP_ROW_SPARSIFY; row sparsification disabled\n";options.backend=Backend::Off;return options;}
    if(const char* limit=std::getenv("HPRLP_ROW_SPARSIFY_MAX_CHAIN")) {
        try {std::size_t consumed=0;options.max_chain=std::stoi(limit,&consumed);
            if(consumed!=std::strlen(limit) || options.max_chain<1) throw std::invalid_argument("chain");}
        catch(...) {std::cerr<<"[warning] Invalid HPRLP_ROW_SPARSIFY_MAX_CHAIN; row sparsification disabled\n";options.backend=Backend::Off;}
    }
    return options;
}
}}
