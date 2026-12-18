// Host-only regression tests for the format guard. No reader, CUDA context,
// models, benchmark names or reference answers are needed.
#include "../../src/io/lp_format.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
struct TemporaryFile {
    std::string path;

    TemporaryFile() {
        char name[] = "ihpr-format-XXXXXX";
        const int fd = mkstemp(name);
        if (fd == -1) throw std::runtime_error("cannot create test file");
        close(fd);
        path = name;
    }

    TemporaryFile(const TemporaryFile &) = delete;
    TemporaryFile &operator=(const TemporaryFile &) = delete;

    ~TemporaryFile() { std::remove(path.c_str()); }
};

const std::string prefix = "NAME READER\nROWS\n N COST\n G LIMIT\nCOLUMNS\n X COST 1 LIMIT 1\n";
const std::string rhs = "RHS\n B LIMIT 1\n";
const std::string end = "ENDATA\n";

std::string comments(size_t bytes) {
    const std::string block = "*" + std::string(62, ' ') + "\n";
    std::string out;
    out.reserve(bytes);
    while (bytes >= block.size()) {
        out += block;
        bytes -= block.size();
    }
    if (bytes == 1) out += '\n';
    if (bytes > 1) out += "*" + std::string(bytes - 2, ' ') + "\n";
    return out;
}
} // namespace

int main() try {
    TemporaryFile input;
    int count = 0;
    auto check = [&](const std::string &model, const char *expected) {
        std::ofstream out(input.path, std::ios::binary | std::ios::trunc);
        out.write(model.data(), static_cast<std::streamsize>(model.size()));
        out.close();
        if (!out) throw std::runtime_error("cannot write test file");
        const char *why = ihpr::other_format(input.path.c_str());
        ++count;
        if ((why == nullptr) != (expected == nullptr) ||
            (why && expected && std::strcmp(why, expected) != 0)) {
            std::cerr << "Probe " << count << " at size " << model.size() << " expected "
                      << (expected ? expected : "LP") << " and received " << (why ? why : "LP") << '\n';
            throw std::runtime_error("unexpected format classification");
        }
    };
    if (!ihpr::other_format(nullptr) || !ihpr::other_format("") || !ihpr::other_format("."))
        throw std::runtime_error("invalid path accepted");
    check("", "unreadable");
    check(prefix + rhs, "missing_section");
    check(prefix + rhs + end + "ROWS\n", "trailing_section");
    check(prefix + rhs + "FOO\n" + end, "unsupported_section");
    check("OBJSENSE MAX\n" + prefix + end, "objective_sense");
    check("OBJSENSE\n MAX\n" + prefix + end, "unsupported_card");
    check("OBJSENSE\n MIN\n" + prefix + end, nullptr);
    check(prefix + rhs + "ENDATA", nullptr);
    check("NAME READER\r\nROWS\r\n N COST\r\nCOLUMNS\r\n X COST 3\r\nENDATA\r\n", nullptr);
    for (const auto *bound : {"LO", "UP", "FR", "FX", "MI", "PL"})
        check(prefix + rhs + "BOUNDS\n " + bound + " B X 1\n" + end, nullptr);
    for (const auto *bound : {"BV", "LI", "UI", "SC", "SI"})
        check(prefix + rhs + "BOUNDS\n " + bound + " B X 1\n" + end, "unsupported_card");

    // Exercise the scalar, mapped-vector and buffered-vector paths. Place a
    // non-LP section on both sides of chunk, vector and parallel-scan splits.
    for (const size_t span : {64u, 1u << 16, 1u << 18, 1u << 20, 1u << 23}) {
        for (const int shift : {-1, 0, 1}) {
            const auto stem = prefix + comments(span + shift - prefix.size());
            check(stem + rhs + "BOUNDS\n UP B X 4\n" + end, nullptr);
            check(stem + " M 'MARKER' 'INTORG'\n" + rhs + end, "unsupported_card");
            check(stem + rhs + "BOUNDS\n BV B X\n" + end, "unsupported_card");
            check(stem + " " + std::string(255, '1') + "\n" + rhs + end, "unsupported_card");
            check(stem + std::string(" A\0B\n", 5) + rhs + end, "unsupported_card");
            for (const auto *tag : {"QUADOBJ", "QMATRIX", "QCMATRIX LIMIT"})
                check(stem + tag + "\n X X 1\n" + end, "quadratic");
        }
    }
    std::cout << count << " format checks and 3 path checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
