#include "lp_format.h"
#include <array>
#include <cstring>
#include <algorithm>
#include <omp.h>
#include <fcntl.h>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) && defined(__GNUC__)
#include <cstddef>
#include <memory>
#include <new>
#include <immintrin.h>
#endif

namespace ihpr {
namespace {
using Text = std::string_view;

Text first(Text s) {
    auto i = s.find_first_not_of(" \t\r");
    if (i == Text::npos) return {};
    s.remove_prefix(i);
    return s.substr(0, s.find_first_of(" \t\r"));
}

#if defined(__x86_64__) && defined(__GNUC__)
// A sufficient proof of eligibility for short, plain cards. Fall through to
// the original inspection for anything outside this representation.
namespace canonical {
constexpr int parts = 8;

struct Segment {
    std::array<Text, 8> headers;
    unsigned count = 0;
    bool valid = false;
};

static bool bound(const char *p, const char *stop) {
    if (stop - p < 4 || p[0] != ' ' || p[3] != ' ') return false;
    unsigned kind = (static_cast<unsigned char>(p[1]) << 8) | static_cast<unsigned char>(p[2]);
    switch (kind) {
    case ('U' << 8) + 'P':
    case ('L' << 8) + 'O':
    case ('F' << 8) + 'R':
    case ('F' << 8) + 'X':
    case ('M' << 8) + 'I':
    case ('P' << 8) + 'L':
        return true;
    default:
        return false;
    }
}

__attribute__((target("avx512bw,avx512f"))) static bool scan(const char *p, const char *stop, Segment &out,
                                                             bool bounds) {
    unsigned carry = 0;
    unsigned long long first_bit = 1;
    for (; p < stop;) {
        auto width = static_cast<unsigned>(std::min<std::ptrdiff_t>(stop - p, 64));
        const unsigned long long live = width == 64 ? ~0ull : (1ull << width) - 1;
        auto bytes = _mm512_maskz_loadu_epi8(live, p);
        auto matches = [&](char v) __attribute__((target("avx512bw,avx512f"))) {
            return _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8(v));
        };
        auto nl = matches('\n');
        auto starts = (first_bit | (nl << 1)) & live;
        first_bit = nl >> 63;
        const char *end = p + width;
        if (bounds) {
            while (starts) {
                const char *head = p + __builtin_ctzll(starts);
                starts &= starts - 1;
                if (!bound(head, stop)) return false;
            }
        } else {
            if (live & (matches(0) | matches('\''))) return false;
            // Lines crossing the 64-byte boundary are the only ones
            // that can reach the reader's length limit.
            if (nl) {
                if (carry + __builtin_ctzll(nl) >= 256) return false;
                carry = width - (64 - __builtin_clzll(nl));
            } else {
                carry += width;
                if (carry >= 256) return false;
            }
            auto other = starts & ~(matches(' ') | matches('\t') | matches('\r') | nl);
            while (other) {
                const char *head = p + __builtin_ctzll(other);
                other &= other - 1;
                if (*head == '*' || *head == '&') continue;
                if (out.count == out.headers.size()) return false;
                auto next = static_cast<const char *>(std::memchr(head, '\n', stop - head));
                out.headers[out.count++] = Text(head, (next ? next : stop) - head);
            }
        }
        p = end;
    }
    return true;
}

static bool slice(Text input, std::array<Segment, parts> &x, bool bounds) {
    auto begin = input.data(), end = begin + input.size();
    std::array<const char *, parts + 1> pos;
    pos[0] = begin;
    pos[parts] = end;
    for (int i = 1; i < parts; ++i) {
        const char *p = begin + input.size() * i / parts;
        // Avoid walking across an entire malformed line when partitioning.
        auto limit = p + std::min<std::ptrdiff_t>(end - p, 256);
        while (p > begin && p < limit && p[-1] != '\n')
            ++p;
        if (p != end && p > begin && p[-1] != '\n') return false;
        pos[i] = p;
    }
    int threads = std::min(parts, omp_get_max_threads());
#pragma omp parallel for num_threads(threads) if (input.size() >= (1u << 20))
    for (int i = 0; i < parts; ++i)
        x[i].valid = scan(pos[i], pos[i + 1], x[i], bounds);
    for (const auto &s : x)
        if (!s.valid) return false;
    return true;
}

// Scan record-aligned spans into reusable buffers. Retain only section
// headers with their absolute byte offsets for a second pass on bounds.
// A short read or any ambiguous input returns to the mapped inspection.
struct Saved {
    struct Card {
        char text[256];
        unsigned n;
        off_t offset;
    };

    std::array<Card, 8> header{};
    unsigned count = 0;
    bool valid = false;
};

static bool stream_segment(int fd, off_t p, off_t end, Saved &result, bool bounds, size_t bytes) {
    result.count = 0;
    if (p == end) return true;
    std::unique_ptr<char[]> buffer(new (std::nothrow) char[bytes]);
    if (!buffer) return false;
    auto x = buffer.get();
    while (p < end) {
        size_t n = std::min<off_t>(end - p, bytes);
        if (pread(fd, x, n, p) != ssize_t(n)) return false;
        if (p + off_t(n) < end) {
            size_t limit = n - 256;
            while (n > limit && x[n - 1] != '\n')
                --n;
            if (n <= limit) return false;
        }
        Segment part;
        if (!scan(x, x + n, part, bounds)) return false;
        if (result.count + part.count > result.header.size()) return false;
        for (unsigned k = 0; k < part.count; k++) {
            auto line = part.headers[k];
            if (line.size() >= 256) return false;
            auto &r = result.header[result.count++];
            r.n = unsigned(line.size());
            r.offset = p + (line.data() - x);
            std::memcpy(r.text, line.data(), r.n);
        }
        p += n;
    }
    return true;
}

static bool chunks(int fd, off_t begin, off_t end, std::array<Saved, parts> &x, bool bounds, size_t bytes) {
    if (begin == end) return true;
    std::array<off_t, parts + 1> pos;
    pos[0] = begin;
    pos[parts] = end;
    for (int i = 1; i < parts; ++i) {
        auto j = begin + (end - begin) / parts * i;
        if (j == begin) {
            pos[i] = j;
            continue;
        }
        char line[256];
        size_t n = std::min<off_t>(256, end - j + 1);
        if (pread(fd, line, n, j - 1) != ssize_t(n)) return false;
        auto nl = static_cast<char *>(std::memchr(line, '\n', n));
        if (!nl && j - 1 + off_t(n) < end) return false;
        pos[i] = nl ? j + (nl - line) : end;
        if (pos[i] < pos[i - 1]) return false;
    }
    int threads = std::min(parts, omp_get_max_threads());
#pragma omp parallel for num_threads(threads) if (end - begin >= (1 << 20))
    for (int i = 0; i < parts; ++i)
        x[i].valid = stream_segment(fd, pos[i], pos[i + 1], x[i], bounds, bytes);
    for (auto &e : x)
        if (!e.valid) return false;
    return true;
}

// Both fast paths prove the same predicate. Use file offsets even for a
// mapping, so an accepted section range never depends on buffer lifetime.
struct Sections {
    bool rows = false;
    bool columns = false;
    off_t bounds = -1;
    off_t stop = -1;

    bool accept(Text line, off_t offset) {
        if (stop >= 0) return false;
        const auto tag = first(line);
        if (tag == "ENDATA")
            stop = offset;
        else if (bounds >= 0)
            return false;
        else if (tag == "ROWS")
            rows = true;
        else if (tag == "COLUMNS")
            columns = true;
        else if (tag == "BOUNDS")
            bounds = offset + off_t(line.size()) + 1;
        else if (tag != "NAME" && tag != "RHS" && tag != "RANGES")
            return false;
        return true;
    }

    bool complete() const { return rows && columns && stop >= 0 && stop >= bounds; }
};

static bool buffered_cards(int fd, off_t end) {
    constexpr size_t bytes = 1u << 18;
    if (end < (1 << 23) || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512f"))
        return false;
    std::array<Saved, parts> x;
    if (!chunks(fd, 0, end, x, false, bytes)) return false;
    Sections sections;
    for (const auto &s : x)
        for (unsigned i = 0; i < s.count; ++i) {
            const auto &h = s.header[i];
            if (!sections.accept(Text(h.text, h.n), h.offset)) return false;
        }
    if (!sections.complete()) return false;
    return sections.bounds < 0 || chunks(fd, sections.bounds, sections.stop, x, true, bytes);
}

static bool eligible(Text input) {
    if (input.size() < (1u << 16) || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512f"))
        return false;
    std::array<Segment, parts> x;
    if (!slice(input, x, false)) return false;
    Sections sections;
    for (const auto &s : x)
        for (unsigned i = 0; i < s.count; ++i) {
            const auto header = s.headers[i];
            if (!sections.accept(header, header.data() - input.data())) return false;
        }
    if (!sections.complete()) return false;
    return sections.bounds < 0 ||
           slice(input.substr(sections.bounds, sections.stop - sections.bounds), x, true);
}
}
#endif

// HPR-LP reads an LP even if the file has quadratic sections. Inspect the
// section tags before selecting a reader. Do not build any numeric arrays.
const char *inspect(Text file) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (canonical::eligible(file)) return nullptr;
#endif
    constexpr int blocks = 8;

    // A valid LP has at most eight distinct section headers. If a block
    // exceeds this bound, leave parsing and validation to the general reader.
    struct Part {
        std::array<Text, 8> headers;
        size_t count = 0;
        bool invalid = false;
    };

    std::array<Part, blocks> parts;
    const char *begin = file.data(), *end = begin + file.size();
    const int threads = std::min(blocks, omp_get_max_threads());
#pragma omp parallel for if (file.size() >= (1u << 20)) num_threads(threads)
    for (int i = 0; i < blocks; ++i) {
        auto &part = parts[i];
        const char *p = begin + file.size() * i / blocks;
        const char *stop = begin + file.size() * (i + 1) / blocks;
        if (p > begin)
            while (p < stop && p[-1] != '\n')
                ++p;
        while (p < stop) {
            auto next = static_cast<const char *>(std::memchr(p, '\n', end - p));
            Text line(p, (next ? next : end) - p);
            p = next ? next + 1 : end;
            if (line.empty()) continue;
            if (line.size() >= 1023) {
                part.invalid = true;
                break;
            }
            if (line[0] == '*' || line[0] == '&') continue;
            if (line.size() >= 256 || line.find('\0') != Text::npos ||
                line.find("'MARKER'") != Text::npos) {
                part.invalid = true;
                break;
            }
            if (line[0] != ' ' && line[0] != '\t' && line[0] != '\r') {
                if (part.count == part.headers.size()) {
                    part.invalid = true;
                    break;
                }
                part.headers[part.count++] = line;
            }
        }
    }
    bool rows = false, columns = false, done = false;
    for (const auto &part : parts) {
        if (part.invalid) return "unsupported_card";
        for (size_t i = 0; i < part.count; ++i) {
            const auto header = part.headers[i];
            if (done) return "trailing_section";
            auto tag = first(header);
            if (tag == "ROWS")
                rows = true;
            else if (tag == "COLUMNS")
                columns = true;
            else if (tag == "ENDATA")
                done = true;
            else if (tag == "QUADOBJ" || tag == "QMATRIX" || tag == "QCMATRIX")
                return "quadratic";
            else if (tag == "OBJSENSE" || tag == "BOUNDS") {
                bool sense = tag == "OBJSENSE";
                auto value = first(header.substr(tag.size()));
                if (sense && !value.empty() && value != "MIN") return "objective_sense";
                const char *p = header.data() + header.size();
                while (p < end && ++p < end) {
                    if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n' && *p != '*' && *p != '&')
                        break;
                    auto next = static_cast<const char *>(std::memchr(p, '\n', end - p));
                    auto kind = first(Text(p, (next ? next : end) - p));
                    p = next ? next : end;
                    if (kind.empty() || kind.front() == '*' || kind.front() == '&') continue;
                    if (sense ? kind != "MIN"
                              : kind != "LO" && kind != "UP" && kind != "FR" && kind != "FX" &&
                                    kind != "MI" && kind != "PL")
                        return "unsupported_card";
                }
            } else if (tag != "NAME" && tag != "RHS" && tag != "RANGES")
                return "unsupported_section";
        }
    }
    return rows && columns && done ? nullptr : "missing_section";
}
}

const char *other_format(const char *path) {
    if (!path || !*path) return "unreadable";
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return "unreadable";
    struct stat st{};
    void *m = MAP_FAILED;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0) {
#if defined(__x86_64__) && defined(__GNUC__)
        if (canonical::buffered_cards(fd, st.st_size)) {
            close(fd);
            return nullptr;
        }
#endif
        m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    if (m == MAP_FAILED) return "unreadable";
    auto reason = inspect(Text(static_cast<const char *>(m), st.st_size));
    munmap(m, st.st_size);
    return reason;
}
}
