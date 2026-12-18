// Free-format MPS card reader. No state persists across calls.
#include "../../include/ihpr/input.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfenv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string_view>
#include <atomic>
#include <functional>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <fstream>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__) && (defined(__GNUC__) || defined(__clang__)) && !defined(CC_READER_ORIGINAL)
#if defined(__SSE2__) && !defined(CC_READER_SCALAR_FIELDS)
#include <emmintrin.h>
#define CC_CARD_SSE2 1
#endif
#if defined(__SIZEOF_INT128__) && __SIZEOF_DOUBLE__ == 8 && defined(__GLIBC__) && !defined(CC_READER_LIBC_DECIMAL)
#define CC_CARD_DECIMAL 1
#endif
#endif

#ifdef __FAST_MATH__
#error "Fast MPS conversion requires IEEE arithmetic"
#endif

namespace {
using Str = std::string_view;
using Id = std::uint32_t;
using CSR = HPRQPMatrixCSR;
using Model = HPRQPModel;
constexpr double inf = std::numeric_limits<double>::infinity();
struct Decline {};
inline void check(bool valid) { if (!valid) throw Decline{}; }

int jobs(size_t size) {
#ifdef _OPENMP
    return size < 32768 ? 1 : std::min(8, omp_get_max_threads());
#else
    (void)size;
    return 1;
#endif
}

// Each worker owns a contiguous range. Never unwind through the OpenMP runtime.
template <class F> void parallel(int count, F fn) {
    if (count == 1) { fn(0); return; }
    int success = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(count) reduction(&:success)
#endif
    for (int j = 0; j < count; ++j) {
        try {
            check(std::fegetround() == FE_TONEAREST);
            fn(j);
        } catch (...) { success = 0; }
    }
    check(success != 0);
}

template <class T> T *allocate(size_t n) {
    if (!n) return nullptr;
    auto *p = static_cast<T *>(std::calloc(n, sizeof(T)));
    if (!p) throw std::bad_alloc();
    return p;
}

void matrix(CSR &a, size_t m, size_t n, size_t nnz) {
    // All coordinates and per-worker scatter positions fit in 32 bits.
    check(m <= INT32_MAX && n <= INT32_MAX && nnz <= INT32_MAX);
    a.owns_data = 1;
    a.nrow = m;
    a.ncol = n;
    a.nnz = nnz;
    a.row_ptr = allocate<size_t>(m + 1);
    a.col_ind = allocate<size_t>(std::max<size_t>(nnz, 1));
    a.values = allocate<double>(std::max<size_t>(nnz, 1));
}

// The card length is at most 1022 bytes. Byte offsets are wider
// than matrix indices, even when the number of cards fits in int.
constexpr std::uint64_t file_limit = (std::uint64_t(1) << 54) - 1;
struct File {
    const char *data;
    size_t size;
#ifdef _WIN32
    std::vector<char> bytes;
    explicit File(const char *name) {
        std::ifstream in(name, std::ios::binary | std::ios::ate);
        size = static_cast<size_t>(in.tellg());
        check(in && size && size <= file_limit);
        bytes.resize(size);
        in.seekg(0);
        check(bool(in.read(bytes.data(), size)));
        data = bytes.data();
    }
#else
    explicit File(const char *name) {
        int fd = open(name, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        check(fd >= 0);
        struct stat st{};
        void *mapping = MAP_FAILED;
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
            static_cast<std::uint64_t>(st.st_size) <= file_limit) {
            size = static_cast<size_t>(st.st_size);
            mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        check(mapping != MAP_FAILED);
        data = static_cast<const char *>(mapping);
    }
    ~File() { munmap(const_cast<char *>(data), size); }
#endif
    File(const File &) = delete;
    File &operator=(const File &) = delete;
};

inline bool space(char c) { return c == ' ' || c == '\t'; }
inline bool digit(char c) { return static_cast<unsigned>(c - '0') < 10; }

struct Fields {
    Str field[5];
    unsigned count = 0;
#ifdef CC_CARD_SSE2
    // Both endpoints of every load lie inside this card. Overlap between
    // the last two loads is intentional. Non-ASCII bytes remain token bytes.
    static unsigned separators(const char *p) {
        __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        __m128i blank = _mm_set1_epi8(32);
        __m128i sep = _mm_or_si128(_mm_cmpeq_epi8(x, blank),
                                    _mm_cmpeq_epi8(x, _mm_set1_epi8(9)));
        __m128i low = _mm_cmpeq_epi8(_mm_subs_epu8(x, blank), _mm_setzero_si128());
        unsigned mask = unsigned(_mm_movemask_epi8(sep));
        check(unsigned(_mm_movemask_epi8(low)) == mask);
        return mask;
    }

    void short_card(Str line) {
        using Bits = std::uint64_t;
        const char *p = line.data();
        unsigned n = unsigned(line.size());
        Bits blank = separators(p);
        if (n > 16) blank |= Bits(separators(p+n-16)) << (n-16);
        if (n > 32) blank |= Bits(separators(p+16)) << 16;
        if (n > 48) blank |= Bits(separators(p+32)) << 32;
        Bits used = ~blank & ((Bits(1)<<n)-1);
        Bits starts = used & ~(used<<1), ends = ~used & (used<<1);
        check(starts != 0);
        do {
            check(count < 5);
            unsigned a = __builtin_ctzll(starts), b = __builtin_ctzll(ends);
            field[count++] = Str(p+a, b-a);
            starts &= starts-1;
            ends &= ends-1;
        } while (starts);
    }
#endif
    explicit Fields(Str line) {
#ifdef CC_CARD_SSE2
        if (line.size() >= 16 && line.size() <= 63) { short_card(line); return; }
#endif
        const char *p = line.data(), *end = p + line.size();
        while (p < end) {
            while (p < end && space(*p)) ++p;
            if (p == end) break;
            const char *s = p;
            while (p < end && static_cast<unsigned char>(*p) > 32) ++p;
            check(p > s && p - s < 256 && count < 5);
            field[count++] = Str(s, p - s);
        }
        check(count > 0);
    }
    Str operator[](unsigned i) const { return field[i]; }
};

#ifdef CC_CARD_DECIMAL
// Convert a validated decimal token exactly to nearest-even binary64.
// The caller bounds its significand to 19 decimal digits and |power| to 27.
// This range contains no subnormal or overflowing nonzero result.
inline double card_decimal(std::uint64_t significand, int power, bool neg) {
    if (!significand) return neg ? -0. : 0.;
    using U64 = std::uint64_t;
    using U128 = unsigned __int128;
    static constexpr auto five = [] {
        std::array<U64, 28> v{};
        v[0] = 1;
        for (unsigned i = 1; i < v.size(); ++i) v[i] = 5*v[i-1];
        return v;
    }();
    // |value| = (n/d) * 2^power. At most one of n,d gets a factor 5^k.
    U128 n = significand, d = 1;
    if (power < 0) d = five[-power];
    else n *= five[power];
    U64 high = U64(n >> 64);
    int lead = high ? 127-__builtin_clzll(high) : 63-__builtin_clzll(U64(n));
    int exp = lead - (63-__builtin_clzll(U64(d)));
    if (exp < 0 ? (n << -exp) < d : n < (d << exp)) --exp;
    // Scale n/d to [2^52,2^53). The quotient includes the hidden bit.
    if (exp < 52) n <<= 52-exp;
    else d <<= exp-52;
    U64 q = U64(n/d);
    U128 r = n-U128(q)*d;
    if (r > d-r || (r == d-r && (q & 1))) ++q;
    // Addition carries a rounded significand of 2^53 into the next exponent.
    U64 bits = (U64(exp+power+1022)<<52) + q;
    bits |= U64(neg)<<63;
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}
#endif

// Remove a single leading sign and decimal point. With at most 15 digits,
// the significand and 10^0 ... 10^22 are exactly representable. One IEEE
// operation then rounds once, as in strtod. Delegate harder inputs to libc.
double number(Str text) {
    const char *p = text.data(), *end = p + text.size();
    bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    const char *first = p;
    std::uint64_t mantissa = 0;
    while (p < end && digit(*p)) mantissa = mantissa * 10 + (*p++ - '0');
    int digits = static_cast<int>(p - first);
    int power = 0;
    if (p < end && *p == '.') {
        first = ++p;
        while (p < end && digit(*p)) mantissa = mantissa * 10 + (*p++ - '0');
        power = static_cast<int>(first - p);
        digits -= power;
    }
    check(digits > 0);
    if (p < end) {
        check(*p == 'e' || *p == 'E' || *p == 'd' || *p == 'D');
        ++p;
        bool minus = p < end && *p == '-';
        if (minus || (p < end && *p == '+')) ++p;
        check(p < end);
        int e = 0;
        while (p < end && digit(*p)) e = std::min(1000, 10 * e + (*p++ - '0'));
        check(p == end);
        power += minus ? -e : e;
    }
    if (digits <= 15 && power >= -22 && power <= 22) {
        static constexpr double powers[] = {
            1., 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
            1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
        double x = static_cast<double>(mantissa);
        if (power < 0) x /= powers[-power];
        else if (power > 0) x *= powers[power];
        return neg ? -x : x;
    }
#ifdef CC_CARD_DECIMAL
    if (digits <= 19 && power >= -27 && power <= 27)
        return card_decimal(mantissa, power, neg);
#endif
    char buffer[256], *tail;
    for (size_t i = 0; i < text.size(); ++i)
        buffer[i] = text[i] == 'D' || text[i] == 'd' ? 'e' : text[i];
    buffer[text.size()] = 0;
    errno = 0;
    double x = std::strtod(buffer, &tail);
    check(errno != ERANGE && tail == buffer + text.size() && std::isfinite(x));
    return x;
}

// An identifier of the form letter + digits gets a direct slot only if
// its prefix is dense enough. Open addressing handles all other names.
// Split staging and publication so no thread reads a partially written name.
struct Names {
    struct Token { size_t offset; Id length, key; };
    struct Cell { std::atomic<Id> index{0}; };
    struct Slot : Cell { Id length; size_t offset; };
    struct alignas(64) Batch {
        std::array<Id,128> count{}, width{};
    };
    std::array<std::vector<Cell>,128> direct;
    std::vector<Slot> hash;
    std::vector<Batch> batches;
    std::unique_ptr<Token[]> pending;
    const char *base = nullptr;
    size_t total = 0;

    static Id suffix(Str s) {
        if (s.size()<2 || s.size()>9 || static_cast<unsigned char>(s[0])>=128 ||
            (s.size()>2 && s[1]=='0')) return UINT32_MAX;
        Id key=0;
        for (size_t i=1;i<s.size();++i) {
            if (!digit(s[i])) return UINT32_MAX;
            key=10*key+(s[i]-'0');
        }
        return key;
    }

    void prepare(const char *file, size_t n, int count) {
        base=file;
        total=n;
        batches.resize(count);
        pending.reset(new Token[n]);
    }

    void stage(int worker, Str name, Id id) {
        Id key=suffix(name);
        pending[id]={size_t(name.data()-base), Id(name.size()), key};
        if (key==UINT32_MAX) return;
        auto &b=batches[worker];
        auto c=static_cast<unsigned char>(name[0]);
        ++b.count[c];
        b.width[c]=std::max(b.width[c],key+1);
    }

    void publish() {
        size_t sparse=total;
        for (size_t c=0;c<direct.size();++c) {
            size_t n=0;
            Id width=0;
            for (const auto &b:batches) {
                n+=b.count[c];
                width=std::max(width,b.width[c]);
            }
            if (n && width<=4*n) {
                direct[c]=std::vector<Cell>(width);
                sparse-=n;
            }
        }
        if (sparse) {
            size_t capacity=2;
            while (capacity<2*sparse) capacity*=2;
            hash=std::vector<Slot>(capacity);
        }
        int workers=int(batches.size());
        parallel(workers,[&](int w) {
            for (size_t i=total*w/workers;i<total*(w+1)/workers;++i) {
                const Token &t=pending[i];
                Str name(base+t.offset,t.length);
                if (t.key!=UINT32_MAX) {
                    auto &v=direct[static_cast<unsigned char>(name[0])];
                    if (!v.empty()) {
                        check(v[t.key].index.exchange(Id(i+1),std::memory_order_relaxed)==0);
                        continue;
                    }
                }
                size_t mask=hash.size()-1;
                size_t pos=std::hash<Str>{}(name)&mask;
                for (;;) {
                    auto &s=hash[pos];
                    Id old=0;
                    if (s.index.compare_exchange_strong(old, Id(i+1), std::memory_order_relaxed)) {
                        s.offset=t.offset;
                        s.length=t.length;
                        break;
                    }
                    const Token &other=pending[old-1];
                    check(name!=Str(base+other.offset,other.length));
                    pos=(pos+1)&mask;
                }
            }
        });
        pending.reset();
    }

    Id get(Str name) const {
        Id key=suffix(name);
        if (key!=UINT32_MAX) {
            const auto &v=direct[static_cast<unsigned char>(name[0])];
            if (!v.empty()) {
                check(key<v.size());
                Id value=v[key].index.load(std::memory_order_relaxed);
                check(value!=0);
                return value-1;
            }
        }
        check(!hash.empty());
        size_t mask=hash.size()-1;
        size_t pos=std::hash<Str>{}(name)&mask;
        for (;;) {
            const auto &s=hash[pos];
            Id value=s.index.load(std::memory_order_relaxed);
            check(value!=0);
            if (name==Str(base+s.offset,s.length)) return value-1;
            pos=(pos+1)&mask;
        }
    }
};


struct Line { std::uint64_t offset:54, length:10; };
static_assert(sizeof(Line)==8,"compact line index");
struct Range {
    size_t begin = 0, end = 0;
    size_t size() const { return end - begin; }
    size_t split(int i, int total) const { return begin + size() * i / total; }
};
struct QCBlock { Str name; Range lines; };

struct Input {
    File file;
    std::unique_ptr<Line[]> line;
    Range rows, cols, rhs, ranges, bounds, q;
    bool full = false;
    std::vector<QCBlock> qc;

    Str operator[](size_t i) const { return Str(file.data + line[i].offset, line[i].length); }

    explicit Input(const char *name) : file(name) {
        struct Chunk { std::vector<Line> lines; std::vector<size_t> headers; };
        int count = jobs(file.size);
        std::vector<Chunk> chunks(count);
        parallel(count, [&](int j) {
            Chunk &chunk = chunks[j];
            const char *start = file.data + file.size * j / count;
            const char *stop = file.data + file.size * (j + 1) / count;
            const char *end = file.data + file.size;
            chunk.lines.reserve((stop - start) / 32);
            const char *p = start;
            while (p != file.data && p < end && p[-1] != '\n') ++p;
            while (p < stop) {
                const char *next = static_cast<const char *>(std::memchr(p, '\n', end - p));
                const char *e = next ? next : end;
                check(e - p <= 1022);
                if (e > p && e[-1] == '\r') --e;
                if (p < e && *p != '*' && *p != '&') {
                    const char *s = p;
                    while (s < e && space(*s)) ++s;
                    if (s != e) {
                        if (s == p) chunk.headers.push_back(chunk.lines.size());
                        chunk.lines.push_back({static_cast<std::uint64_t>(p - file.data), static_cast<Id>(e - p)});
                    }
                }
                p = next ? next + 1 : end;
            }
        });
        std::vector<size_t> first(count + 1), headers;
        for (int j = 0; j < count; ++j) {
            for (size_t h : chunks[j].headers) headers.push_back(first[j] + h);
            first[j+1] = first[j] + chunks[j].lines.size();
        }
        check(first.back() < INT32_MAX && !headers.empty() && headers.front() == 0);
        line.reset(new Line[first.back()]);
        parallel(count, [&](int j) {
            auto &v = chunks[j].lines;
            std::copy(v.begin(), v.end(), line.get() + first[j]);
        });
        chunks.clear();
        headers.push_back(first.back());
        int state = 0;
        for (size_t j = 0; j + 1 < headers.size(); ++j) {
            Fields f((*this)[headers[j]]);
            Range r{headers[j] + 1, headers[j+1]};
            Str tag = f[0];
            if (tag == "NAME") {
                check(!state && !r.size() && f.count <= 2);
                state = 1;
            } else if (tag == "OBJSENSE") {
                check(state <= 1);
                if (f.count == 2) check(f[1] == "MIN" && !r.size());
                else {
                    check(f.count == 1 && r.size() == 1);
                    Fields sense((*this)[r.begin]);
                    check(sense.count == 1 && sense[0] == "MIN");
                }
                state = 2;
            } else if (tag == "QCMATRIX") {
                check(state >= 4 && state <= 9 && f.count == 2);
                qc.push_back({f[1], r});
                state = 9;
            } else {
                check(f.count == 1);
                if (tag == "ROWS") {
                    check(state <= 2 && r.size()); rows = r; state = 3;
                } else if (tag == "COLUMNS") {
                    check(state == 3 && r.size()); cols = r; state = 4;
                } else if (tag == "RHS") {
                    check(state == 4); rhs = r; state = 5;
                } else if (tag == "RANGES") {
                    check(state >= 4 && state < 6); ranges = r; state = 6;
                } else if (tag == "BOUNDS") {
                    check(state >= 4 && state < 7); bounds = r; state = 7;
                } else if (tag == "QUADOBJ" || tag == "QMATRIX") {
                    check(state >= 4 && state < 8); q = r; full = tag == "QMATRIX"; state = 8;
                } else {
                    check(tag == "ENDATA" && state >= 4 && state < 10 && !r.size());
                    state = 10;
                }
            }
        }
        check(state == 10);
        // Row zero is reserved for the objective internally. Moving its
        // descriptor leaves the file and every constraint index in order.
        size_t obj = rows.begin;
        while (obj < rows.end && Fields((*this)[obj])[0] != "N") ++obj;
        check(obj < rows.end);
        if (obj != rows.begin)
            std::rotate(line.get()+rows.begin, line.get()+obj, line.get()+obj+1);
    }
};

struct Entry { Id index; double value; };
// The first N row is the objective. Other N rows are free rim rows.
// Keep their names for duplicate/unknown-name checks but give them no
// multiplier. The usual single-objective file needs no remapping table.
struct Rows : Names {
    size_t active = 0;
    std::vector<Id> remap;
    Id get(Str name) const {
        Id i = Names::get(name);
        return remap.empty() ? i : remap[i];
    }
};
void read_rows(const Input &in, Rows &rows, Model &model) {
    size_t m = in.rows.size() - 1;
    model.AL = allocate<double>(m);
    model.AU = allocate<double>(m);
    const int workers = jobs(m+1);
    rows.prepare(in.file.data, m+1, workers);
    std::vector<char> type(m);
    parallel(workers, [&](int w) {
        for (size_t i = (m+1)*w/workers; i < (m+1)*(w+1)/workers; ++i) {
            Fields f(in[in.rows.begin + i]);
            check(f.count == 2 && f[0].size() == 1);
            rows.stage(w, f[1], static_cast<Id>(i));
            char sense = f[0][0];
            if (!i) { check(sense == 'N'); continue; }
            check(sense == 'L' || sense == 'E' || sense == 'G' || sense == 'N');
            type[i-1] = sense;
            model.AL[i-1] = sense == 'L' ? -inf : 0.;
            model.AU[i-1] = sense == 'G' ? inf : 0.;
        }
    });
    rows.publish();
    rows.active = m;
    if (std::find(type.begin(), type.end(), 'N') != type.end()) {
        rows.remap.resize(m + 1);
        rows.active = 0;
        for (size_t i = 0; i < m; ++i) {
            if (type[i] == 'N') { rows.remap[i+1] = UINT32_MAX; continue; }
            size_t k = rows.active++;
            rows.remap[i+1] = Id(k + 1);
            type[k] = type[i];
            model.AL[k] = model.AL[i];
            model.AU[k] = model.AU[i];
        }
    }

    // Decode cards in parallel, then apply assignments in their original
    // order. In particular repeated entries retain their exact effects.
    struct Pending {
        double value[2];
        Id index[2], pairs;
    };
    for (int pass = 0; pass < 2; ++pass) {
        Range range = pass ? in.ranges : in.rhs;
        if (!range.size()) continue;
        const Str set = Fields(in[range.begin])[0];
        const size_t tile = std::min<size_t>(range.size(), 1u<<18);
        std::unique_ptr<Pending[]> data(new Pending[tile]);
        for (size_t begin = range.begin; begin < range.end; begin += tile) {
            Range part{begin, std::min(begin+tile, range.end)};
            int count = jobs(part.size());
            parallel(count, [&](int w) {
                for (size_t k = part.split(w,count); k < part.split(w+1,count); ++k) {
                    Fields f(in[k]);
                    check(f[0] == set && (f.count == 3 || f.count == 5));
                    auto &dst = data[k-begin];
                    dst.pairs = f.count/2;
                    for (unsigned j = 0; j < dst.pairs; ++j) {
                        dst.index[j] = rows.get(f[1+2*j]);
                        dst.value[j] = number(f[2+2*j]);
                    }
                }
            });
            for (size_t k = 0; k < part.size(); ++k) {
                const auto &src = data[k];
                for (unsigned j = 0; j < src.pairs; ++j) {
                    Id id = src.index[j];
                    double v = src.value[j];
                    if (id == UINT32_MAX) { check(!pass); continue; }
                    if (!id) {
                        check(!pass);
                        model.obj_constant = -v;
                        continue;
                    }
                    char sense = type[id-1];
                    double &lo = model.AL[id-1], &hi = model.AU[id-1];
                    if (!pass) {
                        if (sense != 'L') lo = v;
                        if (sense != 'G') hi = v;
                    } else {
                        if (sense == 'L') lo = hi - std::abs(v);
                        else if (sense == 'G') hi = lo + std::abs(v);
                        else if (v < 0) lo += v;
                        else hi += v;
                        check(std::isfinite(lo) && std::isfinite(hi) && lo <= hi);
                    }
                }
            }
        }
    }

}

void read_columns(const Input &in, const Rows &rows, Names &vars, Model &model) {
    struct Column { Str name; double objective; size_t start; };
    struct Chunk { std::vector<Entry> entries; std::vector<Column> columns; };
    int count = jobs(in.cols.size());
    std::vector<Chunk> chunks(count);
    // Keep an entire variable in one worker, including both pairs on a card.
    std::vector<size_t> boundary(count + 1);
    boundary[0] = in.cols.begin;
    boundary[count] = in.cols.end;
    for (int i = 1; i < count; ++i) {
        size_t k = in.cols.split(i, count);
        Str previous = Fields(in[k-1])[0];
        while (k < in.cols.end && Fields(in[k])[0] == previous) ++k;
        boundary[i] = k;
    }
    parallel(count, [&](int j) {
        auto &entries = chunks[j].entries;
        auto &cols = chunks[j].columns;
        entries.reserve(boundary[j+1] - boundary[j]);
        cols.reserve((boundary[j+1] - boundary[j]) / 5 + 1);
        Str previous;
        for (size_t line = boundary[j]; line < boundary[j+1]; ++line) {
            Fields f(in[line]);
            check((f.count == 3 || f.count == 5) && f[1] != "'MARKER'");
            if (previous != f[0]) {
                previous = f[0];
                cols.push_back({previous, 0., entries.size()});
            }
            for (unsigned k = 1; k < f.count; k += 2) {
                Id row = rows.get(f[k]);
                double value = number(f[k+1]);
                if (row == UINT32_MAX) continue;
                if (row) entries.push_back({row-1, value});
                else cols.back().objective += value;
            }
        }
    });
    std::vector<size_t> columns(count + 1), nz(count + 1);
    for (int j = 0; j < count; ++j) {
        columns[j+1] = columns[j] + chunks[j].columns.size();
        nz[j+1] = nz[j] + chunks[j].entries.size();
    }
    size_t n = columns.back();
    CSR &at = model.AT;
    matrix(at, n, rows.active, nz.back());
    model.c = allocate<double>(n);
    vars.prepare(in.file.data, n, count);
    parallel(count, [&](int j) {
        size_t i = columns[j];
        for (const auto &col : chunks[j].columns) {
            vars.stage(j, col.name, static_cast<Id>(i));
            check(std::isfinite(col.objective));
            model.c[i] = col.objective;
            at.row_ptr[i++] = nz[j] + col.start;
        }
        i = nz[j];
        for (const auto &entry : chunks[j].entries) {
            at.col_ind[i] = entry.index;
            at.values[i++] = entry.value;
        }
    });
    vars.publish();
    at.row_ptr[n] = at.nnz;
}

void read_bounds(const Input &in, const Names &vars, Model &model) {
    size_t n = model.AT.nrow;
    model.l = allocate<double>(n);
    model.u = allocate<double>(n);
    std::fill_n(model.u, n, inf);
    if (!in.bounds.size()) return;
    struct Bound { Id col; bool lower, upper; double lo, hi; };
    std::unique_ptr<Bound[]> data(new Bound[in.bounds.size()]);
    const Str set = Fields(in[in.bounds.begin])[1];
    const int count = jobs(in.bounds.size());
    parallel(count, [&](int j) {
        for (size_t i = in.bounds.split(j,count); i < in.bounds.split(j+1,count); ++i) {
            Fields f(in[i]);
            check((f.count == 3 || f.count == 4) && f[1] == set);
            Bound &b = data[i-in.bounds.begin];
            b.col = vars.get(f[2]);
            Str kind = f[0];
            if (f.count == 3) {
                check(kind == "FR" || kind == "MI" || kind == "PL");
                b.lower = kind != "PL"; b.upper = kind != "MI";
                b.lo = -inf; b.hi = inf;
            } else {
                check(kind == "LO" || kind == "UP" || kind == "FX");
                b.lower = kind != "UP"; b.upper = kind != "LO";
                b.lo = b.hi = number(f[3]);
            }
        }
    });
    std::vector<unsigned char> lower(n);
    for (size_t i = 0; i < in.bounds.size(); ++i) {
        const auto &b = data[i];
        if (b.lower) { model.l[b.col] = b.lo; lower[b.col] = 1; }
        if (b.upper) model.u[b.col] = b.hi;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!lower[i] && model.u[i] < 0.) model.l[i] = -inf;
        check(model.l[i] <= model.u[i]);
    }
}

// Raw entries in file order. Conversion to the mathematical operators is a
// separate device-only step. Repeated QC headers and off-diagonal QC cards
// are unsupported by the diagonal cone interface.
void raw(const char *file, CCFile &p) {
    check(sizeof(size_t)==8 && std::numeric_limits<double>::is_iec559 &&
          std::fegetround()==FE_TONEAREST && !std::strcmp(std::localeconv()->decimal_point, "."));
    Input in(file);
    Rows rows;
    Names vars;
    read_rows(in,rows,p.cards);
    read_columns(in,rows,vars,p.cards);
    read_bounds(in,vars,p.cards);
    p.full=in.full;
    p.nq=in.q.size();
    p.Q=allocate<CCCard>(p.nq);
    int count=jobs(p.nq);
    parallel(count,[&](int j){
        Str last; Id r=0;
        for(size_t k=in.q.split(j,count);k<in.q.split(j+1,count);++k){
            Fields f(in[k]);
            check(f.count==3);
            if(f[0]!=last){last=f[0];r=vars.get(last);}
            p.Q[k-in.q.begin]={r,f[0]==f[1]?r:vars.get(f[1]),number(f[2])};
        }
    });
    std::vector<size_t> first(in.qc.size()+1);
    std::vector<Id> row(in.qc.size());
    std::vector<unsigned char> seen(p.cards.AT.ncol);
    for(size_t i=0;i<in.qc.size();++i){
        auto r=rows.get(in.qc[i].name);
        check(r && r != UINT32_MAX && !seen[r-1]++);
        row[i]=r-1;
        first[i+1]=first[i]+in.qc[i].lines.size();
    }
    p.nd=first.back();
    p.D=allocate<CCCard>(p.nd);
    count=jobs(p.nd);
    parallel(count,[&](int j){
        for(size_t i=in.qc.size()*j/count;i<in.qc.size()*(j+1)/count;++i){
            auto range=in.qc[i].lines;
            for(size_t k=range.begin;k<range.end;++k){
                Fields f(in[k]);
                check(f.count==3 && f[0]==f[1]);
                p.D[first[i]+k-range.begin]={row[i],vars.get(f[0]),number(f[2])};
            }
        }
    });
}
} // namespace
extern "C" void cc_file_release(CCFile *p) {
    if(!p) return;
    auto &m=p->cards;
    std::free(m.AT.row_ptr);std::free(m.AT.col_ind);std::free(m.AT.values);
    std::free(m.c);std::free(m.l);std::free(m.u);std::free(m.AL);std::free(m.AU);
    std::free(p->Q);std::free(p->D);
    *p={};
}
extern "C" int cc_file_read(const char *file,CCFile *out){
    if(!file || !out)return 1;
    CCFile p{};
    try {raw(file,p);*out=p;return 0;}
    catch(...) {cc_file_release(&p);return 1;}
}
