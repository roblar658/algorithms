#define _GNU_SOURCE

#pragma GCC optimize("O3,unroll-loops")
#if defined(__x86_64__)
#pragma GCC target("avx2,bmi,bmi2")
#endif

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Hybrid datastruktur:
// - L0: rå a[0..N-1] i 16-elements blokker (1 skalar add ved +, maks 1 CL ved ?)
// - L1..L6: 8-ært AVX2 prefikssum-B-tre over 312 500 blokksummer (L1 = 2.5 MB)
enum {
    OFF0 = 0,          // 5 000 016 elem (~38.1 MB, DRAM)
    OFF1 = 5000016,    //   312 504 elem (~2.4 MB, L3)
    OFF2 = 5312520,    //    39 064 elem (~305 KB, L2)
    OFF3 = 5351584,    //     4 888 elem (~38 KB, L1/L2)
    OFF4 = 5356472,    //       616 elem (~4.8 KB, L1)
    OFF5 = 5357088,    //        80 elem (640 B, L1)
    OFF6 = 5357168,    //        16 elem (128 B, L1)
    TOTAL_LEN = 5357184
};

alignas(2097152) static int64_t tree[TOTAL_LEN];

alignas(64) static const int64_t MASK8[8][8] = {
    { 0, -1, -1, -1, -1, -1, -1, -1 },
    { 0,  0, -1, -1, -1, -1, -1, -1 },
    { 0,  0,  0, -1, -1, -1, -1, -1 },
    { 0,  0,  0,  0, -1, -1, -1, -1 },
    { 0,  0,  0,  0,  0, -1, -1, -1 },
    { 0,  0,  0,  0,  0,  0, -1, -1 },
    { 0,  0,  0,  0,  0,  0,  0, -1 },
    { 0,  0,  0,  0,  0,  0,  0,  0 },
};

// Sentrert maske for L0-spørring:
// r = 0..8  -> summerer prefiks i første cache-linje (CL0)
// r = 9..15 -> summerer suffiks i andre cache-linje (CL1) og trekker fra neste blokk
alignas(64) static const int64_t QMASK16[16][8] = {
    {  0,  0,  0,  0,  0,  0,  0,  0 },
    { -1,  0,  0,  0,  0,  0,  0,  0 },
    { -1, -1,  0,  0,  0,  0,  0,  0 },
    { -1, -1, -1,  0,  0,  0,  0,  0 },
    { -1, -1, -1, -1,  0,  0,  0,  0 },
    { -1, -1, -1, -1, -1,  0,  0,  0 },
    { -1, -1, -1, -1, -1, -1,  0,  0 },
    { -1, -1, -1, -1, -1, -1, -1,  0 },
    { -1, -1, -1, -1, -1, -1, -1, -1 },
    {  0, -1, -1, -1, -1, -1, -1, -1 },
    {  0,  0, -1, -1, -1, -1, -1, -1 },
    {  0,  0,  0, -1, -1, -1, -1, -1 },
    {  0,  0,  0,  0, -1, -1, -1, -1 },
    {  0,  0,  0,  0,  0, -1, -1, -1 },
    {  0,  0,  0,  0,  0,  0, -1, -1 },
    {  0,  0,  0,  0,  0,  0,  0, -1 },
};

typedef struct {
    alignas(4) char c[4];
} Digits4;

// 10001 oppføringer slik at grenløs 4-byte-kopi fra DIGITS4[v].c + (4 - len) alltid er innenfor
static Digits4 DIGITS4[10001];

static inline void init_digits4(void) {
    for (int i = 0; i < 10000; ++i) {
        DIGITS4[i].c[0] = (char)('0' + (i / 1000));
        DIGITS4[i].c[1] = (char)('0' + ((i / 100) % 10));
        DIGITS4[i].c[2] = (char)('0' + ((i / 10) % 10));
        DIGITS4[i].c[3] = (char)('0' + (i % 10));
    }
}

#define OUT_SIZE (1U << 22)  // 4 MB utdata-buffer
alignas(64) static char out_buf[OUT_SIZE];
static size_t out_pos = 0;

static inline void flush_out(void) {
    if (out_pos > 0) {
        size_t written = 0;
        while (written < out_pos) {
            ssize_t res = write(STDOUT_FILENO, out_buf + written, out_pos - written);
            if (res <= 0) break;
            written += (size_t)res;
        }
        out_pos = 0;
    }
}

// Helt grenløs utskrift av 0..9999
static inline void write_small(uint32_t v) {
    uint32_t len = 1U + (v >= 10U) + (v >= 100U) + (v >= 1000U);
    memcpy(out_buf + out_pos, DIGITS4[v].c + (4U - len), 4);
    out_pos += len;
}

// Rekursjonsfri utskrift for 0 <= ux <= 5*10^15 (< 10^16)
static inline void write_ll(int64_t x) {
    if (__builtin_expect(out_pos > OUT_SIZE - 32, 0)) {
        flush_out();
    }
    out_buf[out_pos] = '-';
    out_pos += (x < 0);
    uint64_t mask = (uint64_t)(x >> 63);
    uint64_t ux = ((uint64_t)x ^ mask) - mask;

    if (ux < 10000ULL) {
        write_small((uint32_t)ux);
    } else if (ux < 100000000ULL) {
        uint32_t v = (uint32_t)ux;
        uint32_t hi = v / 10000U;
        uint32_t lo = v - hi * 10000U;
        write_small(hi);
        memcpy(out_buf + out_pos, &DIGITS4[lo], 4);
        out_pos += 4;
    } else if (ux < 1000000000000ULL) {
        uint64_t q1 = ux / 100000000ULL;
        uint32_t rem = (uint32_t)(ux - q1 * 100000000ULL);
        uint32_t mid = rem / 10000U;
        uint32_t lo = rem - mid * 10000U;
        write_small((uint32_t)q1);
        memcpy(out_buf + out_pos, &DIGITS4[mid], 4);
        memcpy(out_buf + out_pos + 4, &DIGITS4[lo], 4);
        out_pos += 8;
    } else {
        uint64_t hi8 = ux / 100000000ULL;
        uint32_t lo8 = (uint32_t)(ux - hi8 * 100000000ULL);
        uint32_t h32 = (uint32_t)hi8;
        uint32_t c3 = h32 / 10000U;
        uint32_t c2 = h32 - c3 * 10000U;
        uint32_t c1 = lo8 / 10000U;
        uint32_t c0 = lo8 - c1 * 10000U;
        write_small(c3);
        memcpy(out_buf + out_pos, &DIGITS4[c2], 4);
        memcpy(out_buf + out_pos + 4, &DIGITS4[c1], 4);
        memcpy(out_buf + out_pos + 8, &DIGITS4[c0], 4);
        out_pos += 12;
    }
    out_buf[out_pos++] = '\n';
}

// Forenklet grenløs SWAR-parser (alle skilletegn ' ', '\n', '\r' er < '0')
static inline uint32_t parse_swar8(const char** pp) {
    const char* p = *pp;
    uint64_t val;
    memcpy(&val, p, 8);
    uint64_t t = val - 0x3030303030303030ULL;
    uint64_t non_digit = t & 0x8080808080808080ULL;
    int tz = non_digit ? __builtin_ctzll(non_digit) : 71;
    *pp = p + (tz >> 3);
    t <<= (71 - tz);
    t = (t * 10 + (t >> 8)) & 0x00FF00FF00FF00FFULL;
    t = (t * 100 + (t >> 16)) & 0x0000FFFF0000FFFFULL;
    t = (t * 10000 + (t >> 32)) & 0x00000000FFFFFFFFULL;
    return (uint32_t)t;
}

#if defined(__AVX2__)
static inline void add_block8(int64_t* restrict blk, uint32_t pos, __m256i vd) {
    const __m256i* m = (const __m256i*)MASK8[pos];
    __m256i* dst = (__m256i*)blk;
    __m256i v0 = _mm256_load_si256(dst);
    __m256i v1 = _mm256_load_si256(dst + 1);
    __m256i m0 = _mm256_load_si256(m);
    __m256i m1 = _mm256_load_si256(m + 1);
    _mm256_store_si256(dst, _mm256_add_epi64(v0, _mm256_and_si256(vd, m0)));
    _mm256_store_si256(dst + 1, _mm256_add_epi64(v1, _mm256_and_si256(vd, m1)));
}
#else
static inline void add_block8(int64_t* restrict blk, uint32_t pos, int64_t d) {
    const int64_t* m = MASK8[pos];
    for (int k = 0; k < 8; ++k) {
        blk[k] += d & m[k];
    }
}
#endif

// Oppdatering: 1 skalar add på L0 + 6 korte AVX2-nivåer over 312 500 blokker
static inline void update(int32_t i, int64_t d) {
    int64_t* restrict tr = tree;
    uint32_t u = (uint32_t)i;
    tr[u] += d;

    uint32_t b = u >> 4;
#if defined(__AVX2__)
    __m256i vd = _mm256_set1_epi64x(d);
    uint32_t p1 = b & 7U;
    if (p1 != 7U) add_block8(tr + OFF1 + (b & ~7U), p1, vd);
    b >>= 3; add_block8(tr + OFF2 + (b & ~7U), b & 7U, vd);
    b >>= 3; add_block8(tr + OFF3 + (b & ~7U), b & 7U, vd);
    b >>= 3; add_block8(tr + OFF4 + (b & ~7U), b & 7U, vd);
    b >>= 3; add_block8(tr + OFF5 + (b & ~7U), b & 7U, vd);
    b >>= 3;
    add_block8(tr + OFF6, (b < 7U) ? b : 7U, vd);
#else
    uint32_t p1 = b & 7U;
    if (p1 != 7U) add_block8(tr + OFF1 + (b & ~7U), p1, d);
    b >>= 3; add_block8(tr + OFF2 + (b & ~7U), b & 7U, d);
    b >>= 3; add_block8(tr + OFF3 + (b & ~7U), b & 7U, d);
    b >>= 3; add_block8(tr + OFF4 + (b & ~7U), b & 7U, d);
    b >>= 3; add_block8(tr + OFF5 + (b & ~7U), b & 7U, d);
    b >>= 3;
    add_block8(tr + OFF6, (b < 7U) ? b : 7U, d);
#endif
    tr[OFF6 + 8] += d & -(int64_t)(b < 8U);
    tr[OFF6 + 9] += d & -(int64_t)(b < 9U);
}

// Spørring: maks 1 cache-linje i L0 (sentrert AVX2-sum) + 6 uavhengige oppslag i L1..L6
static inline int64_t query(int32_t i) {
    const int64_t* restrict tr = tree;
    uint32_t u = (uint32_t)i;
    uint32_t r = u & 15U;
    uint32_t b = (u + 7U) >> 4;

    int64_t s = tr[OFF1 + b]
              + tr[OFF2 + (b >> 3)]
              + tr[OFF3 + (b >> 6)]
              + tr[OFF4 + (b >> 9)]
              + tr[OFF5 + (b >> 12)]
              + tr[OFF6 + (b >> 15)];

    if (__builtin_expect(r != 0U, 1)) {
        const int64_t* cl = tr + (u & ~15U) + ((r > 8U) ? 8U : 0U);
#if defined(__AVX2__)
        const __m256i* src = (const __m256i*)cl;
        const __m256i* m = (const __m256i*)QMASK16[r];
        __m256i v0 = _mm256_and_si256(_mm256_load_si256(src), _mm256_load_si256(m));
        __m256i v1 = _mm256_and_si256(_mm256_load_si256(src + 1), _mm256_load_si256(m + 1));
        __m256i s4 = _mm256_add_epi64(v0, v1);
        __m128i lo = _mm256_castsi256_si128(s4);
        __m128i hi = _mm256_extracti128_si256(s4, 1);
        __m128i s2 = _mm_add_epi64(lo, hi);
        int64_t part = _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1);
#else
        const int64_t* m = QMASK16[r];
        int64_t part = 0;
        for (int k = 0; k < 8; ++k) {
            part += cl[k] & m[k];
        }
#endif
        s += (r > 8U) ? -part : part;
    }
    return s;
}

typedef struct {
    int32_t i;
    int32_t d;  // INT32_MIN betyr spørring ('?'), siden |delta| <= 10^9
} Op;

enum {
    RING_SIZE = 32,
    RING_MASK = RING_SIZE - 1
};

static inline bool push_one(const char** pp, const char* safe_end, int* q_rem, Op* ring, int* head) {
    const char* p = *pp;
    int rem = *q_rem;

    while (rem > 0 && p < safe_end) {
        char op = *p;
        p += 2;  // '+' / '?' + ' '
        int32_t i = (int32_t)parse_swar8(&p);
        --rem;

        if (op == '+') {
            ++p;  // ' '
            bool neg = (*p == '-');
            p += neg;

            uint32_t d_abs = parse_swar8(&p);
            if (__builtin_expect(*p >= '0', 0)) {
                d_abs = d_abs * 10U + (uint32_t)(*p - '0');
                ++p;
                if (__builtin_expect(*p >= '0', 0)) {
                    d_abs = d_abs * 10U + (uint32_t)(*p - '0');
                    ++p;
                }
            }
            if (__builtin_expect(*p == '\n', 1)) {
                ++p;
            } else {
                while (*p != '\n') ++p;
                ++p;
            }
            if (__builtin_expect(d_abs != 0U, 1)) {
                int32_t d = neg ? -(int32_t)d_abs : (int32_t)d_abs;
                int h = *head;
                ring[h & RING_MASK] = (Op){i, d};
                *head = h + 1;
                uint32_t u = (uint32_t)i;
                __builtin_prefetch(tree + u, 1, 0);
                uint32_t b = u >> 4;
                if ((b & 7U) != 7U) {
                    __builtin_prefetch(tree + OFF1 + (b & ~7U), 1, 1);
                }
                *pp = p;
                *q_rem = rem;
                return true;
            }
        } else {
            if (__builtin_expect(*p == '\n', 1)) {
                ++p;
            } else {
                while (*p != '\n') ++p;
                ++p;
            }
            int h = *head;
            ring[h & RING_MASK] = (Op){i, INT32_MIN};
            *head = h + 1;
            uint32_t u = (uint32_t)i;
            uint32_t r = u & 15U;
            if (__builtin_expect(r != 0U, 1)) {
                __builtin_prefetch(tree + (u & ~15U) + ((r > 8U) ? 8U : 0U), 0, 0);
            }
            __builtin_prefetch(tree + OFF1 + ((u + 7U) >> 4), 0, 1);
            *pp = p;
            *q_rem = rem;
            return true;
        }
    }

    *pp = p;
    *q_rem = rem;
    return false;
}

// Kontinuerlig 32-elementers ringbuffer-pipeline: holder alltid 32 DRAM-prefetches i gang
static const char* process_fast(const char* p, const char* safe_end, int* q_rem) {
    Op ring[RING_SIZE];
    int head = 0;
    int tail = 0;

    while (head < RING_SIZE && push_one(&p, safe_end, q_rem, ring, &head)) {}

    while (tail < head) {
        Op cur = ring[tail & RING_MASK];
        ++tail;
        push_one(&p, safe_end, q_rem, ring, &head);
        if (cur.d == INT32_MIN) {
            write_ll(query(cur.i));
        } else {
            update(cur.i, (int64_t)cur.d);
        }
    }

    return p;
}

static inline int read_uint_safe(const char** pp, const char* end) {
    const char* p = *pp;
    while (p < end && (*p < '0' || *p > '9')) ++p;
    int val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        ++p;
    }
    *pp = p;
    return val;
}

int main(void) {
    init_digits4();

#ifdef MADV_HUGEPAGE
    madvise(tree, sizeof(tree), MADV_HUGEPAGE);
#endif

    struct stat st;
    const char* p = NULL;
    const char* end = NULL;
    char* fallback_buf = NULL;

    if (fstat(STDIN_FILENO, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        size_t sz = (size_t)st.st_size;
        void* mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, STDIN_FILENO, 0);
        if (mapped != MAP_FAILED) {
            madvise(mapped, sz, MADV_SEQUENTIAL);
            p = (const char*)mapped;
            end = p + sz;
        }
    }

    if (!p) {
        const size_t FALLBACK_BUF_SIZE = 128U * 1024U * 1024U;
        fallback_buf = (char*)malloc(FALLBACK_BUF_SIZE + 64);
        size_t total = 0;
        while (total < FALLBACK_BUF_SIZE) {
            size_t nread = fread(fallback_buf + total, 1, FALLBACK_BUF_SIZE - total, stdin);
            if (nread == 0) break;
            total += nread;
        }
        memset(fallback_buf + total, 0, 64);
        p = fallback_buf;
        end = fallback_buf + total;
    }

    (void)read_uint_safe(&p, end);  // n
    int q = read_uint_safe(&p, end);
    while (p < end && *p != '\n') ++p;
    if (p < end) ++p;

    int q_rem = q;
    if (end - p > 64) {
        p = process_fast(p, end - 64, &q_rem);
    }

    while (q_rem > 0 && p < end) {
        while (p < end && *p != '+' && *p != '?') ++p;
        if (p >= end) break;
        char op = *p++;
        int32_t i = (int32_t)read_uint_safe(&p, end);
        if (op == '+') {
            while (p < end && (*p < '0' || *p > '9') && *p != '-') ++p;
            bool neg = false;
            if (p < end && *p == '-') {
                neg = true;
                ++p;
            }
            int64_t d = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                d = d * 10 + (*p - '0');
                ++p;
            }
            if (neg) d = -d;
            if (d != 0) update(i, d);
        } else {
            write_ll(query(i));
        }
        --q_rem;
    }

    flush_out();
    free(fallback_buf);
    return 0;
}
