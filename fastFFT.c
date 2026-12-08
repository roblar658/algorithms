#pragma GCC optimize("O3,unroll-loops")
#if defined(__x86_64__)
#pragma GCC target("avx2,fma")
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.141592653589793238462643383279502884
#define BUF_SIZE (1 << 18)

typedef struct {
    char buf[BUF_SIZE];
    size_t idx;
    size_t size;
} FastInput;

static inline char next_char(FastInput* in) {
    if (__builtin_expect(in->idx >= in->size, 0)) {
        in->size = fread(in->buf, 1, BUF_SIZE, stdin);
        in->idx = 0;
        if (in->size == 0) return 0;
    }
    return in->buf[in->idx++];
}

static inline bool read_int(FastInput* in, int* out) {
    char c = next_char(in);
    while (c && c <= ' ') c = next_char(in);
    if (__builtin_expect(!c, 0)) return false;
    bool neg = false;
    if (c == '-') {
        neg = true;
        c = next_char(in);
    }
    unsigned int val = 0;
    while (c >= '0' && c <= '9') {
        val = val * 10u + (unsigned int)(c - '0');
        c = next_char(in);
    }
    *out = neg ? (int)(0u - val) : (int)val;
    return true;
}

static const char DIGITS[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

typedef struct {
    char buf[BUF_SIZE];
    size_t idx;
} FastOutput;

static inline void flush_output(FastOutput* out) {
    if (out->idx) {
        fwrite(out->buf, 1, out->idx, stdout);
        out->idx = 0;
    }
}

static inline void write_char(FastOutput* out, char c) {
    if (__builtin_expect(out->idx == BUF_SIZE, 0)) flush_output(out);
    out->buf[out->idx++] = c;
}

static inline void write_ll(FastOutput* out, long long x) {
    if (__builtin_expect(out->idx + 24 >= BUF_SIZE, 0)) flush_output(out);
    if (x == 0) {
        out->buf[out->idx++] = '0';
        return;
    }
    unsigned long long u;
    if (x < 0) {
        out->buf[out->idx++] = '-';
        u = 0ULL - (unsigned long long)x;
    } else {
        u = (unsigned long long)x;
    }
    char tmp[24];
    int len = 0;
    while (u >= 100) {
        unsigned int q = (unsigned int)(u % 100);
        u /= 100;
        tmp[len++] = DIGITS[q * 2 + 1];
        tmp[len++] = DIGITS[q * 2];
    }
    if (u >= 10) {
        unsigned int q = (unsigned int)u;
        tmp[len++] = DIGITS[q * 2 + 1];
        tmp[len++] = DIGITS[q * 2];
    } else {
        tmp[len++] = (char)('0' + u);
    }
    while (len--) out->buf[out->idx++] = tmp[len];
}

// 32-byte-justert buffer for AVX2 uten unødvendig nullstilling
typedef struct {
    void* raw;
    double* ptr;
} AlignedBuf;

static inline AlignedBuf alloc_aligned_buf(size_t n) {
    AlignedBuf b;
    b.raw = malloc(n * sizeof(double) + 32);
    if (!b.raw) exit(1);
    uintptr_t p = (uintptr_t)b.raw;
    b.ptr = (double*)((p + 31u) & ~(uintptr_t)31);
    return b;
}

static inline void free_aligned_buf(AlignedBuf* b) {
    free(b->raw);
    b->raw = NULL;
    b->ptr = NULL;
}

static inline void fft_dif_stage(double* restrict ar, double* restrict ai,
                                 const double* restrict w_r, const double* restrict w_i,
                                 int len, int m) {
    const int step = m << 2;
    for (int i = 0; i < len; i += step) {
        double* restrict a0r = ar + i;
        double* restrict a0i = ai + i;
        double* restrict a1r = a0r + m;
        double* restrict a1i = a0i + m;
        double* restrict a2r = a1r + m;
        double* restrict a2i = a1i + m;
        double* restrict a3r = a2r + m;
        double* restrict a3i = a2i + m;
        for (int j = 0; j < m; ++j) {
            double x0r = a0r[j], x0i = a0i[j];
            double x1r = a1r[j], x1i = a1i[j];
            double x2r = a2r[j], x2i = a2i[j];
            double x3r = a3r[j], x3i = a3i[j];

            double t0r = x0r + x2r, t0i = x0i + x2i;
            double t1r = x0r - x2r, t1i = x0i - x2i;
            double t2r = x1r + x3r, t2i = x1i + x3i;
            double t3r = x1r - x3r, t3i = x1i - x3i;

            // Utdata i rekkefølge k = 0, 2, 1, 3 -> eksakt Radix-2 bit-reversert orden
            double y0r = t0r + t2r, y0i = t0i + t2i;
            double y1r = t0r - t2r, y1i = t0i - t2i;
            double y2r = t1r + t3i, y2i = t1i - t3r;
            double y3r = t1r - t3i, y3i = t1i + t3r;

            double w1r = w_r[j], w1i = w_i[j];
            double w2r = w1r * w1r - w1i * w1i;
            double w2i = (w1r + w1r) * w1i;
            double w3r = w2r * w1r - w2i * w1i;
            double w3i = w2r * w1i + w2i * w1r;

            a0r[j] = y0r;
            a0i[j] = y0i;
            a1r[j] = y1r * w2r - y1i * w2i;
            a1i[j] = y1r * w2i + y1i * w2r;
            a2r[j] = y2r * w1r - y2i * w1i;
            a2i[j] = y2r * w1i + y2i * w1r;
            a3r[j] = y3r * w3r - y3i * w3i;
            a3i[j] = y3r * w3i + y3i * w3r;
        }
    }
}

static inline void fft_idit_stage(double* restrict ar, double* restrict ai,
                                  const double* restrict w_r, const double* restrict w_i,
                                  int len, int m) {
    const int step = m << 2;
    for (int i = 0; i < len; i += step) {
        double* restrict a0r = ar + i;
        double* restrict a0i = ai + i;
        double* restrict a1r = a0r + m;
        double* restrict a1i = a0i + m;
        double* restrict a2r = a1r + m;
        double* restrict a2i = a1i + m;
        double* restrict a3r = a2r + m;
        double* restrict a3i = a2i + m;
        for (int j = 0; j < m; ++j) {
            double w1r = w_r[j], w1i = w_i[j];
            double w2r = w1r * w1r - w1i * w1i;
            double w2i = (w1r + w1r) * w1i;
            double w3r = w2r * w1r - w2i * w1i;
            double w3i = w2r * w1i + w2i * w1r;

            double c0r = a0r[j], c0i = a0i[j];
            double z1r = a1r[j], z1i = a1i[j];
            double z2r = a2r[j], z2i = a2i[j];
            double z3r = a3r[j], z3i = a3i[j];

            double c2r = z1r * w2r + z1i * w2i;
            double c2i = z1i * w2r - z1r * w2i;
            double c1r = z2r * w1r + z2i * w1i;
            double c1i = z2i * w1r - z2r * w1i;
            double c3r = z3r * w3r + z3i * w3i;
            double c3i = z3i * w3r - z3r * w3i;

            double s0r = c0r + c2r, s0i = c0i + c2i;
            double s1r = c0r - c2r, s1i = c0i - c2i;
            double s2r = c1r + c3r, s2i = c1i + c3i;
            double s3r = c1r - c3r, s3i = c1i - c3i;

            a0r[j] = s0r + s2r;
            a0i[j] = s0i + s2i;
            a1r[j] = s1r - s3i;
            a1i[j] = s1i + s3r;
            a2r[j] = s0r - s2r;
            a2i[j] = s0i - s2i;
            a3r[j] = s1r + s3i;
            a3i[j] = s1i - s3r;
        }
    }
}

static inline void fft_dif_radix4_leaf(double* restrict ar, double* restrict ai, int len) {
    for (int i = 0; i < len; i += 4) {
        double x0r = ar[i],     x0i = ai[i];
        double x1r = ar[i + 1], x1i = ai[i + 1];
        double x2r = ar[i + 2], x2i = ai[i + 2];
        double x3r = ar[i + 3], x3i = ai[i + 3];
        double t0r = x0r + x2r, t0i = x0i + x2i;
        double t1r = x0r - x2r, t1i = x0i - x2i;
        double t2r = x1r + x3r, t2i = x1i + x3i;
        double t3r = x1r - x3r, t3i = x1i - x3i;
        ar[i]     = t0r + t2r; ai[i]     = t0i + t2i;
        ar[i + 1] = t0r - t2r; ai[i + 1] = t0i - t2i;
        ar[i + 2] = t1r + t3i; ai[i + 2] = t1i - t3r;
        ar[i + 3] = t1r - t3i; ai[i + 3] = t1i + t3r;
    }
}

static inline void fft_idit_radix4_leaf(double* restrict ar, double* restrict ai, int len) {
    for (int i = 0; i < len; i += 4) {
        double c0r = ar[i],     c0i = ai[i];
        double c2r = ar[i + 1], c2i = ai[i + 1];
        double c1r = ar[i + 2], c1i = ai[i + 2];
        double c3r = ar[i + 3], c3i = ai[i + 3];
        double s0r = c0r + c2r, s0i = c0i + c2i;
        double s1r = c0r - c2r, s1i = c0i - c2i;
        double s2r = c1r + c3r, s2i = c1i + c3i;
        double s3r = c1r - c3r, s3i = c1i - c3i;
        ar[i]     = s0r + s2r; ai[i]     = s0i + s2i;
        ar[i + 1] = s1r - s3i; ai[i + 1] = s1i + s3r;
        ar[i + 2] = s0r - s2r; ai[i + 2] = s0i - s2i;
        ar[i + 3] = s1r + s3i; ai[i + 3] = s1i - s3r;
    }
}

static inline void fft_radix2_leaf(double* restrict ar, double* restrict ai, int len) {
    for (int i = 0; i < len; i += 2) {
        double ur = ar[i],     ui = ai[i];
        double vr = ar[i + 1], vi = ai[i + 1];
        ar[i]     = ur + vr; ai[i]     = ui + vi;
        ar[i + 1] = ur - vr; ai[i + 1] = ui - vi;
    }
}

// Radix-4 DIF med L1-cache-blokking
static void fft_dif(double* restrict ar, double* restrict ai,
                    const double* restrict wr, const double* restrict wi, int n) {
    int m = n >> 2;
    for (; m >= 512; m >>= 2) {
        fft_dif_stage(ar, ai, wr + m, wi + m, n, m);
    }
    const int blk = (m > 0) ? (m << 2) : n;
    const bool odd = (__builtin_ctz((unsigned int)n) & 1) != 0;
    for (int base = 0; base < n; base += blk) {
        double* br = ar + base;
        double* bi = ai + base;
        int cm = m;
        for (; cm >= 2; cm >>= 2) {
            fft_dif_stage(br, bi, wr + cm, wi + cm, blk, cm);
        }
        if (odd) {
            fft_radix2_leaf(br, bi, blk);
        } else {
            fft_dif_radix4_leaf(br, bi, blk);
        }
    }
}

// Radix-4 DIT (eksakt konjugert transponert av DIF) med L1-cache-blokking
static void fft_idit(double* restrict ar, double* restrict ai,
                     const double* restrict wr, const double* restrict wi, int n) {
    int m_outer = n >> 2;
    while (m_outer >= 512) m_outer >>= 2;
    const int blk = (m_outer > 0) ? (m_outer << 2) : n;
    const bool odd = (__builtin_ctz((unsigned int)n) & 1) != 0;

    for (int base = 0; base < n; base += blk) {
        double* br = ar + base;
        double* bi = ai + base;
        int cm;
        if (odd) {
            fft_radix2_leaf(br, bi, blk);
            cm = 2;
        } else {
            fft_idit_radix4_leaf(br, bi, blk);
            cm = 4;
        }
        for (; cm < blk; cm <<= 2) {
            fft_idit_stage(br, bi, wr + cm, wi + cm, blk, cm);
        }
    }
    for (int m = blk; m < n; m <<= 2) {
        fft_idit_stage(ar, ai, wr + m, wi + m, n, m);
    }
}

static inline void combine_pair(double* restrict ar, double* restrict ai,
                                const double* restrict br, const double* restrict bi,
                                int i, int j, double wr, double wi) {
    double a_ir = ar[i], a_ii = ai[i], a_jr = ar[j], a_ji = ai[j];
    double pAr = a_ir + a_jr, pAi = a_ii - a_ji;
    double qAr = a_ir - a_jr, qAi = a_ii + a_ji;
    double tAr = wr * qAi + wi * qAr;
    double tAi = wi * qAi - wr * qAr;
    double A1r = pAr + tAr, A1i = pAi + tAi;
    double A2r = pAr - tAr, A2i = pAi - tAi;

    double b_ir = br[i], b_ii = bi[i], b_jr = br[j], b_ji = bi[j];
    double pBr = b_ir + b_jr, pBi = b_ii - b_ji;
    double qBr = b_ir - b_jr, qBi = b_ii + b_ji;
    double tBr = wr * qBi + wi * qBr;
    double tBi = wi * qBi - wr * qBr;
    double B1r = pBr + tBr, B1i = pBi + tBi;
    double B2r = pBr - tBr, B2i = pBi - tBi;

    double C1r = A1r * B1r - A1i * B1i, C1i = A1r * B1i + A1i * B1r;
    double C2r = A2r * B2r - A2i * B2i, C2i = A2r * B2i + A2i * B2r;

    double Er = C1r + C2r, Ei = C1i + C2i;
    double Dr = C1r - C2r, Di = C1i - C2i;
    double Or = wi * Dr - wr * Di;
    double Oi = wr * Dr + wi * Di;

    ar[i] = Er + Or;
    ai[i] = Ei + Oi;
    ar[j] = Er - Or;
    ai[j] = Oi - Ei;
}

static inline long long get_coeff(const double* restrict ar, const double* restrict ai,
                                  int i, double scale) {
    double v = ((i & 1) ? ai[i >> 1] : ar[i >> 1]) * scale;
    return (long long)(v + (v >= 0.0 ? 0.5 : -0.5));
}

static void solve(void) {
    static FastInput in;
    static FastOutput out;

    int n, m;
    if (!read_int(&in, &n) || !read_int(&in, &m)) return;

    const int need = n + m - 1;
    if (need <= 0) return;

    // Direkte eksakt multiplikasjon for små/skjeve polynomer (raskere enn FFT)
    if (need <= 128 || (n < m ? n : m) <= 32) {
        int* a = (int*)malloc((size_t)n * sizeof(int));
        int* b = (int*)malloc((size_t)m * sizeof(int));
        long long* c = (long long*)calloc((size_t)need, sizeof(long long));
        if (!a || !b || !c) exit(1);

        for (int i = 0; i < n; ++i) read_int(&in, &a[i]);
        for (int i = 0; i < m; ++i) read_int(&in, &b[i]);

        if (n <= m) {
            for (int i = 0; i < n; ++i) {
                long long ai = a[i];
                if (!ai) continue;
                for (int j = 0; j < m; ++j) c[i + j] += ai * b[j];
            }
        } else {
            for (int j = 0; j < m; ++j) {
                long long bj = b[j];
                if (!bj) continue;
                for (int i = 0; i < n; ++i) c[i + j] += (long long)a[i] * bj;
            }
        }

        int last = need - 1;
        while (last > 0 && c[last] == 0) --last;
        for (int i = 0; i <= last; ++i) {
            if (i) write_char(&out, ' ');
            write_ll(&out, c[i]);
        }
        write_char(&out, '\n');
        flush_output(&out);

        free(a);
        free(b);
        free(c);
        return;
    }

    const int sz = 1 << (32 - __builtin_clz((unsigned int)(need - 1)));
    const int M = sz >> 1; // Halv FFT-størrelse (alltid >= 128)

    AlignedBuf ar_buf = alloc_aligned_buf((size_t)M);
    AlignedBuf ai_buf = alloc_aligned_buf((size_t)M);
    AlignedBuf br_buf = alloc_aligned_buf((size_t)M);
    AlignedBuf bi_buf = alloc_aligned_buf((size_t)M);

    double* restrict ar = ar_buf.ptr;
    double* restrict ai = ai_buf.ptr;
    double* restrict br = br_buf.ptr;
    double* restrict bi = bi_buf.ptr;

    // Les partalls- og oddetallskoeffisienter direkte inn uten å nullstille alt først
    int x0, x1;
    const int n_pairs = n >> 1;
    for (int i = 0; i < n_pairs; ++i) {
        read_int(&in, &x0);
        read_int(&in, &x1);
        ar[i] = x0;
        ai[i] = x1;
    }
    if (n & 1) {
        read_int(&in, &x0);
        ar[n_pairs] = x0;
        ai[n_pairs] = 0.0;
    }
    const int a_filled = (n + 1) >> 1;
    if (a_filled < M) {
        memset(ar + a_filled, 0, (size_t)(M - a_filled) * sizeof(double));
        memset(ai + a_filled, 0, (size_t)(M - a_filled) * sizeof(double));
    }

    const int m_pairs = m >> 1;
    for (int i = 0; i < m_pairs; ++i) {
        read_int(&in, &x0);
        read_int(&in, &x1);
        br[i] = x0;
        bi[i] = x1;
    }
    if (m & 1) {
        read_int(&in, &x0);
        br[m_pairs] = x0;
        bi[m_pairs] = 0.0;
    }
    const int b_filled = (m + 1) >> 1;
    if (b_filled < M) {
        memset(br + b_filled, 0, (size_t)(M - b_filled) * sizeof(double));
        memset(bi + b_filled, 0, (size_t)(M - b_filled) * sizeof(double));
    }

    // Forhåndsberegn Radix-4-røtter (kun w1 lagres, w2 og w3 beregnes i registre)
    const int halfM = M >> 1;
    AlignedBuf wr_buf = alloc_aligned_buf((size_t)halfM);
    AlignedBuf wi_buf = alloc_aligned_buf((size_t)halfM);
    double* wr = wr_buf.ptr;
    double* wi = wi_buf.ptr;
    {
        const int m_max = M >> 2;
        double* w_r = wr + m_max;
        double* w_i = wi + m_max;
        w_r[0] = 1.0;
        w_i[0] = 0.0;
        for (int len = 1; len < m_max; len <<= 1) {
            const double ang = -0.5 * PI * len / m_max;
            const double xr = cos(ang), xi = sin(ang);
            for (int j = 0; j < len; ++j) {
                double pr = w_r[j], pi = w_i[j];
                w_r[len + j] = pr * xr - pi * xi;
                w_i[len + j] = pr * xi + pi * xr;
            }
        }
        for (int step_m = m_max >> 2; step_m >= 2; step_m >>= 2) {
            const double* prev_r = wr + (step_m << 2);
            const double* prev_i = wi + (step_m << 2);
            double* cur_r = wr + step_m;
            double* cur_i = wi + step_m;
            for (int j = 0; j < step_m; ++j) {
                cur_r[j] = prev_r[j << 2];
                cur_i[j] = prev_i[j << 2];
            }
        }
    }

    // To halvstore forover-FFT-er
    fft_dif(ar, ai, wr, wi, M);
    fft_dif(br, bi, wr, wi, M);

    // Real-to-Complex utpakking, punktvis multiplikasjon og innpakking direkte på bit-reversert orden
    {
        // k = 0 (indeks 0)
        double a0 = ar[0] + ai[0], a1 = ar[0] - ai[0];
        double b0 = br[0] + bi[0], b1 = br[0] - bi[0];
        double c0 = a0 * b0, c1 = a1 * b1;
        ar[0] = 4.0 * (c0 + c1);
        ai[0] = 4.0 * (c0 - c1);

        // k = M/2 (indeks 1)
        double u1r = ar[1], u1i = ai[1];
        double v1r = br[1], v1i = bi[1];
        ar[1] = 8.0 * (u1r * v1r - u1i * v1i);
        ai[1] = 8.0 * (u1r * v1i + u1i * v1r);

        // Bit-reverserte røtter for utpakking (størrelse M/2)
        AlignedBuf r2cr_buf = alloc_aligned_buf((size_t)halfM);
        AlignedBuf r2ci_buf = alloc_aligned_buf((size_t)halfM);
        double* r2cr = r2cr_buf.ptr;
        double* r2ci = r2ci_buf.ptr;
        r2cr[0] = 1.0;
        r2ci[0] = 0.0;
        for (int b = 1; b < halfM; b <<= 1) {
            const double ang = -0.5 * PI / b;
            const double xr = cos(ang), xi = sin(ang);
            for (int t = 0; t < b; ++t) {
                double pr = r2cr[t], pi = r2ci[t];
                r2cr[b + t] = pr * xr - pi * xi;
                r2ci[b + t] = pr * xi + pi * xr;
            }
        }

        for (int b = 2; b < halfM; b <<= 1) {
            const int half_b = b >> 1;
            const int end_idx = (b << 1) - 1;
            for (int t = 0; t < half_b; ++t) {
                const int i = b + t;
                combine_pair(ar, ai, br, bi, i, end_idx - t, r2cr[i], r2ci[i]);
            }
        }

        // Siste blokk b = M/2: beregner røtter på direkten uten ekstra tabellplass
        const double ang = -PI / M;
        const double dxr = cos(ang), dxi = sin(ang);
        const int quarterM = halfM >> 1;
        for (int t = 0; t < quarterM; ++t) {
            double pr = r2cr[t], pi = r2ci[t];
            double cur_r = pr * dxr - pi * dxi;
            double cur_i = pr * dxi + pi * dxr;
            combine_pair(ar, ai, br, bi, halfM + t, M - 1 - t, cur_r, cur_i);
        }

        free_aligned_buf(&r2cr_buf);
        free_aligned_buf(&r2ci_buf);
    }

    // Én halvstor invers FFT
    fft_idit(ar, ai, wr, wi, M);

    const double scale = 0.125 / M;
    int last = need - 1;
    while (last > 0 && get_coeff(ar, ai, last, scale) == 0) --last;

    for (int i = 0; i <= last; ++i) {
        if (i) write_char(&out, ' ');
        write_ll(&out, get_coeff(ar, ai, i, scale));
    }
    write_char(&out, '\n');
    flush_output(&out);

    free_aligned_buf(&wr_buf);
    free_aligned_buf(&wi_buf);
    free_aligned_buf(&ar_buf);
    free_aligned_buf(&ai_buf);
    free_aligned_buf(&br_buf);
    free_aligned_buf(&bi_buf);
}

int main(void) {
    solve();
    return 0;
}
