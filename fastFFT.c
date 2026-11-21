#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define PI 3.141592653589793238462643383279502884
#define BUF_SIZE (1 << 16)

static char in_buf[BUF_SIZE];
static size_t in_idx = 0, in_size = 0;

static inline char next_char(void) {
    if (in_idx >= in_size) {
        in_size = fread(in_buf, 1, BUF_SIZE, stdin);
        in_idx = 0;
        if (in_size == 0) return 0;
    }
    return in_buf[in_idx++];
}

static inline bool read_int(int *out) {
    char c = next_char();
    while (c && c <= ' ') c = next_char();
    if (!c) return false;
    bool neg = false;
    if (c == '-') {
        neg = true;
        c = next_char();
    }
    unsigned int val = 0;
    while (c >= '0' && c <= '9') {
        val = val * 10u + (unsigned int)(c - '0');
        c = next_char();
    }
    *out = neg ? (int)(0u - val) : (int)val;
    return true;
}

static char out_buf[BUF_SIZE];
static size_t out_idx = 0;

static inline void flush_out(void) {
    if (out_idx > 0) {
        fwrite(out_buf, 1, out_idx, stdout);
        out_idx = 0;
    }
}

static inline void write_char(char c) {
    if (out_idx == BUF_SIZE) flush_out();
    out_buf[out_idx++] = c;
}

static inline void write_ll(long long x) {
    if (out_idx + 24 >= BUF_SIZE) flush_out();
    if (x == 0) {
        out_buf[out_idx++] = '0';
        return;
    }
    unsigned long long u;
    if (x < 0) {
        out_buf[out_idx++] = '-';
        u = 0ULL - (unsigned long long)x;
    } else {
        u = (unsigned long long)x;
    }
    char tmp[24];
    int len = 0;
    while (u > 0) {
        tmp[len++] = (char)('0' + (u % 10));
        u /= 10;
    }
    while (len--) out_buf[out_idx++] = tmp[len];
}

// Forover FFT (DIF): produserer resultat i bit-reversert rekkefølge
static void fft_dif(double * restrict ar, double * restrict ai,
                    const double * restrict wr, const double * restrict wi, int n) {
    for (int half = n >> 1; half > 1; half >>= 1) {
        const int step = half << 1;
        const double * restrict w_r = wr + half;
        const double * restrict w_i = wi + half;
        for (int i = 0; i < n; i += step) {
            double * restrict a0r = ar + i;
            double * restrict a0i = ai + i;
            double * restrict a1r = a0r + half;
            double * restrict a1i = a0i + half;
            for (int j = 0; j < half; ++j) {
                double ur = a0r[j], ui = a0i[j];
                double vr = a1r[j], vi = a1i[j];
                double dr = ur - vr, di = ui - vi;
                a0r[j] = ur + vr;
                a0i[j] = ui + vi;
                a1r[j] = dr * w_r[j] - di * w_i[j];
                a1i[j] = dr * w_i[j] + di * w_r[j];
            }
        }
    }
    if (n >= 2) {
        for (int i = 0; i < n; i += 2) {
            double ur = ar[i], ui = ai[i];
            double vr = ar[i + 1], vi = ai[i + 1];
            ar[i] = ur + vr;
            ai[i] = ui + vi;
            ar[i + 1] = ur - vr;
            ai[i + 1] = ui - vi;
        }
    }
}

// Invers FFT (DIT): tar bit-reversert input og gir naturlig rekkefølge
static void fft_idit(double * restrict ar, double * restrict ai,
                     const double * restrict wr, const double * restrict wi, int n) {
    if (n >= 2) {
        for (int i = 0; i < n; i += 2) {
            double ur = ar[i], ui = ai[i];
            double vr = ar[i + 1], vi = ai[i + 1];
            ar[i] = ur + vr;
            ai[i] = ui + vi;
            ar[i + 1] = ur - vr;
            ai[i + 1] = ui - vi;
        }
    }
    for (int half = 2; half < n; half <<= 1) {
        const int step = half << 1;
        const double * restrict w_r = wr + half;
        const double * restrict w_i = wi + half;
        for (int i = 0; i < n; i += step) {
            double * restrict a0r = ar + i;
            double * restrict a0i = ai + i;
            double * restrict a1r = a0r + half;
            double * restrict a1i = a0i + half;
            for (int j = 0; j < half; ++j) {
                double ur = a0r[j], ui = a0i[j];
                double vr = a1r[j], vi = a1i[j];
                double tr = vr * w_r[j] + vi * w_i[j];
                double ti = vi * w_r[j] - vr * w_i[j];
                a0r[j] = ur + tr;
                a0i[j] = ui + ti;
                a1r[j] = ur - tr;
                a1i[j] = ui - ti;
            }
        }
    }
}

static inline long long get_coeff(const double * restrict pi, int i, double scale) {
    double v = pi[i] * scale;
    return (long long)(v + (v >= 0.0 ? 0.5 : -0.5));
}

static void solve(void) {
    int n, m;
    if (!read_int(&n) || !read_int(&m)) return;

    const int need = n + m - 1;
    if (need <= 0) return;

    int sz = 1;
    while (sz < need) sz <<= 1;

    // Én samlet nullstilt minneblokk for ar, ai, wr og wi
    double *mem = (double *)calloc((size_t)sz * 4, sizeof(double));
    if (!mem) return;

    double * restrict ar = mem;
    double * restrict ai = mem + sz;
    double * restrict wr = mem + 2 * sz;
    double * restrict wi = mem + 3 * sz;

    int x;
    for (int i = 0; i < n; ++i) {
        read_int(&x);
        ar[i] = (double)x;
    }
    for (int i = 0; i < m; ++i) {
        read_int(&x);
        ai[i] = (double)x;
    }

    if (sz > 2) {
        wr[1] = 1.0;
        wi[1] = 0.0;
        for (int k = 2; k < sz; k <<= 1) {
            const double ang = -PI / k;
            const double xr = cos(ang), xi = sin(ang);
            const int prev = k >> 1;
            for (int idx = 0; idx < prev; ++idx) {
                double pr = wr[prev + idx], pi = wi[prev + idx];
                wr[k + (idx << 1)] = pr;
                wi[k + (idx << 1)] = pi;
                wr[k + (idx << 1) + 1] = pr * xr - pi * xi;
                wi[k + (idx << 1) + 1] = pr * xi + pi * xr;
            }
        }
    }

    fft_dif(ar, ai, wr, wi, sz);

    for (int i = 0; i < sz; ++i) {
        double r = ar[i], im = ai[i];
        ar[i] = r * r - im * im;
        ai[i] = 2.0 * r * im;
    }

    fft_idit(ar, ai, wr, wi, sz);

    const double scale = 0.5 / sz;
    int last = need - 1;
    while (last > 0 && get_coeff(ai, last, scale) == 0) {
        --last;
    }

    for (int i = 0; i <= last; ++i) {
        if (i) write_char(' ');
        write_ll(get_coeff(ai, i, scale));
    }
    write_char('\n');
    flush_out();

    free(mem);
}

int main(void) {
    solve();
    return 0;
}
