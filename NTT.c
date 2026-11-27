#pragma GCC target("avx2")

#include <immintrin.h>
#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOD 998244353u
#define MOD2 (2u * MOD)
#define INV_MOD (MOD - 2u) /* -MOD^(-1) mod 2^32 */
#define R2 ((uint32_t)(-(uint64_t)MOD % MOD))
#define G 3u
#define OUT_SIZE (1u << 20)

static inline int min_i(int a, int b) { return a < b ? a : b; }
static inline int max_i(int a, int b) { return a > b ? a : b; }

static inline uint32_t reduce(uint64_t x) {
    uint32_t m = (uint32_t)x * INV_MOD;
    uint32_t y = (uint32_t)((x + (uint64_t)m * MOD) >> 32);
    return y >= MOD ? y - MOD : y;
}

static inline uint32_t reduce_lazy(uint64_t x) {
    uint32_t m = (uint32_t)x * INV_MOD;
    return (uint32_t)((x + (uint64_t)m * MOD) >> 32);
}

static inline uint32_t to_mont(uint64_t x) {
    return reduce(x * R2);
}

static inline uint32_t add2(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s >= MOD2 ? s - MOD2 : s;
}

static inline uint32_t sub2(uint32_t a, uint32_t b) {
    uint32_t d = a - b;
    return (int32_t)d < 0 ? d + MOD2 : d;
}

static uint32_t pow_mod(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    while (exp > 0) {
        if (exp & 1) res = res * base % MOD;
        base = base * base % MOD;
        exp >>= 1;
    }
    return (uint32_t)res;
}

static inline __m256i add2_v(__m256i a, __m256i b, __m256i mod2_v) {
    __m256i s = _mm256_add_epi32(a, b);
    return _mm256_min_epu32(s, _mm256_sub_epi32(s, mod2_v));
}

static inline __m256i sub2_v(__m256i a, __m256i b, __m256i mod2_v) {
    __m256i d = _mm256_sub_epi32(a, b);
    return _mm256_min_epu32(d, _mm256_add_epi32(d, mod2_v));
}

static inline __m256i mul_const_lazy_v(__m256i a, __m256i c, __m256i mod_v, __m256i inv_v) {
    __m256i prod_even = _mm256_mul_epu32(a, c);
    __m256i m_even = _mm256_mul_epu32(prod_even, inv_v);
    __m256i t_even = _mm256_add_epi64(prod_even, _mm256_mul_epu32(m_even, mod_v));

    __m256i a_odd = _mm256_srli_epi64(a, 32);
    __m256i prod_odd = _mm256_mul_epu32(a_odd, c);
    __m256i m_odd = _mm256_mul_epu32(prod_odd, inv_v);
    __m256i t_odd = _mm256_add_epi64(prod_odd, _mm256_mul_epu32(m_odd, mod_v));

    return _mm256_blend_epi32(_mm256_srli_epi64(t_even, 32), t_odd, 0xAA);
}

typedef struct {
    uint32_t imag;
    uint32_t iimag;
    uint32_t rate2[22];
    uint32_t irate2[22];
    uint32_t rate3[21];
    uint32_t irate3[21];
} NTT;

static void ntt_init(NTT *ntt) {
    enum { rank2 = 23 };
    uint32_t root[rank2 + 1];
    uint32_t iroot[rank2 + 1];
    root[rank2] = pow_mod(G, (MOD - 1) >> rank2);
    iroot[rank2] = pow_mod(root[rank2], MOD - 2);
    for (int i = rank2 - 1; i >= 0; --i) {
        root[i] = (uint32_t)((uint64_t)root[i + 1] * root[i + 1] % MOD);
        iroot[i] = (uint32_t)((uint64_t)iroot[i + 1] * iroot[i + 1] % MOD);
    }

    ntt->imag = to_mont(root[2]);
    ntt->iimag = to_mont(iroot[2]);

    uint64_t prod = 1, iprod = 1;
    for (int i = 0; i < rank2 - 1; ++i) {
        ntt->rate2[i] = to_mont(root[i + 2] * prod % MOD);
        ntt->irate2[i] = to_mont(iroot[i + 2] * iprod % MOD);
        prod = prod * iroot[i + 2] % MOD;
        iprod = iprod * root[i + 2] % MOD;
    }

    prod = iprod = 1;
    for (int i = 0; i < rank2 - 2; ++i) {
        ntt->rate3[i] = to_mont(root[i + 3] * prod % MOD);
        ntt->irate3[i] = to_mont(iroot[i + 3] * iprod % MOD);
        prod = prod * iroot[i + 3] % MOD;
        iprod = iprod * root[i + 3] % MOD;
    }
}

static void dif_first(const NTT *ntt, uint32_t * restrict a, int orig_len, int h) {
    const int p = 1 << (h - 2);
    const int p2 = p << 1;
    const int p3 = p2 + p;
    const uint32_t im = ntt->imag;

    const __m256i mod_v = _mm256_set1_epi32((int)MOD);
    const __m256i mod2_v = _mm256_set1_epi32((int)MOD2);
    const __m256i inv_v = _mm256_set1_epi32((int)INV_MOD);
    const __m256i im_v = _mm256_set1_epi32((int)im);

    if (orig_len <= p2) {
        const int lim1 = max_i(0, orig_len - p);
        const int lim1_v = lim1 & ~7;
        for (int i = 0; i < lim1_v; i += 8) {
            __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
            __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + p));
            __m256i t3 = mul_const_lazy_v(a1, im_v, mod_v, inv_v);
            _mm256_store_si256((__m256i *)(a + i), add2_v(a0, a1, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p), sub2_v(a0, a1, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p2), add2_v(a0, t3, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p3), sub2_v(a0, t3, mod2_v));
        }
        for (int i = lim1_v; i < lim1; ++i) {
            uint32_t a0 = a[i], a1 = a[i + p];
            uint32_t t3 = reduce_lazy((uint64_t)a1 * im);
            a[i] = add2(a0, a1);
            a[i + p] = sub2(a0, a1);
            a[i + p2] = add2(a0, t3);
            a[i + p3] = sub2(a0, t3);
        }
        const int lim0 = min_i(p, orig_len);
        for (int i = lim1; i < lim0; ++i) {
            uint32_t a0 = a[i];
            a[i + p] = a0;
            a[i + p2] = a0;
            a[i + p3] = a0;
        }
        for (int i = lim0; i < p; ++i) {
            a[i] = a[i + p] = a[i + p2] = a[i + p3] = 0;
        }
    } else {
        const int lim3 = max_i(0, orig_len - p3);
        const int lim3_v = lim3 & ~7;
        for (int i = 0; i < lim3_v; i += 8) {
            __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
            __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + p));
            __m256i a2 = _mm256_load_si256((const __m256i *)(a + i + p2));
            __m256i a3 = _mm256_load_si256((const __m256i *)(a + i + p3));
            __m256i t0 = add2_v(a0, a2, mod2_v);
            __m256i t1 = sub2_v(a0, a2, mod2_v);
            __m256i t2 = add2_v(a1, a3, mod2_v);
            __m256i t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);
            _mm256_store_si256((__m256i *)(a + i), add2_v(t0, t2, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p), sub2_v(t0, t2, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p2), add2_v(t1, t3, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p3), sub2_v(t1, t3, mod2_v));
        }
        for (int i = lim3_v; i < p; ++i) {
            uint32_t a0 = a[i];
            uint32_t a1 = a[i + p];
            uint32_t a2 = (i + p2 < orig_len) ? a[i + p2] : 0u;
            uint32_t a3 = (i + p3 < orig_len) ? a[i + p3] : 0u;
            uint32_t t0 = add2(a0, a2);
            uint32_t t1 = sub2(a0, a2);
            uint32_t t2 = add2(a1, a3);
            uint32_t t3 = reduce_lazy((uint64_t)sub2(a1, a3) * im);
            a[i] = add2(t0, t2);
            a[i + p] = sub2(t0, t2);
            a[i + p2] = add2(t1, t3);
            a[i + p3] = sub2(t1, t3);
        }
    }
}

static void dif_to_base8(const NTT *ntt, uint32_t * restrict a, int orig_len, int h) {
    const __m256i mod_v = _mm256_set1_epi32((int)MOD);
    const __m256i mod2_v = _mm256_set1_epi32((int)MOD2);
    const __m256i inv_v = _mm256_set1_epi32((int)INV_MOD);
    const __m256i im_v = _mm256_set1_epi32((int)ntt->imag);

    dif_first(ntt, a, orig_len, h);
    int len = 2;

    if ((h & 1) == 0) {
        const int p = 1 << (h - 4);
        const int p2 = p << 1;
        const int p3 = p2 + p;

        for (int i = 0; i < p; i += 8) {
            __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
            __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + p));
            __m256i a2 = _mm256_load_si256((const __m256i *)(a + i + p2));
            __m256i a3 = _mm256_load_si256((const __m256i *)(a + i + p3));
            __m256i t0 = add2_v(a0, a2, mod2_v);
            __m256i t1 = sub2_v(a0, a2, mod2_v);
            __m256i t2 = add2_v(a1, a3, mod2_v);
            __m256i t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);
            _mm256_store_si256((__m256i *)(a + i), add2_v(t0, t2, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p), sub2_v(t0, t2, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p2), add2_v(t1, t3, mod2_v));
            _mm256_store_si256((__m256i *)(a + i + p3), sub2_v(t1, t3, mod2_v));
        }

        uint32_t rot = ntt->rate3[0];
        for (int s = 1; s < 4; ++s) {
            const uint32_t rot2 = reduce((uint64_t)rot * rot);
            const uint32_t rot3 = reduce((uint64_t)rot2 * rot);
            const __m256i rot_v = _mm256_set1_epi32((int)rot);
            const __m256i rot2_v = _mm256_set1_epi32((int)rot2);
            const __m256i rot3_v = _mm256_set1_epi32((int)rot3);
            uint32_t * restrict blk = a + (s << (h - 2));
            for (int i = 0; i < p; i += 8) {
                __m256i a0 = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i a1 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p)), rot_v, mod_v, inv_v);
                __m256i a2 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p2)), rot2_v, mod_v, inv_v);
                __m256i a3 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p3)), rot3_v, mod_v, inv_v);
                __m256i t0 = add2_v(a0, a2, mod2_v);
                __m256i t1 = sub2_v(a0, a2, mod2_v);
                __m256i t2 = add2_v(a1, a3, mod2_v);
                __m256i t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);
                _mm256_store_si256((__m256i *)(blk + i), add2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p), sub2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p2), add2_v(t1, t3, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p3), sub2_v(t1, t3, mod2_v));
            }
            if (s + 1 < 4) rot = reduce((uint64_t)rot * ntt->rate3[__builtin_ctz((unsigned)~s)]);
        }

        const int hp = 1 << (h - 5);
        uint32_t rot_r2 = to_mont(1);
        for (int s = 0; s < 16; ++s) {
            const __m256i r_v = _mm256_set1_epi32((int)rot_r2);
            uint32_t * restrict blk = a + (s << (h - 4));
            for (int i = 0; i < hp; i += 8) {
                __m256i u = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i v = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + hp)), r_v, mod_v, inv_v);
                _mm256_store_si256((__m256i *)(blk + i), add2_v(u, v, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + hp), sub2_v(u, v, mod2_v));
            }
            if (s + 1 < 16) rot_r2 = reduce((uint64_t)rot_r2 * ntt->rate2[__builtin_ctz((unsigned)~s)]);
        }
        len = 5;
    }

    while (len + 5 <= h) {
        const int p = 1 << (h - len - 2);
        const int p2 = p << 1;
        const int p3 = p2 + p;
        const int num_blocks = 1 << len;
        uint32_t rot = to_mont(1);

        for (int s = 0; s < num_blocks; ++s) {
            const uint32_t rot2 = reduce((uint64_t)rot * rot);
            const uint32_t rot3 = reduce((uint64_t)rot2 * rot);
            const __m256i rot_v = _mm256_set1_epi32((int)rot);
            const __m256i rot2_v = _mm256_set1_epi32((int)rot2);
            const __m256i rot3_v = _mm256_set1_epi32((int)rot3);
            uint32_t * restrict blk = a + (s << (h - len));

            for (int i = 0; i < p; i += 8) {
                __m256i a0 = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i a1 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p)), rot_v, mod_v, inv_v);
                __m256i a2 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p2)), rot2_v, mod_v, inv_v);
                __m256i a3 = mul_const_lazy_v(_mm256_load_si256((const __m256i *)(blk + i + p3)), rot3_v, mod_v, inv_v);

                __m256i t0 = add2_v(a0, a2, mod2_v);
                __m256i t1 = sub2_v(a0, a2, mod2_v);
                __m256i t2 = add2_v(a1, a3, mod2_v);
                __m256i t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);

                _mm256_store_si256((__m256i *)(blk + i), add2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p), sub2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p2), add2_v(t1, t3, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p3), sub2_v(t1, t3, mod2_v));
            }
            if (s + 1 < num_blocks) {
                rot = reduce((uint64_t)rot * ntt->rate3[__builtin_ctz((unsigned)~s)]);
            }
        }
        len += 2;
    }
}

static void base8_conv(const NTT *ntt, uint32_t * restrict fa, const uint32_t * restrict fb, int h, bool same) {
    const __m256i mod_v = _mm256_set1_epi32((int)MOD);
    const __m256i mod2_v = _mm256_set1_epi32((int)MOD2);
    const __m256i inv_v = _mm256_set1_epi32((int)INV_MOD);

    const __m256i p1 = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const __m256i p2 = _mm256_setr_epi32(6, 7, 0, 1, 2, 3, 4, 5);
    const __m256i p3 = _mm256_setr_epi32(5, 6, 7, 0, 1, 2, 3, 4);
    const __m256i p4 = _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3);
    const __m256i p5 = _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2);
    const __m256i p6 = _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1);
    const __m256i p7 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);

    const int num_pairs = 1 << (h - 4);
    uint32_t r = to_mont(1);

    for (int k = 0; k < num_pairs; ++k) {
        const uint32_t roots[2] = {r, sub2(0, r)};

        for (int side = 0; side < 2; ++side) {
            uint32_t * restrict pa = fa + (k << 4) + (side << 3);
            const uint32_t * restrict pb = same ? pa : (fb + (k << 4) + (side << 3));

            __m256i vb = _mm256_load_si256((const __m256i *)pb);
            __m256i vbw = mul_const_lazy_v(vb, _mm256_set1_epi32((int)roots[side]), mod_v, inv_v);

            __m256i acc = mul_const_lazy_v(vb, _mm256_set1_epi32((int)pa[0]), mod_v, inv_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0x80), p1), _mm256_set1_epi32((int)pa[1]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xC0), p2), _mm256_set1_epi32((int)pa[2]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xE0), p3), _mm256_set1_epi32((int)pa[3]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xF0), p4), _mm256_set1_epi32((int)pa[4]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xF8), p5), _mm256_set1_epi32((int)pa[5]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xFC), p6), _mm256_set1_epi32((int)pa[6]), mod_v, inv_v), mod2_v);
            acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xFE), p7), _mm256_set1_epi32((int)pa[7]), mod_v, inv_v), mod2_v);

            _mm256_store_si256((__m256i *)pa, acc);
        }

        if (k + 1 < num_pairs) {
            r = reduce((uint64_t)r * ntt->rate2[__builtin_ctz((unsigned)~k)]);
        }
    }
}

static void dit_from_base8(const NTT *ntt, uint32_t * restrict a, int h, int res_len) {
    const __m256i mod_v = _mm256_set1_epi32((int)MOD);
    const __m256i mod2_v = _mm256_set1_epi32((int)MOD2);
    const __m256i inv_v = _mm256_set1_epi32((int)INV_MOD);
    const __m256i iim_v = _mm256_set1_epi32((int)ntt->iimag);

    int len = h - 3;
    const int stop_len = ((h & 1) == 0) ? 5 : 2;

    while (len > stop_len) {
        const int p = 1 << (h - len);
        const int p2 = p << 1;
        const int p3 = p2 + p;
        const int num_blocks = 1 << (len - 2);
        uint32_t irot = to_mont(1);

        for (int s = 0; s < num_blocks; ++s) {
            const uint32_t irot2 = reduce((uint64_t)irot * irot);
            const uint32_t irot3 = reduce((uint64_t)irot2 * irot);
            const __m256i irot_v = _mm256_set1_epi32((int)irot);
            const __m256i irot2_v = _mm256_set1_epi32((int)irot2);
            const __m256i irot3_v = _mm256_set1_epi32((int)irot3);
            uint32_t * restrict blk = a + (s << (h - len + 2));

            for (int i = 0; i < p; i += 8) {
                __m256i a0 = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i a1 = _mm256_load_si256((const __m256i *)(blk + i + p));
                __m256i a2 = _mm256_load_si256((const __m256i *)(blk + i + p2));
                __m256i a3 = _mm256_load_si256((const __m256i *)(blk + i + p3));

                __m256i t0 = add2_v(a0, a1, mod2_v);
                __m256i t1 = sub2_v(a0, a1, mod2_v);
                __m256i t2 = add2_v(a2, a3, mod2_v);
                __m256i t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);

                _mm256_store_si256((__m256i *)(blk + i), add2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p), mul_const_lazy_v(add2_v(t1, t3, mod2_v), irot_v, mod_v, inv_v));
                _mm256_store_si256((__m256i *)(blk + i + p2), mul_const_lazy_v(sub2_v(t0, t2, mod2_v), irot2_v, mod_v, inv_v));
                _mm256_store_si256((__m256i *)(blk + i + p3), mul_const_lazy_v(sub2_v(t1, t3, mod2_v), irot3_v, mod_v, inv_v));
            }
            if (s + 1 < num_blocks) {
                irot = reduce((uint64_t)irot * ntt->irate3[__builtin_ctz((unsigned)~s)]);
            }
        }
        len -= 2;
    }

    if ((h & 1) == 0) {
        const int hp = 1 << (h - 5);
        uint32_t irot_r2 = to_mont(1);
        for (int s = 0; s < 16; ++s) {
            const __m256i r_v = _mm256_set1_epi32((int)irot_r2);
            uint32_t * restrict blk = a + (s << (h - 4));
            for (int i = 0; i < hp; i += 8) {
                __m256i u = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i v = _mm256_load_si256((const __m256i *)(blk + i + hp));
                _mm256_store_si256((__m256i *)(blk + i), add2_v(u, v, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + hp), mul_const_lazy_v(sub2_v(u, v, mod2_v), r_v, mod_v, inv_v));
            }
            if (s + 1 < 16) irot_r2 = reduce((uint64_t)irot_r2 * ntt->irate2[__builtin_ctz((unsigned)~s)]);
        }

        const int p = 1 << (h - 4);
        const int p2 = p << 1;
        const int p3 = p2 + p;
        uint32_t irot = to_mont(1);
        for (int s = 0; s < 4; ++s) {
            const uint32_t irot2 = reduce((uint64_t)irot * irot);
            const uint32_t irot3 = reduce((uint64_t)irot2 * irot);
            const __m256i irot_v = _mm256_set1_epi32((int)irot);
            const __m256i irot2_v = _mm256_set1_epi32((int)irot2);
            const __m256i irot3_v = _mm256_set1_epi32((int)irot3);
            uint32_t * restrict blk = a + (s << (h - 2));
            for (int i = 0; i < p; i += 8) {
                __m256i a0 = _mm256_load_si256((const __m256i *)(blk + i));
                __m256i a1 = _mm256_load_si256((const __m256i *)(blk + i + p));
                __m256i a2 = _mm256_load_si256((const __m256i *)(blk + i + p2));
                __m256i a3 = _mm256_load_si256((const __m256i *)(blk + i + p3));
                __m256i t0 = add2_v(a0, a1, mod2_v);
                __m256i t1 = sub2_v(a0, a1, mod2_v);
                __m256i t2 = add2_v(a2, a3, mod2_v);
                __m256i t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);
                _mm256_store_si256((__m256i *)(blk + i), add2_v(t0, t2, mod2_v));
                _mm256_store_si256((__m256i *)(blk + i + p), mul_const_lazy_v(add2_v(t1, t3, mod2_v), irot_v, mod_v, inv_v));
                _mm256_store_si256((__m256i *)(blk + i + p2), mul_const_lazy_v(sub2_v(t0, t2, mod2_v), irot2_v, mod_v, inv_v));
                _mm256_store_si256((__m256i *)(blk + i + p3), mul_const_lazy_v(sub2_v(t1, t3, mod2_v), irot3_v, mod_v, inv_v));
            }
            if (s + 1 < 4) irot = reduce((uint64_t)irot * ntt->irate3[__builtin_ctz((unsigned)~s)]);
        }
    }

    const int p = 1 << (h - 2);
    const int p2 = p << 1;
    const int p3 = p2 + p;
    const uint32_t inv_n = pow_mod(1ULL << (h - 3), MOD - 2);
    const __m256i inv_n_v = _mm256_set1_epi32((int)inv_n);

    for (int i = 0; i < p; i += 8) {
        __m256i a0 = _mm256_load_si256((const __m256i *)(a + i));
        __m256i a1 = _mm256_load_si256((const __m256i *)(a + i + p));
        __m256i a2 = _mm256_load_si256((const __m256i *)(a + i + p2));
        __m256i a3 = _mm256_load_si256((const __m256i *)(a + i + p3));

        __m256i t0 = add2_v(a0, a1, mod2_v);
        __m256i t1 = sub2_v(a0, a1, mod2_v);
        __m256i t2 = add2_v(a2, a3, mod2_v);
        __m256i t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);

        __m256i y0 = mul_const_lazy_v(add2_v(t0, t2, mod2_v), inv_n_v, mod_v, inv_v);
        __m256i y1 = mul_const_lazy_v(add2_v(t1, t3, mod2_v), inv_n_v, mod_v, inv_v);
        __m256i y2 = mul_const_lazy_v(sub2_v(t0, t2, mod2_v), inv_n_v, mod_v, inv_v);
        __m256i y3 = mul_const_lazy_v(sub2_v(t1, t3, mod2_v), inv_n_v, mod_v, inv_v);

        y0 = _mm256_min_epu32(y0, _mm256_sub_epi32(y0, mod_v));
        y1 = _mm256_min_epu32(y1, _mm256_sub_epi32(y1, mod_v));
        y2 = _mm256_min_epu32(y2, _mm256_sub_epi32(y2, mod_v));
        y3 = _mm256_min_epu32(y3, _mm256_sub_epi32(y3, mod_v));

        _mm256_store_si256((__m256i *)(a + i), y0);
        _mm256_store_si256((__m256i *)(a + i + p), y1);
        if (i < res_len - p2) _mm256_store_si256((__m256i *)(a + i + p2), y2);
        if (i < res_len - p3) _mm256_store_si256((__m256i *)(a + i + p3), y3);
    }
}

typedef struct {
    char *in_buf;
    const char *cur;
    const char *end;
    size_t out_pos;
} FastIO;

alignas(64) static char out_buf[OUT_SIZE];

static const char DIGITS4[40001] = {
#define D1(a, b, c) #a #b #c "0" #a #b #c "1" #a #b #c "2" #a #b #c "3" #a #b #c "4" \
                    #a #b #c "5" #a #b #c "6" #a #b #c "7" #a #b #c "8" #a #b #c "9"
#define D2(a, b) D1(a, b, 0) D1(a, b, 1) D1(a, b, 2) D1(a, b, 3) D1(a, b, 4) \
                 D1(a, b, 5) D1(a, b, 6) D1(a, b, 7) D1(a, b, 8) D1(a, b, 9)
#define D3(a) D2(a, 0) D2(a, 1) D2(a, 2) D2(a, 3) D2(a, 4) \
              D2(a, 5) D2(a, 6) D2(a, 7) D2(a, 8) D2(a, 9)
    D3(0) D3(1) D3(2) D3(3) D3(4) D3(5) D3(6) D3(7) D3(8) D3(9)
#undef D3
#undef D2
#undef D1
};

static void io_init(FastIO *io) {
    const size_t CHUNK = 1u << 20;
    size_t cap = CHUNK;
    size_t sz = 0;
    io->in_buf = (char *)malloc(cap);
    while (io->in_buf) {
        if (sz + CHUNK > cap) {
            cap *= 2;
            char *next = (char *)realloc(io->in_buf, cap);
            if (!next) break;
            io->in_buf = next;
        }
        size_t got = fread(io->in_buf + sz, 1, CHUNK, stdin);
        sz += got;
        if (got < CHUNK) break;
    }
    io->cur = io->in_buf;
    io->end = io->in_buf + sz;
    io->out_pos = 0;
    if (io->end - io->cur >= 3 &&
        (unsigned char)io->cur[0] == 0xEF &&
        (unsigned char)io->cur[1] == 0xBB &&
        (unsigned char)io->cur[2] == 0xBF) {
        io->cur += 3;
    }
}

static inline void io_flush(FastIO *io) {
    if (io->out_pos > 0) {
        fwrite(out_buf, 1, io->out_pos, stdout);
        io->out_pos = 0;
    }
}

static void io_destroy(FastIO *io) {
    io_flush(io);
    free(io->in_buf);
}

static inline uint32_t next_u32(FastIO *io) {
    while (io->cur < io->end && (unsigned char)*io->cur <= ' ') ++io->cur;
    uint64_t val = 0;
    while (io->cur < io->end && (unsigned char)(*io->cur - '0') <= 9) {
        val = val * 10 + (uint32_t)(*io->cur++ - '0');
        if (val >= (1ULL << 60)) val %= MOD;
    }
    return (uint32_t)(val >= MOD ? val % MOD : val);
}

static inline void write_char(FastIO *io, char c) {
    if (io->out_pos == OUT_SIZE) io_flush(io);
    out_buf[io->out_pos++] = c;
}

static inline void write_u32(FastIO *io, uint32_t x) {
    if (io->out_pos + 16 >= OUT_SIZE) io_flush(io);
    if (x < 10000u) {
        if (x >= 1000u) {
            memcpy(out_buf + io->out_pos, DIGITS4 + x * 4, 4);
            io->out_pos += 4;
        } else if (x >= 100u) {
            memcpy(out_buf + io->out_pos, DIGITS4 + x * 4 + 1, 3);
            io->out_pos += 3;
        } else if (x >= 10u) {
            memcpy(out_buf + io->out_pos, DIGITS4 + x * 4 + 2, 2);
            io->out_pos += 2;
        } else {
            out_buf[io->out_pos++] = (char)('0' + x);
        }
        return;
    }
    if (x < 100000000u) {
        uint32_t hi = x / 10000u;
        uint32_t lo = x % 10000u;
        write_u32(io, hi);
        memcpy(out_buf + io->out_pos, DIGITS4 + lo * 4, 4);
        io->out_pos += 4;
        return;
    }
    uint32_t hi = x / 100000000u;
    uint32_t rem = x % 100000000u;
    out_buf[io->out_pos++] = (char)('0' + hi);
    memcpy(out_buf + io->out_pos, DIGITS4 + (rem / 10000u) * 4, 4);
    memcpy(out_buf + io->out_pos + 4, DIGITS4 + (rem % 10000u) * 4, 4);
    io->out_pos += 8;
}

alignas(64) static uint32_t fa[1 << 20];
alignas(64) static uint32_t fb[1 << 20];

int main(void) {
    FastIO io;
    io_init(&io);

    const int n = (int)next_u32(&io);
    const int m = (int)next_u32(&io);
    if (n == 0 || m == 0) {
        io_destroy(&io);
        return 0;
    }

    const int res_len = n + m - 1;

    if (min_i(n, m) <= 32) {
        for (int i = 0; i < n; ++i) fa[i] = next_u32(&io);
        for (int j = 0; j < m; ++j) fb[j] = next_u32(&io);
        __uint128_t *acc = (__uint128_t *)calloc((size_t)res_len, sizeof(__uint128_t));
        if (n <= m) {
            for (int i = 0; i < n; ++i) {
                const uint64_t ai = fa[i];
                if (ai) {
                    for (int j = 0; j < m; ++j) {
                        acc[i + j] += ai * fb[j];
                    }
                }
            }
        } else {
            for (int j = 0; j < m; ++j) {
                const uint64_t bj = fb[j];
                if (bj) {
                    for (int i = 0; i < n; ++i) {
                        acc[i + j] += bj * fa[i];
                    }
                }
            }
        }
        for (int i = 0; i < res_len; ++i) {
            if (i > 0) write_char(&io, ' ');
            write_u32(&io, (uint32_t)(acc[i] % MOD));
        }
        write_char(&io, '\n');
        free(acc);
        io_destroy(&io);
        return 0;
    }

    int h = 0;
    while ((1 << h) < res_len) ++h;

    for (int i = 0; i < n; ++i) fa[i] = to_mont(next_u32(&io));
    for (int i = 0; i < m; ++i) fb[i] = to_mont(next_u32(&io));

    const bool same = (n == m && memcmp(fa, fb, (size_t)n * sizeof(uint32_t)) == 0);

    static NTT ntt;
    ntt_init(&ntt);
    dif_to_base8(&ntt, fa, n, h);
    if (!same) dif_to_base8(&ntt, fb, m, h);
    base8_conv(&ntt, fa, fb, h, same);
    dit_from_base8(&ntt, fa, h, res_len);

    for (int i = 0; i < res_len; ++i) {
        if (i > 0) write_char(&io, ' ');
        write_u32(&io, fa[i]);
    }
    write_char(&io, '\n');
    io_destroy(&io);
    return 0;
}
