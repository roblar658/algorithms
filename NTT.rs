use std::io::{self, Read, Write};
use std::ptr;

const MOD: u32 = 998_244_353;
const MOD2: u32 = 2 * MOD;
const INV_MOD: u32 = MOD.wrapping_sub(2); // -MOD^(-1) mod 2^32
const R2: u64 = ((1u128 << 64) % (MOD as u128)) as u64;
const G: u64 = 3;

#[repr(align(64))]
struct AlignedBuf([u32; 1 << 20]);

static mut FA: AlignedBuf = AlignedBuf([0; 1 << 20]);
static mut FB: AlignedBuf = AlignedBuf([0; 1 << 20]);

#[inline(always)]
const fn reduce(x: u64) -> u32 {
    let m = (x as u32).wrapping_mul(INV_MOD);
    let y = ((x + (m as u64) * (MOD as u64)) >> 32) as u32;
    if y >= MOD { y - MOD } else { y }
}

#[inline(always)]
const fn reduce_lazy(x: u64) -> u32 {
    let m = (x as u32).wrapping_mul(INV_MOD);
    ((x + (m as u64) * (MOD as u64)) >> 32) as u32
}

#[inline(always)]
const fn to_mont(x: u64) -> u32 {
    reduce(x * R2)
}

#[inline(always)]
fn add2(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= MOD2 { s - MOD2 } else { s }
}

#[inline(always)]
fn sub2(a: u32, b: u32) -> u32 {
    let (d, borrow) = a.overflowing_sub(b);
    if borrow { d.wrapping_add(MOD2) } else { d }
}

const fn pow_mod(mut base: u64, mut exp: u64) -> u32 {
    let mut res = 1u64;
    base %= MOD as u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = res * base % (MOD as u64);
        }
        base = base * base % (MOD as u64);
        exp >>= 1;
    }
    res as u32
}

struct NttTables {
    imag: u32,
    iimag: u32,
    rate2: [u32; 22],
    irate2: [u32; 22],
    rate3: [u32; 21],
    irate3: [u32; 21],
}

impl NttTables {
    const fn new() -> Self {
        const RANK2: usize = 23;
        let mut root = [0u32; RANK2 + 1];
        let mut iroot = [0u32; RANK2 + 1];
        root[RANK2] = pow_mod(G, (MOD as u64 - 1) >> RANK2);
        iroot[RANK2] = pow_mod(root[RANK2] as u64, MOD as u64 - 2);

        let mut i = RANK2;
        while i > 0 {
            i -= 1;
            root[i] = ((root[i + 1] as u64) * (root[i + 1] as u64) % (MOD as u64)) as u32;
            iroot[i] = ((iroot[i + 1] as u64) * (iroot[i + 1] as u64) % (MOD as u64)) as u32;
        }

        let imag = to_mont(root[2] as u64);
        let iimag = to_mont(iroot[2] as u64);

        let mut rate2 = [0u32; 22];
        let mut irate2 = [0u32; 22];
        let mut prod = 1u64;
        let mut iprod = 1u64;
        let mut k = 0;
        while k < 22 {
            rate2[k] = to_mont((root[k + 2] as u64) * prod % (MOD as u64));
            irate2[k] = to_mont((iroot[k + 2] as u64) * iprod % (MOD as u64));
            prod = prod * (iroot[k + 2] as u64) % (MOD as u64);
            iprod = iprod * (root[k + 2] as u64) % (MOD as u64);
            k += 1;
        }

        let mut rate3 = [0u32; 21];
        let mut irate3 = [0u32; 21];
        prod = 1;
        iprod = 1;
        k = 0;
        while k < 21 {
            rate3[k] = to_mont((root[k + 3] as u64) * prod % (MOD as u64));
            irate3[k] = to_mont((iroot[k + 3] as u64) * iprod % (MOD as u64));
            prod = prod * (iroot[k + 3] as u64) % (MOD as u64);
            iprod = iprod * (root[k + 3] as u64) % (MOD as u64);
            k += 1;
        }

        Self {
            imag,
            iimag,
            rate2,
            irate2,
            rate3,
            irate3,
        }
    }
}

const NTT: NttTables = NttTables::new();

const fn build_digits4() -> [u8; 40_000] {
    let mut buf = [0u8; 40_000];
    let mut i = 0;
    while i < 10_000 {
        let off = i * 4;
        buf[off] = b'0' + (i / 1000) as u8;
        buf[off + 1] = b'0' + ((i / 100) % 10) as u8;
        buf[off + 2] = b'0' + ((i / 10) % 10) as u8;
        buf[off + 3] = b'0' + (i % 10) as u8;
        i += 1;
    }
    buf
}

const DIGITS4: [u8; 40_000] = build_digits4();

#[cfg(target_arch = "x86_64")]
mod avx2_ntt {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn add2_v(a: __m256i, b: __m256i, mod2_v: __m256i) -> __m256i {
        let s = _mm256_add_epi32(a, b);
        _mm256_min_epu32(s, _mm256_sub_epi32(s, mod2_v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sub2_v(a: __m256i, b: __m256i, mod2_v: __m256i) -> __m256i {
        let d = _mm256_sub_epi32(a, b);
        _mm256_min_epu32(d, _mm256_add_epi32(d, mod2_v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mul_const_lazy_v(a: __m256i, c: __m256i, mod_v: __m256i, inv_v: __m256i) -> __m256i {
        let prod_even = _mm256_mul_epu32(a, c);
        let m_even = _mm256_mul_epu32(prod_even, inv_v);
        let t_even = _mm256_add_epi64(prod_even, _mm256_mul_epu32(m_even, mod_v));

        let a_odd = _mm256_srli_epi64(a, 32);
        let prod_odd = _mm256_mul_epu32(a_odd, c);
        let m_odd = _mm256_mul_epu32(prod_odd, inv_v);
        let t_odd = _mm256_add_epi64(prod_odd, _mm256_mul_epu32(m_odd, mod_v));

        _mm256_blend_epi32(_mm256_srli_epi64(t_even, 32), t_odd, 0xAA)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dif_to_base8(a: *mut u32, orig_len: usize, h: usize) {
        let mod_v = _mm256_set1_epi32(MOD as i32);
        let mod2_v = _mm256_set1_epi32(MOD2 as i32);
        let inv_v = _mm256_set1_epi32(INV_MOD as i32);
        let im = NTT.imag;
        let im_v = _mm256_set1_epi32(im as i32);

        // Første DIF-steg utnytter zero-padding i [orig_len .. size)
        let p0 = 1usize << (h - 2);
        let p0_2 = p0 << 1;
        let p0_3 = p0_2 + p0;

        if orig_len <= p0_2 {
            let lim1 = orig_len.saturating_sub(p0);
            let lim1_v = lim1 & !7;
            let mut i = 0;
            while i < lim1_v {
                let a0 = _mm256_load_si256(a.add(i) as *const __m256i);
                let a1 = _mm256_load_si256(a.add(i + p0) as *const __m256i);
                let t3 = mul_const_lazy_v(a1, im_v, mod_v, inv_v);
                _mm256_store_si256(a.add(i) as *mut __m256i, add2_v(a0, a1, mod2_v));
                _mm256_store_si256(a.add(i + p0) as *mut __m256i, sub2_v(a0, a1, mod2_v));
                _mm256_store_si256(a.add(i + p0_2) as *mut __m256i, add2_v(a0, t3, mod2_v));
                _mm256_store_si256(a.add(i + p0_3) as *mut __m256i, sub2_v(a0, t3, mod2_v));
                i += 8;
            }
            while i < lim1 {
                let a0 = *a.add(i);
                let a1 = *a.add(i + p0);
                let t3 = reduce_lazy((a1 as u64) * (im as u64));
                *a.add(i) = add2(a0, a1);
                *a.add(i + p0) = sub2(a0, a1);
                *a.add(i + p0_2) = add2(a0, t3);
                *a.add(i + p0_3) = sub2(a0, t3);
                i += 1;
            }
            let lim0 = orig_len.min(p0);
            while i < lim0 {
                let a0 = *a.add(i);
                *a.add(i + p0) = a0;
                *a.add(i + p0_2) = a0;
                *a.add(i + p0_3) = a0;
                i += 1;
            }
            while i < p0 {
                *a.add(i) = 0;
                *a.add(i + p0) = 0;
                *a.add(i + p0_2) = 0;
                *a.add(i + p0_3) = 0;
                i += 1;
            }
        } else {
            let lim3 = orig_len.saturating_sub(p0_3);
            let lim3_v = lim3 & !7;
            let mut i = 0;
            while i < lim3_v {
                let a0 = _mm256_load_si256(a.add(i) as *const __m256i);
                let a1 = _mm256_load_si256(a.add(i + p0) as *const __m256i);
                let a2 = _mm256_load_si256(a.add(i + p0_2) as *const __m256i);
                let a3 = _mm256_load_si256(a.add(i + p0_3) as *const __m256i);
                let t0 = add2_v(a0, a2, mod2_v);
                let t1 = sub2_v(a0, a2, mod2_v);
                let t2 = add2_v(a1, a3, mod2_v);
                let t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);
                _mm256_store_si256(a.add(i) as *mut __m256i, add2_v(t0, t2, mod2_v));
                _mm256_store_si256(a.add(i + p0) as *mut __m256i, sub2_v(t0, t2, mod2_v));
                _mm256_store_si256(a.add(i + p0_2) as *mut __m256i, add2_v(t1, t3, mod2_v));
                _mm256_store_si256(a.add(i + p0_3) as *mut __m256i, sub2_v(t1, t3, mod2_v));
                i += 8;
            }
            while i < p0 {
                let a0 = *a.add(i);
                let a1 = *a.add(i + p0);
                let a2 = if i + p0_2 < orig_len { *a.add(i + p0_2) } else { 0 };
                let a3 = if i + p0_3 < orig_len { *a.add(i + p0_3) } else { 0 };
                let t0 = add2(a0, a2);
                let t1 = sub2(a0, a2);
                let t2 = add2(a1, a3);
                let t3 = reduce_lazy((sub2(a1, a3) as u64) * (im as u64));
                *a.add(i) = add2(t0, t2);
                *a.add(i + p0) = sub2(t0, t2);
                *a.add(i + p0_2) = add2(t1, t3);
                *a.add(i + p0_3) = sub2(t1, t3);
                i += 1;
            }
        }

        let mut len = 2usize;
        if (h & 1) == 0 {
            let p = 1usize << (h - 4);
            let p2 = p << 1;
            let p3 = p2 + p;
            let mut rot = to_mont(1);
            for s in 0..4usize {
                let rot2 = reduce((rot as u64) * (rot as u64));
                let rot3 = reduce((rot2 as u64) * (rot as u64));
                let rot_v = _mm256_set1_epi32(rot as i32);
                let rot2_v = _mm256_set1_epi32(rot2 as i32);
                let rot3_v = _mm256_set1_epi32(rot3 as i32);
                let blk = a.add(s << (h - 2));
                let mut i = 0;
                while i < p {
                    let a0 = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let a1 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p) as *const __m256i), rot_v, mod_v, inv_v);
                    let a2 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p2) as *const __m256i), rot2_v, mod_v, inv_v);
                    let a3 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p3) as *const __m256i), rot3_v, mod_v, inv_v);
                    let t0 = add2_v(a0, a2, mod2_v);
                    let t1 = sub2_v(a0, a2, mod2_v);
                    let t2 = add2_v(a1, a3, mod2_v);
                    let t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);
                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p) as *mut __m256i, sub2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p2) as *mut __m256i, add2_v(t1, t3, mod2_v));
                    _mm256_store_si256(blk.add(i + p3) as *mut __m256i, sub2_v(t1, t3, mod2_v));
                    i += 8;
                }
                if s + 1 < 4 {
                    rot = reduce((rot as u64) * (NTT.rate3[(!s).trailing_zeros() as usize] as u64));
                }
            }

            let hp = 1usize << (h - 5);
            let mut rot_r2 = to_mont(1);
            for s in 0..16usize {
                let r_v = _mm256_set1_epi32(rot_r2 as i32);
                let blk = a.add(s << (h - 4));
                let mut i = 0;
                while i < hp {
                    let u = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let v = mul_const_lazy_v(_mm256_load_si256(blk.add(i + hp) as *const __m256i), r_v, mod_v, inv_v);
                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(u, v, mod2_v));
                    _mm256_store_si256(blk.add(i + hp) as *mut __m256i, sub2_v(u, v, mod2_v));
                    i += 8;
                }
                if s + 1 < 16 {
                    rot_r2 = reduce((rot_r2 as u64) * (NTT.rate2[(!s).trailing_zeros() as usize] as u64));
                }
            }
            len = 5;
        }

        while len + 5 <= h {
            let p = 1usize << (h - len - 2);
            let p2 = p << 1;
            let p3 = p2 + p;
            let num_blocks = 1usize << len;
            let mut rot = to_mont(1);

            for s in 0..num_blocks {
                let rot2 = reduce((rot as u64) * (rot as u64));
                let rot3 = reduce((rot2 as u64) * (rot as u64));
                let rot_v = _mm256_set1_epi32(rot as i32);
                let rot2_v = _mm256_set1_epi32(rot2 as i32);
                let rot3_v = _mm256_set1_epi32(rot3 as i32);
                let blk = a.add(s << (h - len));

                let mut i = 0;
                while i < p {
                    let a0 = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let a1 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p) as *const __m256i), rot_v, mod_v, inv_v);
                    let a2 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p2) as *const __m256i), rot2_v, mod_v, inv_v);
                    let a3 = mul_const_lazy_v(_mm256_load_si256(blk.add(i + p3) as *const __m256i), rot3_v, mod_v, inv_v);

                    let t0 = add2_v(a0, a2, mod2_v);
                    let t1 = sub2_v(a0, a2, mod2_v);
                    let t2 = add2_v(a1, a3, mod2_v);
                    let t3 = mul_const_lazy_v(sub2_v(a1, a3, mod2_v), im_v, mod_v, inv_v);

                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p) as *mut __m256i, sub2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p2) as *mut __m256i, add2_v(t1, t3, mod2_v));
                    _mm256_store_si256(blk.add(i + p3) as *mut __m256i, sub2_v(t1, t3, mod2_v));
                    i += 8;
                }
                if s + 1 < num_blocks {
                    rot = reduce((rot as u64) * (NTT.rate3[(!s).trailing_zeros() as usize] as u64));
                }
            }
            len += 2;
        }
    }

    // Sammenslått størrelse-8 vridd konvolusjon mod (X^8 -/+ r) i 256-bits YMM-registre
    #[target_feature(enable = "avx2")]
    pub unsafe fn base8_conv(fa: *mut u32, fb: *const u32, h: usize, same: bool) {
        let mod_v = _mm256_set1_epi32(MOD as i32);
        let mod2_v = _mm256_set1_epi32(MOD2 as i32);
        let inv_v = _mm256_set1_epi32(INV_MOD as i32);

        let p1 = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
        let p2 = _mm256_setr_epi32(6, 7, 0, 1, 2, 3, 4, 5);
        let p3 = _mm256_setr_epi32(5, 6, 7, 0, 1, 2, 3, 4);
        let p4 = _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3);
        let p5 = _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2);
        let p6 = _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1);
        let p7 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);

        let num_pairs = 1usize << (h - 4);
        let mut r = to_mont(1);

        for k in 0..num_pairs {
            let roots = [r, sub2(0, r)];
            for (side, &rt) in roots.iter().enumerate() {
                let pa = fa.add((k << 4) + (side << 3));
                let pb = if same { pa as *const u32 } else { fb.add((k << 4) + (side << 3)) };

                let vb = _mm256_load_si256(pb as *const __m256i);
                let vbw = mul_const_lazy_v(vb, _mm256_set1_epi32(rt as i32), mod_v, inv_v);

                let mut acc = mul_const_lazy_v(vb, _mm256_set1_epi32(*pa as i32), mod_v, inv_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0x80), p1), _mm256_set1_epi32(*pa.add(1) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xC0), p2), _mm256_set1_epi32(*pa.add(2) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xE0), p3), _mm256_set1_epi32(*pa.add(3) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xF0), p4), _mm256_set1_epi32(*pa.add(4) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xF8), p5), _mm256_set1_epi32(*pa.add(5) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xFC), p6), _mm256_set1_epi32(*pa.add(6) as i32), mod_v, inv_v), mod2_v);
                acc = add2_v(acc, mul_const_lazy_v(_mm256_permutevar8x32_epi32(_mm256_blend_epi32(vb, vbw, 0xFE), p7), _mm256_set1_epi32(*pa.add(7) as i32), mod_v, inv_v), mod2_v);

                _mm256_store_si256(pa as *mut __m256i, acc);
            }

            if k + 1 < num_pairs {
                r = reduce((r as u64) * (NTT.rate2[(!k).trailing_zeros() as usize] as u64));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dit_from_base8(a: *mut u32, h: usize, res_len: usize) {
        let mod_v = _mm256_set1_epi32(MOD as i32);
        let mod2_v = _mm256_set1_epi32(MOD2 as i32);
        let inv_v = _mm256_set1_epi32(INV_MOD as i32);
        let iim_v = _mm256_set1_epi32(NTT.iimag as i32);

        let mut len = h - 3;
        let stop_len = if (h & 1) == 0 { 5 } else { 2 };

        while len > stop_len {
            let p = 1usize << (h - len);
            let p2 = p << 1;
            let p3 = p2 + p;
            let num_blocks = 1usize << (len - 2);
            let mut irot = to_mont(1);

            for s in 0..num_blocks {
                let irot2 = reduce((irot as u64) * (irot as u64));
                let irot3 = reduce((irot2 as u64) * (irot as u64));
                let irot_v = _mm256_set1_epi32(irot as i32);
                let irot2_v = _mm256_set1_epi32(irot2 as i32);
                let irot3_v = _mm256_set1_epi32(irot3 as i32);
                let blk = a.add(s << (h - len + 2));

                let mut i = 0;
                while i < p {
                    let a0 = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let a1 = _mm256_load_si256(blk.add(i + p) as *const __m256i);
                    let a2 = _mm256_load_si256(blk.add(i + p2) as *const __m256i);
                    let a3 = _mm256_load_si256(blk.add(i + p3) as *const __m256i);

                    let t0 = add2_v(a0, a1, mod2_v);
                    let t1 = sub2_v(a0, a1, mod2_v);
                    let t2 = add2_v(a2, a3, mod2_v);
                    let t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);

                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p) as *mut __m256i, mul_const_lazy_v(add2_v(t1, t3, mod2_v), irot_v, mod_v, inv_v));
                    _mm256_store_si256(blk.add(i + p2) as *mut __m256i, mul_const_lazy_v(sub2_v(t0, t2, mod2_v), irot2_v, mod_v, inv_v));
                    _mm256_store_si256(blk.add(i + p3) as *mut __m256i, mul_const_lazy_v(sub2_v(t1, t3, mod2_v), irot3_v, mod_v, inv_v));
                    i += 8;
                }
                if s + 1 < num_blocks {
                    irot = reduce((irot as u64) * (NTT.irate3[(!s).trailing_zeros() as usize] as u64));
                }
            }
            len -= 2;
        }

        if (h & 1) == 0 {
            let hp = 1usize << (h - 5);
            let mut irot_r2 = to_mont(1);
            for s in 0..16usize {
                let r_v = _mm256_set1_epi32(irot_r2 as i32);
                let blk = a.add(s << (h - 4));
                let mut i = 0;
                while i < hp {
                    let u = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let v = _mm256_load_si256(blk.add(i + hp) as *const __m256i);
                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(u, v, mod2_v));
                    _mm256_store_si256(blk.add(i + hp) as *mut __m256i, mul_const_lazy_v(sub2_v(u, v, mod2_v), r_v, mod_v, inv_v));
                    i += 8;
                }
                if s + 1 < 16 {
                    irot_r2 = reduce((irot_r2 as u64) * (NTT.irate2[(!s).trailing_zeros() as usize] as u64));
                }
            }

            let p = 1usize << (h - 4);
            let p2 = p << 1;
            let p3 = p2 + p;
            let mut irot = to_mont(1);
            for s in 0..4usize {
                let irot2 = reduce((irot as u64) * (irot as u64));
                let irot3 = reduce((irot2 as u64) * (irot as u64));
                let irot_v = _mm256_set1_epi32(irot as i32);
                let irot2_v = _mm256_set1_epi32(irot2 as i32);
                let irot3_v = _mm256_set1_epi32(irot3 as i32);
                let blk = a.add(s << (h - 2));
                let mut i = 0;
                while i < p {
                    let a0 = _mm256_load_si256(blk.add(i) as *const __m256i);
                    let a1 = _mm256_load_si256(blk.add(i + p) as *const __m256i);
                    let a2 = _mm256_load_si256(blk.add(i + p2) as *const __m256i);
                    let a3 = _mm256_load_si256(blk.add(i + p3) as *const __m256i);
                    let t0 = add2_v(a0, a1, mod2_v);
                    let t1 = sub2_v(a0, a1, mod2_v);
                    let t2 = add2_v(a2, a3, mod2_v);
                    let t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);
                    _mm256_store_si256(blk.add(i) as *mut __m256i, add2_v(t0, t2, mod2_v));
                    _mm256_store_si256(blk.add(i + p) as *mut __m256i, mul_const_lazy_v(add2_v(t1, t3, mod2_v), irot_v, mod_v, inv_v));
                    _mm256_store_si256(blk.add(i + p2) as *mut __m256i, mul_const_lazy_v(sub2_v(t0, t2, mod2_v), irot2_v, mod_v, inv_v));
                    _mm256_store_si256(blk.add(i + p3) as *mut __m256i, mul_const_lazy_v(sub2_v(t1, t3, mod2_v), irot3_v, mod_v, inv_v));
                    i += 8;
                }
                if s + 1 < 4 {
                    irot = reduce((irot as u64) * (NTT.irate3[(!s).trailing_zeros() as usize] as u64));
                }
            }
        }

        // Siste DIT-steg (len == 2) sammenslått med inv_n og reduksjon til [0, MOD)
        let p = 1usize << (h - 2);
        let p2 = p << 1;
        let p3 = p2 + p;
        let inv_n = pow_mod(1u64 << (h - 3), MOD as u64 - 2);
        let inv_n_v = _mm256_set1_epi32(inv_n as i32);

        let mut i = 0;
        while i < p {
            let a0 = _mm256_load_si256(a.add(i) as *const __m256i);
            let a1 = _mm256_load_si256(a.add(i + p) as *const __m256i);
            let a2 = _mm256_load_si256(a.add(i + p2) as *const __m256i);
            let a3 = _mm256_load_si256(a.add(i + p3) as *const __m256i);

            let t0 = add2_v(a0, a1, mod2_v);
            let t1 = sub2_v(a0, a1, mod2_v);
            let t2 = add2_v(a2, a3, mod2_v);
            let t3 = mul_const_lazy_v(sub2_v(a2, a3, mod2_v), iim_v, mod_v, inv_v);

            let mut y0 = mul_const_lazy_v(add2_v(t0, t2, mod2_v), inv_n_v, mod_v, inv_v);
            let mut y1 = mul_const_lazy_v(add2_v(t1, t3, mod2_v), inv_n_v, mod_v, inv_v);
            let mut y2 = mul_const_lazy_v(sub2_v(t0, t2, mod2_v), inv_n_v, mod_v, inv_v);
            let mut y3 = mul_const_lazy_v(sub2_v(t1, t3, mod2_v), inv_n_v, mod_v, inv_v);

            y0 = _mm256_min_epu32(y0, _mm256_sub_epi32(y0, mod_v));
            y1 = _mm256_min_epu32(y1, _mm256_sub_epi32(y1, mod_v));
            y2 = _mm256_min_epu32(y2, _mm256_sub_epi32(y2, mod_v));
            y3 = _mm256_min_epu32(y3, _mm256_sub_epi32(y3, mod_v));

            _mm256_store_si256(a.add(i) as *mut __m256i, y0);
            _mm256_store_si256(a.add(i + p) as *mut __m256i, y1);
            if i + p2 < res_len {
                _mm256_store_si256(a.add(i + p2) as *mut __m256i, y2);
            }
            if i + p3 < res_len {
                _mm256_store_si256(a.add(i + p3) as *mut __m256i, y3);
            }
            i += 8;
        }
    }
}

// Skalar fallback for ikke-AVX2 CPU-er
fn scalar_convolve(fa: &mut [u32], fb: &mut [u32], n: usize, m: usize, h: usize, res_len: usize, same: bool) {
    let size = 1 << h;
    let im = NTT.imag as u64;
    let iim = NTT.iimag as u64;

    let dif_scalar = |arr: &mut [u32]| {
        let mut len = 0;
        while len + 2 <= h {
            let p = 1 << (h - len - 2);
            let p2 = p << 1;
            let p3 = p2 + p;
            let num_blocks = 1 << len;
            let mut rot = to_mont(1);
            for s in 0..num_blocks {
                let r1 = rot as u64;
                let r2 = reduce(r1 * r1) as u64;
                let r3 = reduce(r2 * r1) as u64;
                let blk = &mut arr[(s << (h - len))..((s + 1) << (h - len))];
                for i in 0..p {
                    let a0 = blk[i];
                    let a1 = reduce_lazy((blk[i + p] as u64) * r1);
                    let a2 = reduce_lazy((blk[i + p2] as u64) * r2);
                    let a3 = reduce_lazy((blk[i + p3] as u64) * r3);
                    let t0 = add2(a0, a2);
                    let t1 = sub2(a0, a2);
                    let t2 = add2(a1, a3);
                    let t3 = reduce_lazy((sub2(a1, a3) as u64) * im);
                    blk[i] = add2(t0, t2);
                    blk[i + p] = sub2(t0, t2);
                    blk[i + p2] = add2(t1, t3);
                    blk[i + p3] = sub2(t1, t3);
                }
                if s + 1 < num_blocks {
                    rot = reduce(r1 * (NTT.rate3[(!s).trailing_zeros() as usize] as u64));
                }
            }
            len += 2;
        }
        if len < h {
            let num_blocks = 1 << len;
            let mut rot = to_mont(1);
            for s in 0..num_blocks {
                let a0 = arr[2 * s];
                let a1 = reduce_lazy((arr[2 * s + 1] as u64) * (rot as u64));
                arr[2 * s] = add2(a0, a1);
                arr[2 * s + 1] = sub2(a0, a1);
                if s + 1 < num_blocks {
                    rot = reduce((rot as u64) * (NTT.rate2[(!s).trailing_zeros() as usize] as u64));
                }
            }
        }
    };

    fa[n..size].fill(0);
    dif_scalar(&mut fa[..size]);
    if same {
        for x in fa[..size].iter_mut() {
            *x = reduce_lazy((*x as u64) * (*x as u64));
        }
    } else {
        fb[m..size].fill(0);
        dif_scalar(&mut fb[..size]);
        for (x, &y) in fa[..size].iter_mut().zip(fb[..size].iter()) {
            *x = reduce_lazy((*x as u64) * (y as u64));
        }
    }

    let mut len = h;
    if (len & 1) != 0 {
        let num_blocks = 1 << (len - 1);
        let mut irot = to_mont(1);
        for s in 0..num_blocks {
            let a0 = fa[2 * s];
            let a1 = fa[2 * s + 1];
            fa[2 * s] = add2(a0, a1);
            fa[2 * s + 1] = reduce_lazy((sub2(a0, a1) as u64) * (irot as u64));
            if s + 1 < num_blocks {
                irot = reduce((irot as u64) * (NTT.irate2[(!s).trailing_zeros() as usize] as u64));
            }
        }
        len -= 1;
    }
    while len >= 2 {
        let p = 1 << (h - len);
        let p2 = p << 1;
        let p3 = p2 + p;
        let num_blocks = 1 << (len - 2);
        let mut irot = to_mont(1);
        for s in 0..num_blocks {
            let r1 = irot as u64;
            let r2 = reduce(r1 * r1) as u64;
            let r3 = reduce(r2 * r1) as u64;
            let blk = &mut fa[(s << (h - len + 2))..((s + 1) << (h - len + 2))];
            for i in 0..p {
                let a0 = blk[i];
                let a1 = blk[i + p];
                let a2 = blk[i + p2];
                let a3 = blk[i + p3];
                let t0 = add2(a0, a1);
                let t1 = sub2(a0, a1);
                let t2 = add2(a2, a3);
                let t3 = reduce_lazy((sub2(a2, a3) as u64) * iim);
                blk[i] = add2(t0, t2);
                blk[i + p] = reduce_lazy((add2(t1, t3) as u64) * r1);
                blk[i + p2] = reduce_lazy((sub2(t0, t2) as u64) * r2);
                blk[i + p3] = reduce_lazy((sub2(t1, t3) as u64) * r3);
            }
            if s + 1 < num_blocks {
                irot = reduce(r1 * (NTT.irate3[(!s).trailing_zeros() as usize] as u64));
            }
        }
        len -= 2;
    }

    let inv_n = pow_mod(size as u64, MOD as u64 - 2) as u64;
    for x in fa[..res_len].iter_mut() {
        *x = reduce((*x as u64) * inv_n);
    }
}

// Pekerbasert 4-sifret utskrift uten bounds-checks
#[inline(always)]
unsafe fn write_u32_ptr(mut dst: *mut u8, x: u32) -> *mut u8 {
    let x = x as usize;
    let d4 = DIGITS4.as_ptr();
    if x < 10_000 {
        let off = x * 4;
        if x >= 1000 {
            ptr::copy_nonoverlapping(d4.add(off), dst, 4);
            dst = dst.add(4);
        } else if x >= 100 {
            ptr::copy_nonoverlapping(d4.add(off + 1), dst, 3);
            dst = dst.add(3);
        } else if x >= 10 {
            ptr::copy_nonoverlapping(d4.add(off + 2), dst, 2);
            dst = dst.add(2);
        } else {
            *dst = b'0' + x as u8;
            dst = dst.add(1);
        }
    } else if x < 100_000_000 {
        let hi = x / 10_000;
        let lo = x % 10_000;
        let hi_off = hi * 4;
        if hi >= 1000 {
            ptr::copy_nonoverlapping(d4.add(hi_off), dst, 4);
            dst = dst.add(4);
        } else if hi >= 100 {
            ptr::copy_nonoverlapping(d4.add(hi_off + 1), dst, 3);
            dst = dst.add(3);
        } else if hi >= 10 {
            ptr::copy_nonoverlapping(d4.add(hi_off + 2), dst, 2);
            dst = dst.add(2);
        } else {
            *dst = b'0' + hi as u8;
            dst = dst.add(1);
        }
        ptr::copy_nonoverlapping(d4.add(lo * 4), dst, 4);
        dst = dst.add(4);
    } else {
        let hi = x / 100_000_000;
        let rem = x % 100_000_000;
        *dst = b'0' + hi as u8;
        ptr::copy_nonoverlapping(d4.add((rem / 10_000) * 4), dst.add(1), 4);
        ptr::copy_nonoverlapping(d4.add((rem % 10_000) * 4), dst.add(5), 4);
        dst = dst.add(9);
    }
    dst
}

fn main() {
    let mut raw = Vec::with_capacity(1 << 21);
    io::stdin().read_to_end(&mut raw).unwrap();
    let len = raw.len();
    let base_ptr = raw.as_ptr();
    let mut pos = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) { 3 } else { 0 };

    // SWAR 8-sifret parser uten bounds-checks i hurtigbanen
    let mut next_u32 = || -> u32 {
        unsafe {
            while pos < len && *base_ptr.add(pos) <= b' ' {
                pos += 1;
            }
            if pos >= len {
                return 0;
            }
            if pos + 8 <= len {
                let chunk = ptr::read_unaligned(base_ptr.add(pos) as *const u64).to_le();
                let diff = chunk.wrapping_sub(0x3030303030303030);
                if ((diff | 0x3939393939393939u64.wrapping_sub(chunk)) & 0x8080808080808080) == 0 {
                    pos += 8;
                    let d1 = (diff.wrapping_mul(10).wrapping_add(diff >> 8)) & 0x00FF00FF00FF00FF;
                    let d2 = (d1.wrapping_mul(100).wrapping_add(d1 >> 16)) & 0x0000FFFF0000FFFF;
                    let mut val = (d2.wrapping_mul(10_000).wrapping_add(d2 >> 32)) & 0xFFFFFFFF;
                    while pos < len {
                        let d = (*base_ptr.add(pos)).wrapping_sub(b'0');
                        if d > 9 {
                            break;
                        }
                        val = val * 10 + d as u64;
                        if val >= (1u64 << 60) {
                            val %= MOD as u64;
                        }
                        pos += 1;
                    }
                    return if val >= MOD as u64 { (val % MOD as u64) as u32 } else { val as u32 };
                }
            }
            let mut val = 0u64;
            while pos < len {
                let d = (*base_ptr.add(pos)).wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                val = val * 10 + d as u64;
                pos += 1;
            }
            if val >= MOD as u64 { (val % MOD as u64) as u32 } else { val as u32 }
        }
    };

    let n = next_u32() as usize;
    let m = next_u32() as usize;
    if n == 0 || m == 0 {
        return;
    }

    let res_len = n + m - 1;
    let mut out = Vec::with_capacity(res_len * 10 + 4);

    unsafe {
        let fa = FA.0.as_mut_ptr();
        let fb = FB.0.as_mut_ptr();

        if n.min(m) <= 32 {
            for i in 0..n {
                *fa.add(i) = next_u32();
            }
            for j in 0..m {
                *fb.add(j) = next_u32();
            }
            let mut acc = vec![0u128; res_len];
            if n <= m {
                for i in 0..n {
                    let ai = *fa.add(i) as u64;
                    if ai != 0 {
                        for j in 0..m {
                            *acc.get_unchecked_mut(i + j) += (ai * (*fb.add(j) as u64)) as u128;
                        }
                    }
                }
            } else {
                for j in 0..m {
                    let bj = *fb.add(j) as u64;
                    if bj != 0 {
                        for i in 0..n {
                            *acc.get_unchecked_mut(i + j) += (bj * (*fa.add(i) as u64)) as u128;
                        }
                    }
                }
            }
            let mut dst = out.as_mut_ptr();
            for (i, &v) in acc.iter().enumerate() {
                if i > 0 {
                    *dst = b' ';
                    dst = dst.add(1);
                }
                dst = write_u32_ptr(dst, (v % MOD as u128) as u32);
            }
            *dst = b'\n';
            dst = dst.add(1);
            out.set_len(dst.offset_from(out.as_ptr()) as usize);
            io::stdout().write_all(&out).unwrap();
            return;
        }

        let h = (res_len - 1).next_power_of_two().trailing_zeros() as usize;
        for i in 0..n {
            *fa.add(i) = to_mont(next_u32() as u64);
        }
        for i in 0..m {
            *fb.add(i) = to_mont(next_u32() as u64);
        }

        let same = n == m && std::slice::from_raw_parts(fa, n) == std::slice::from_raw_parts(fb, m);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            avx2_ntt::dif_to_base8(fa, n, h);
            if !same {
                avx2_ntt::dif_to_base8(fb, m, h);
            }
            avx2_ntt::base8_conv(fa, fb, h, same);
            avx2_ntt::dit_from_base8(fa, h, res_len);
        } else {
            scalar_convolve(&mut FA.0, &mut FB.0, n, m, h, res_len, same);
        }

        #[cfg(not(target_arch = "x86_64"))]
        scalar_convolve(&mut FA.0, &mut FB.0, n, m, h, res_len, same);

        let mut dst = out.as_mut_ptr();
        for i in 0..res_len {
            if i > 0 {
                *dst = b' ';
                dst = dst.add(1);
            }
            dst = write_u32_ptr(dst, *fa.add(i));
        }
        *dst = b'\n';
        dst = dst.add(1);
        out.set_len(dst.offset_from(out.as_ptr()) as usize);
        io::stdout().write_all(&out).unwrap();
    }
}
