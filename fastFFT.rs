use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::f64::consts::PI;
use std::io::{self, Read, StdinLock, StdoutLock, Write};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;

const BUF_SIZE: usize = 1 << 18;

struct FastInput {
    stdin: StdinLock<'static>,
    buf: Box<[u8; BUF_SIZE]>,
    idx: usize,
    size: usize,
}

impl FastInput {
    fn new() -> Self {
        Self {
            stdin: io::stdin().lock(),
            buf: Box::new([0u8; BUF_SIZE]),
            idx: 0,
            size: 0,
        }
    }

    #[inline(always)]
    fn next_byte(&mut self) -> u8 {
        if self.idx >= self.size {
            self.size = self.stdin.read(&mut self.buf[..]).unwrap_or(0);
            self.idx = 0;
            if self.size == 0 {
                return 0;
            }
        }
        let b = self.buf[self.idx];
        self.idx += 1;
        b
    }

    #[inline(always)]
    fn read_int(&mut self) -> Option<i32> {
        let mut c = self.next_byte();
        while c != 0 && c <= b' ' {
            c = self.next_byte();
        }
        if c == 0 {
            return None;
        }
        let mut neg = false;
        if c == b'-' {
            neg = true;
            c = self.next_byte();
        }
        let mut val: u32 = 0;
        while c.is_ascii_digit() {
            val = val.wrapping_mul(10).wrapping_add((c - b'0') as u32);
            c = self.next_byte();
        }
        Some(if neg { 0u32.wrapping_sub(val) as i32 } else { val as i32 })
    }
}

const DIGITS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

struct FastOutput {
    stdout: StdoutLock<'static>,
    buf: Box<[u8; BUF_SIZE]>,
    idx: usize,
}

impl FastOutput {
    fn new() -> Self {
        Self {
            stdout: io::stdout().lock(),
            buf: Box::new([0u8; BUF_SIZE]),
            idx: 0,
        }
    }

    #[inline(always)]
    fn flush(&mut self) {
        if self.idx > 0 {
            let _ = self.stdout.write_all(&self.buf[..self.idx]);
            self.idx = 0;
        }
    }

    #[inline(always)]
    fn write_byte(&mut self, c: u8) {
        if self.idx == BUF_SIZE {
            self.flush();
        }
        self.buf[self.idx] = c;
        self.idx += 1;
    }

    #[inline(always)]
    fn write_i64(&mut self, x: i64) {
        if self.idx + 24 >= BUF_SIZE {
            self.flush();
        }
        if x == 0 {
            self.buf[self.idx] = b'0';
            self.idx += 1;
            return;
        }
        let mut u: u64 = if x < 0 {
            self.buf[self.idx] = b'-';
            self.idx += 1;
            0u64.wrapping_sub(x as u64)
        } else {
            x as u64
        };
        let mut tmp = [0u8; 24];
        let mut len = 0usize;
        while u >= 100 {
            let q = (u % 100) as usize;
            u /= 100;
            tmp[len] = DIGITS[q * 2 + 1];
            tmp[len + 1] = DIGITS[q * 2];
            len += 2;
        }
        if u >= 10 {
            let q = u as usize;
            tmp[len] = DIGITS[q * 2 + 1];
            tmp[len + 1] = DIGITS[q * 2];
            len += 2;
        } else {
            tmp[len] = b'0' + (u as u8);
            len += 1;
        }
        while len > 0 {
            len -= 1;
            self.buf[self.idx] = tmp[len];
            self.idx += 1;
        }
    }
}

impl Drop for FastOutput {
    fn drop(&mut self) {
        self.flush();
    }
}

/// 32-byte-justert buffer for optimal AVX2-autovektorisering
struct AlignedBuf {
    ptr: NonNull<f64>,
    len: usize,
    layout: Layout,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        assert!(len > 0);
        let size = len.checked_mul(std::mem::size_of::<f64>()).unwrap();
        let layout = Layout::from_size_align(size, 32).unwrap();
        let raw = unsafe { alloc_zeroed(layout) as *mut f64 };
        let ptr = NonNull::new(raw).unwrap_or_else(|| handle_alloc_error(layout));
        Self { ptr, len, layout }
    }
}

impl Deref for AlignedBuf {
    type Target = [f64];
    #[inline(always)]
    fn deref(&self) -> &[f64] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [f64] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) };
    }
}

#[inline(always)]
fn fft_dif_stage(ar: &mut [f64], ai: &mut [f64], w_r: &[f64], w_i: &[f64], len: usize, m: usize) {
    let step = m << 2;
    let wr = &w_r[..m];
    let wi = &w_i[..m];

    for (chunk_r, chunk_i) in ar[..len]
        .chunks_exact_mut(step)
        .zip(ai[..len].chunks_exact_mut(step))
    {
        let (a0r, rest_r) = chunk_r.split_at_mut(m);
        let (a1r, rest_r) = rest_r.split_at_mut(m);
        let (a2r, a3r) = rest_r.split_at_mut(m);

        let (a0i, rest_i) = chunk_i.split_at_mut(m);
        let (a1i, rest_i) = rest_i.split_at_mut(m);
        let (a2i, a3i) = rest_i.split_at_mut(m);

        for j in 0..m {
            let (x0r, x0i) = (a0r[j], a0i[j]);
            let (x1r, x1i) = (a1r[j], a1i[j]);
            let (x2r, x2i) = (a2r[j], a2i[j]);
            let (x3r, x3i) = (a3r[j], a3i[j]);

            let (t0r, t0i) = (x0r + x2r, x0i + x2i);
            let (t1r, t1i) = (x0r - x2r, x0i - x2i);
            let (t2r, t2i) = (x1r + x3r, x1i + x3i);
            let (t3r, t3i) = (x1r - x3r, x1i - x3i);

            // Utdata i rekkefølge k = 0, 2, 1, 3 -> eksakt Radix-2 bit-reversert orden
            let (y0r, y0i) = (t0r + t2r, t0i + t2i);
            let (y1r, y1i) = (t0r - t2r, t0i - t2i);
            let (y2r, y2i) = (t1r + t3i, t1i - t3r);
            let (y3r, y3i) = (t1r - t3i, t1i + t3r);

            let (w1r, w1i) = (wr[j], wi[j]);
            let w2r = w1r * w1r - w1i * w1i;
            let w2i = (w1r + w1r) * w1i;
            let w3r = w2r * w1r - w2i * w1i;
            let w3i = w2r * w1i + w2i * w1r;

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

#[inline(always)]
fn fft_idit_stage(ar: &mut [f64], ai: &mut [f64], w_r: &[f64], w_i: &[f64], len: usize, m: usize) {
    let step = m << 2;
    let wr = &w_r[..m];
    let wi = &w_i[..m];

    for (chunk_r, chunk_i) in ar[..len]
        .chunks_exact_mut(step)
        .zip(ai[..len].chunks_exact_mut(step))
    {
        let (a0r, rest_r) = chunk_r.split_at_mut(m);
        let (a1r, rest_r) = rest_r.split_at_mut(m);
        let (a2r, a3r) = rest_r.split_at_mut(m);

        let (a0i, rest_i) = chunk_i.split_at_mut(m);
        let (a1i, rest_i) = rest_i.split_at_mut(m);
        let (a2i, a3i) = rest_i.split_at_mut(m);

        for j in 0..m {
            let (w1r, w1i) = (wr[j], wi[j]);
            let w2r = w1r * w1r - w1i * w1i;
            let w2i = (w1r + w1r) * w1i;
            let w3r = w2r * w1r - w2i * w1i;
            let w3i = w2r * w1i + w2i * w1r;

            let (c0r, c0i) = (a0r[j], a0i[j]);
            let (z1r, z1i) = (a1r[j], a1i[j]);
            let (z2r, z2i) = (a2r[j], a2i[j]);
            let (z3r, z3i) = (a3r[j], a3i[j]);

            let c2r = z1r * w2r + z1i * w2i;
            let c2i = z1i * w2r - z1r * w2i;
            let c1r = z2r * w1r + z2i * w1i;
            let c1i = z2i * w1r - z2r * w1i;
            let c3r = z3r * w3r + z3i * w3i;
            let c3i = z3i * w3r - z3r * w3i;

            let (s0r, s0i) = (c0r + c2r, c0i + c2i);
            let (s1r, s1i) = (c0r - c2r, c0i - c2i);
            let (s2r, s2i) = (c1r + c3r, c1i + c3i);
            let (s3r, s3i) = (c1r - c3r, c1i - c3i);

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

#[inline(always)]
fn fft_dif_radix4_leaf(ar: &mut [f64], ai: &mut [f64], len: usize) {
    for (cr, ci) in ar[..len]
        .chunks_exact_mut(4)
        .zip(ai[..len].chunks_exact_mut(4))
    {
        let (x0r, x1r, x2r, x3r) = (cr[0], cr[1], cr[2], cr[3]);
        let (x0i, x1i, x2i, x3i) = (ci[0], ci[1], ci[2], ci[3]);
        let (t0r, t0i) = (x0r + x2r, x0i + x2i);
        let (t1r, t1i) = (x0r - x2r, x0i - x2i);
        let (t2r, t2i) = (x1r + x3r, x1i + x3i);
        let (t3r, t3i) = (x1r - x3r, x1i - x3i);
        cr[0] = t0r + t2r;
        ci[0] = t0i + t2i;
        cr[1] = t0r - t2r;
        ci[1] = t0i - t2i;
        cr[2] = t1r + t3i;
        ci[2] = t1i - t3r;
        cr[3] = t1r - t3i;
        ci[3] = t1i + t3r;
    }
}

#[inline(always)]
fn fft_idit_radix4_leaf(ar: &mut [f64], ai: &mut [f64], len: usize) {
    for (cr, ci) in ar[..len]
        .chunks_exact_mut(4)
        .zip(ai[..len].chunks_exact_mut(4))
    {
        let (c0r, c2r, c1r, c3r) = (cr[0], cr[1], cr[2], cr[3]);
        let (c0i, c2i, c1i, c3i) = (ci[0], ci[1], ci[2], ci[3]);
        let (s0r, s0i) = (c0r + c2r, c0i + c2i);
        let (s1r, s1i) = (c0r - c2r, c0i - c2i);
        let (s2r, s2i) = (c1r + c3r, c1i + c3i);
        let (s3r, s3i) = (c1r - c3r, c1i - c3i);
        cr[0] = s0r + s2r;
        ci[0] = s0i + s2i;
        cr[1] = s1r - s3i;
        ci[1] = s1i + s3r;
        cr[2] = s0r - s2r;
        ci[2] = s0i - s2i;
        cr[3] = s1r + s3i;
        ci[3] = s1i - s3r;
    }
}

#[inline(always)]
fn fft_radix2_leaf(ar: &mut [f64], ai: &mut [f64], len: usize) {
    for (cr, ci) in ar[..len]
        .chunks_exact_mut(2)
        .zip(ai[..len].chunks_exact_mut(2))
    {
        let (ur, vr) = (cr[0], cr[1]);
        let (ui, vi) = (ci[0], ci[1]);
        cr[0] = ur + vr;
        ci[0] = ui + vi;
        cr[1] = ur - vr;
        ci[1] = ui - vi;
    }
}

/// Radix-4 DIF med L1-cache-blokking
fn fft_dif(ar: &mut [f64], ai: &mut [f64], wr: &[f64], wi: &[f64], n: usize) {
    let mut m = n >> 2;
    while m >= 512 {
        fft_dif_stage(ar, ai, &wr[m..], &wi[m..], n, m);
        m >>= 2;
    }
    let blk = if m > 0 { m << 2 } else { n };
    let odd = (n.trailing_zeros() & 1) != 0;
    for (br, bi) in ar[..n].chunks_exact_mut(blk).zip(ai[..n].chunks_exact_mut(blk)) {
        let mut cm = m;
        while cm >= 2 {
            fft_dif_stage(br, bi, &wr[cm..], &wi[cm..], blk, cm);
            cm >>= 2;
        }
        if odd {
            fft_radix2_leaf(br, bi, blk);
        } else {
            fft_dif_radix4_leaf(br, bi, blk);
        }
    }
}

/// Radix-4 DIT (eksakt konjugert transponert av DIF) med L1-cache-blokking
fn fft_idit(ar: &mut [f64], ai: &mut [f64], wr: &[f64], wi: &[f64], n: usize) {
    let mut m_outer = n >> 2;
    while m_outer >= 512 {
        m_outer >>= 2;
    }
    let blk = if m_outer > 0 { m_outer << 2 } else { n };
    let odd = (n.trailing_zeros() & 1) != 0;

    for (br, bi) in ar[..n].chunks_exact_mut(blk).zip(ai[..n].chunks_exact_mut(blk)) {
        let mut cm;
        if odd {
            fft_radix2_leaf(br, bi, blk);
            cm = 2;
        } else {
            fft_idit_radix4_leaf(br, bi, blk);
            cm = 4;
        }
        while cm < blk {
            fft_idit_stage(br, bi, &wr[cm..], &wi[cm..], blk, cm);
            cm <<= 2;
        }
    }
    let mut m = blk;
    while m < n {
        fft_idit_stage(ar, ai, &wr[m..], &wi[m..], n, m);
        m <<= 2;
    }
}

#[inline(always)]
fn combine_pair(
    ar: &mut [f64],
    ai: &mut [f64],
    br: &[f64],
    bi: &[f64],
    i: usize,
    j: usize,
    wr: f64,
    wi: f64,
) {
    let (a_ir, a_ii, a_jr, a_ji) = (ar[i], ai[i], ar[j], ai[j]);
    let (p_ar, p_ai) = (a_ir + a_jr, a_ii - a_ji);
    let (q_ar, q_ai) = (a_ir - a_jr, a_ii + a_ji);
    let t_ar = wr * q_ai + wi * q_ar;
    let t_ai = wi * q_ai - wr * q_ar;
    let (a1r, a1i) = (p_ar + t_ar, p_ai + t_ai);
    let (a2r, a2i) = (p_ar - t_ar, p_ai - t_ai);

    let (b_ir, b_ii, b_jr, b_ji) = (br[i], bi[i], br[j], bi[j]);
    let (p_br, p_bi) = (b_ir + b_jr, b_ii - b_ji);
    let (q_br, q_bi) = (b_ir - b_jr, b_ii + b_ji);
    let t_br = wr * q_bi + wi * q_br;
    let t_bi = wi * q_bi - wr * q_br;
    let (b1r, b1i) = (p_br + t_br, p_bi + t_bi);
    let (b2r, b2i) = (p_br - t_br, p_bi - t_bi);

    let (c1r, c1i) = (a1r * b1r - a1i * b1i, a1r * b1i + a1i * b1r);
    let (c2r, c2i) = (a2r * b2r - a2i * b2i, a2r * b2i + a2i * b2r);

    let (er, ei) = (c1r + c2r, c1i + c2i);
    let (dr, di) = (c1r - c2r, c1i - c2i);
    let or = wi * dr - wr * di;
    let oi = wr * dr + wi * di;

    ar[i] = er + or;
    ai[i] = ei + oi;
    ar[j] = er - or;
    ai[j] = oi - ei;
}

#[inline(always)]
fn get_coeff(ar: &[f64], ai: &[f64], i: usize, scale: f64) -> i64 {
    let v = (if (i & 1) != 0 { ai[i >> 1] } else { ar[i >> 1] }) * scale;
    (v + if v >= 0.0 { 0.5 } else { -0.5 }) as i64
}

fn solve() {
    let mut input = FastInput::new();
    let mut out = FastOutput::new();

    let (Some(n_i32), Some(m_i32)) = (input.read_int(), input.read_int()) else {
        return;
    };
    let n = n_i32 as usize;
    let m = m_i32 as usize;

    let need_isize = (n_i32 as isize) + (m_i32 as isize) - 1;
    if need_isize <= 0 {
        return;
    }
    let need = need_isize as usize;

    // Direkte eksakt multiplikasjon for små/skjeve polynomer (raskere enn FFT)
    if need <= 128 || n.min(m) <= 32 {
        let mut a = vec![0i32; n];
        let mut b = vec![0i32; m];
        for x in &mut a {
            *x = input.read_int().unwrap_or(0);
        }
        for x in &mut b {
            *x = input.read_int().unwrap_or(0);
        }

        let mut c = vec![0i64; need];
        if n <= m {
            for (i, &ai_val) in a.iter().enumerate() {
                let ai_ll = ai_val as i64;
                if ai_ll == 0 {
                    continue;
                }
                for (j, &bj_val) in b.iter().enumerate() {
                    c[i + j] += ai_ll * (bj_val as i64);
                }
            }
        } else {
            for (j, &bj_val) in b.iter().enumerate() {
                let bj_ll = bj_val as i64;
                if bj_ll == 0 {
                    continue;
                }
                for (i, &ai_val) in a.iter().enumerate() {
                    c[i + j] += (ai_val as i64) * bj_ll;
                }
            }
        }

        let mut last = need - 1;
        while last > 0 && c[last] == 0 {
            last -= 1;
        }
        for (i, &val) in c[..=last].iter().enumerate() {
            if i > 0 {
                out.write_byte(b' ');
            }
            out.write_i64(val);
        }
        out.write_byte(b'\n');
        return;
    }

    let sz = 1usize << (usize::BITS - (need - 1).leading_zeros());
    let big_m = sz >> 1; // Halv FFT-størrelse (alltid >= 128)

    let mut ar = AlignedBuf::new(big_m);
    let mut ai = AlignedBuf::new(big_m);
    let mut br = AlignedBuf::new(big_m);
    let mut bi = AlignedBuf::new(big_m);

    // Les partalls- og oddetallskoeffisienter direkte inn
    let n_pairs = n >> 1;
    for i in 0..n_pairs {
        ar[i] = input.read_int().unwrap_or(0) as f64;
        ai[i] = input.read_int().unwrap_or(0) as f64;
    }
    if (n & 1) != 0 {
        ar[n_pairs] = input.read_int().unwrap_or(0) as f64;
    }

    let m_pairs = m >> 1;
    for i in 0..m_pairs {
        br[i] = input.read_int().unwrap_or(0) as f64;
        bi[i] = input.read_int().unwrap_or(0) as f64;
    }
    if (m & 1) != 0 {
        br[m_pairs] = input.read_int().unwrap_or(0) as f64;
    }

    // Forhåndsberegn Radix-4-røtter (kun w1 lagres, w2 og w3 beregnes i registre)
    let half_m = big_m >> 1;
    let mut wr = AlignedBuf::new(half_m);
    let mut wi = AlignedBuf::new(half_m);
    {
        let m_max = big_m >> 2;
        {
            let w_r = &mut wr[m_max..m_max * 2];
            let w_i = &mut wi[m_max..m_max * 2];
            w_r[0] = 1.0;
            w_i[0] = 0.0;
            let mut len = 1usize;
            while len < m_max {
                let ang = -0.5 * PI * (len as f64) / (m_max as f64);
                let (xi, xr) = ang.sin_cos();
                for j in 0..len {
                    let (pr, pi) = (w_r[j], w_i[j]);
                    w_r[len + j] = pr * xr - pi * xi;
                    w_i[len + j] = pr * xi + pi * xr;
                }
                len <<= 1;
            }
        }
        let mut step_m = m_max >> 2;
        while step_m >= 2 {
            let (low_r, high_r) = wr.split_at_mut(step_m << 2);
            let (low_i, high_i) = wi.split_at_mut(step_m << 2);
            let cur_r = &mut low_r[step_m..step_m * 2];
            let cur_i = &mut low_i[step_m..step_m * 2];
            for j in 0..step_m {
                cur_r[j] = high_r[j << 2];
                cur_i[j] = high_i[j << 2];
            }
            step_m >>= 2;
        }
    }

    // To halvstore forover-FFT-er
    fft_dif(&mut ar, &mut ai, &wr, &wi, big_m);
    fft_dif(&mut br, &mut bi, &wr, &wi, big_m);

    // Real-to-Complex utpakking, punktvis multiplikasjon og innpakking direkte på bit-reversert orden
    {
        // k = 0 (indeks 0)
        let (a0, a1) = (ar[0] + ai[0], ar[0] - ai[0]);
        let (b0, b1) = (br[0] + bi[0], br[0] - bi[0]);
        let (c0, c1) = (a0 * b0, a1 * b1);
        ar[0] = 4.0 * (c0 + c1);
        ai[0] = 4.0 * (c0 - c1);

        // k = M/2 (indeks 1)
        let (u1r, u1i) = (ar[1], ai[1]);
        let (v1r, v1i) = (br[1], bi[1]);
        ar[1] = 8.0 * (u1r * v1r - u1i * v1i);
        ai[1] = 8.0 * (u1r * v1i + u1i * v1r);

        // Bit-reverserte røtter for utpakking (størrelse M/2)
        let mut r2cr = AlignedBuf::new(half_m);
        let mut r2ci = AlignedBuf::new(half_m);
        r2cr[0] = 1.0;
        r2ci[0] = 0.0;
        let mut b = 1usize;
        while b < half_m {
            let ang = -0.5 * PI / (b as f64);
            let (xi, xr) = ang.sin_cos();
            for t in 0..b {
                let (pr, pi) = (r2cr[t], r2ci[t]);
                r2cr[b + t] = pr * xr - pi * xi;
                r2ci[b + t] = pr * xi + pi * xr;
            }
            b <<= 1;
        }

        let mut b = 2usize;
        while b < half_m {
            let half_b = b >> 1;
            let end_idx = (b << 1) - 1;
            for t in 0..half_b {
                let i = b + t;
                combine_pair(&mut ar, &mut ai, &br, &bi, i, end_idx - t, r2cr[i], r2ci[i]);
            }
            b <<= 1;
        }

        // Siste blokk b = M/2: beregner røtter på direkten uten ekstra tabellplass
        let ang = -PI / (big_m as f64);
        let (dxi, dxr) = ang.sin_cos();
        let quarter_m = half_m >> 1;
        for t in 0..quarter_m {
            let (pr, pi) = (r2cr[t], r2ci[t]);
            let cur_r = pr * dxr - pi * dxi;
            let cur_i = pr * dxi + pi * dxr;
            combine_pair(
                &mut ar,
                &mut ai,
                &br,
                &bi,
                half_m + t,
                big_m - 1 - t,
                cur_r,
                cur_i,
            );
        }
    }

    // Én halvstor invers FFT
    fft_idit(&mut ar, &mut ai, &wr, &wi, big_m);

    let scale = 0.125 / (big_m as f64);
    let mut last = need - 1;
    while last > 0 && get_coeff(&ar, &ai, last, scale) == 0 {
        last -= 1;
    }

    for i in 0..=last {
        if i > 0 {
            out.write_byte(b' ');
        }
        out.write_i64(get_coeff(&ar, &ai, i, scale));
    }
    out.write_byte(b'\n');
}

fn main() {
    solve();
}
