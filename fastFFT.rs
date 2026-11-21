use std::f64::consts::PI;
use std::io::{self, Read, Write};

const BUF_SIZE: usize = 1 << 16;

struct FastInput<R: Read> {
    reader: R,
    buf: [u8; BUF_SIZE],
    idx: usize,
    size: usize,
}

impl<R: Read> FastInput<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            buf: [0; BUF_SIZE],
            idx: 0,
            size: 0,
        }
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        if self.idx >= self.size {
            self.size = self.reader.read(&mut self.buf).unwrap_or(0);
            self.idx = 0;
            if self.size == 0 {
                return None;
            }
        }
        let b = self.buf[self.idx];
        self.idx += 1;
        Some(b)
    }

    #[inline]
    fn next_i32(&mut self) -> Option<i32> {
        let mut b = self.next_byte()?;
        while b <= b' ' {
            b = self.next_byte()?;
        }
        let mut neg = false;
        if b == b'-' {
            neg = true;
            b = self.next_byte()?;
        }
        let mut val: u32 = 0;
        while b.is_ascii_digit() {
            val = val * 10 + (b - b'0') as u32;
            match self.next_byte() {
                Some(next) => b = next,
                None => break,
            }
        }
        Some(if neg {
            0u32.wrapping_sub(val) as i32
        } else {
            val as i32
        })
    }
}

struct FastOutput<W: Write> {
    writer: W,
    buf: [u8; BUF_SIZE],
    idx: usize,
}

impl<W: Write> FastOutput<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            buf: [0; BUF_SIZE],
            idx: 0,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.idx > 0 {
            let _ = self.writer.write_all(&self.buf[..self.idx]);
            self.idx = 0;
        }
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        if self.idx == BUF_SIZE {
            self.flush();
        }
        self.buf[self.idx] = b;
        self.idx += 1;
    }

    #[inline]
    fn write_i64(&mut self, x: i64) {
        if self.idx + 24 >= BUF_SIZE {
            self.flush();
        }
        if x == 0 {
            self.buf[self.idx] = b'0';
            self.idx += 1;
            return;
        }
        let mut u = if x < 0 {
            self.buf[self.idx] = b'-';
            self.idx += 1;
            0u64.wrapping_sub(x as u64)
        } else {
            x as u64
        };
        let mut tmp = [0u8; 24];
        let mut len = 0;
        while u > 0 {
            tmp[len] = b'0' + (u % 10) as u8;
            u /= 10;
            len += 1;
        }
        while len > 0 {
            len -= 1;
            self.buf[self.idx] = tmp[len];
            self.idx += 1;
        }
    }
}

impl<W: Write> Drop for FastOutput<W> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Forover FFT (DIF): produserer resultat i bit-reversert rekkefølge
fn fft_dif(ar: &mut [f64], ai: &mut [f64], wr: &[f64], wi: &[f64], n: usize) {
    let mut half = n >> 1;
    while half > 1 {
        let step = half << 1;
        let w_r = &wr[half..step];
        let w_i = &wi[half..step];
        for (chunk_r, chunk_i) in ar.chunks_exact_mut(step).zip(ai.chunks_exact_mut(step)) {
            let (a0r, a1r) = chunk_r.split_at_mut(half);
            let (a0i, a1i) = chunk_i.split_at_mut(half);
            for j in 0..half {
                let ur = a0r[j];
                let ui = a0i[j];
                let vr = a1r[j];
                let vi = a1i[j];
                let dr = ur - vr;
                let di = ui - vi;
                a0r[j] = ur + vr;
                a0i[j] = ui + vi;
                a1r[j] = dr * w_r[j] - di * w_i[j];
                a1i[j] = dr * w_i[j] + di * w_r[j];
            }
        }
        half >>= 1;
    }

    if n >= 2 {
        for (chunk_r, chunk_i) in ar.chunks_exact_mut(2).zip(ai.chunks_exact_mut(2)) {
            let ur = chunk_r[0];
            let ui = chunk_i[0];
            let vr = chunk_r[1];
            let vi = chunk_i[1];
            chunk_r[0] = ur + vr;
            chunk_i[0] = ui + vi;
            chunk_r[1] = ur - vr;
            chunk_i[1] = ui - vi;
        }
    }
}

/// Invers FFT (DIT): tar bit-reversert input og gir naturlig rekkefølge
fn fft_idit(ar: &mut [f64], ai: &mut [f64], wr: &[f64], wi: &[f64], n: usize) {
    if n >= 2 {
        for (chunk_r, chunk_i) in ar.chunks_exact_mut(2).zip(ai.chunks_exact_mut(2)) {
            let ur = chunk_r[0];
            let ui = chunk_i[0];
            let vr = chunk_r[1];
            let vi = chunk_i[1];
            chunk_r[0] = ur + vr;
            chunk_i[0] = ui + vi;
            chunk_r[1] = ur - vr;
            chunk_i[1] = ui - vi;
        }
    }

    let mut half = 2;
    while half < n {
        let step = half << 1;
        let w_r = &wr[half..step];
        let w_i = &wi[half..step];
        for (chunk_r, chunk_i) in ar.chunks_exact_mut(step).zip(ai.chunks_exact_mut(step)) {
            let (a0r, a1r) = chunk_r.split_at_mut(half);
            let (a0i, a1i) = chunk_i.split_at_mut(half);
            for j in 0..half {
                let ur = a0r[j];
                let ui = a0i[j];
                let vr = a1r[j];
                let vi = a1i[j];
                let tr = vr * w_r[j] + vi * w_i[j];
                let ti = vi * w_r[j] - vr * w_i[j];
                a0r[j] = ur + tr;
                a0i[j] = ui + ti;
                a1r[j] = ur - tr;
                a1i[j] = ui - ti;
            }
        }
        half <<= 1;
    }
}

#[inline]
fn get_coeff(ai: &[f64], i: usize, scale: f64) -> i64 {
    (ai[i] * scale).round() as i64
}

fn solve() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = FastInput::new(stdin.lock());
    let mut output = FastOutput::new(stdout.lock());

    let (n, m) = match (input.next_i32(), input.next_i32()) {
        (Some(n), Some(m)) if n > 0 && m > 0 => (n as usize, m as usize),
        _ => return,
    };

    let need = n + m - 1;
    let sz = need.next_power_of_two();

    // Én samlet allokering delt i fire disjunkte slices (ar, ai, wr, wi)
    let mut mem = vec![0.0_f64; sz * 4];
    let (ar, rest) = mem.split_at_mut(sz);
    let (ai, rest) = rest.split_at_mut(sz);
    let (wr, wi) = rest.split_at_mut(sz);

    for v in &mut ar[..n] {
        *v = input.next_i32().unwrap_or(0) as f64;
    }
    for v in &mut ai[..m] {
        *v = input.next_i32().unwrap_or(0) as f64;
    }

    if sz > 2 {
        wr[1] = 1.0;
        wi[1] = 0.0;
        let mut k = 2;
        while k < sz {
            let ang = -PI / (k as f64);
            let (xi, xr) = ang.sin_cos();
            let prev = k >> 1;
            for idx in 0..prev {
                let pr = wr[prev + idx];
                let pi = wi[prev + idx];
                wr[k + (idx << 1)] = pr;
                wi[k + (idx << 1)] = pi;
                wr[k + (idx << 1) + 1] = pr * xr - pi * xi;
                wi[k + (idx << 1) + 1] = pr * xi + pi * xr;
            }
            k <<= 1;
        }
    }

    fft_dif(ar, ai, wr, wi, sz);

    for (r, im) in ar.iter_mut().zip(ai.iter_mut()) {
        let rv = *r;
        let iv = *im;
        *r = rv * rv - iv * iv;
        *im = 2.0 * rv * iv;
    }

    fft_idit(ar, ai, wr, wi, sz);

    let scale = 0.5 / (sz as f64);
    let mut last = need - 1;
    while last > 0 && get_coeff(ai, last, scale) == 0 {
        last -= 1;
    }

    for i in 0..=last {
        if i > 0 {
            output.write_byte(b' ');
        }
        output.write_i64(get_coeff(ai, i, scale));
    }
    output.write_byte(b'\n');
}

fn main() {
    solve();
}
