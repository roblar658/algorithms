#![allow(clippy::missing_safety_doc)]

use std::io::{self, Read, Write};
use std::mem::ManuallyDrop;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// Hybrid datastruktur:
// - L0: rå a[0..N-1] i 16-elements blokker (1 skalar add ved +, maks 1 CL ved ?)
// - L1..L6: 8-ært AVX2 prefikssum-B-tre over 312 500 blokksummer (L1 = 2.5 MB)
const OFF0: usize = 0;          // 5 000 016 elem (~38.1 MB, DRAM)
const OFF1: usize = 5_000_016;  //   312 504 elem (~2.4 MB, L3)
const OFF2: usize = 5_312_520;  //    39 064 elem (~305 KB, L2)
const OFF3: usize = 5_351_584;  //     4 888 elem (~38 KB, L1/L2)
const OFF4: usize = 5_356_472;  //       616 elem (~4.8 KB, L1)
const OFF5: usize = 5_357_088;  //        80 elem (640 B, L1)
const OFF6: usize = 5_357_168;  //        16 elem (128 B, L1)
const TOTAL_LEN: usize = 5_357_184;

#[repr(C, align(2097152))]
struct AlignedTree([i64; TOTAL_LEN]);

static mut TREE: AlignedTree = AlignedTree([0; TOTAL_LEN]);

#[repr(C, align(64))]
struct AlignedMask8([[i64; 8]; 8]);

static MASK8: AlignedMask8 = AlignedMask8([
    [ 0, -1, -1, -1, -1, -1, -1, -1 ],
    [ 0,  0, -1, -1, -1, -1, -1, -1 ],
    [ 0,  0,  0, -1, -1, -1, -1, -1 ],
    [ 0,  0,  0,  0, -1, -1, -1, -1 ],
    [ 0,  0,  0,  0,  0, -1, -1, -1 ],
    [ 0,  0,  0,  0,  0,  0, -1, -1 ],
    [ 0,  0,  0,  0,  0,  0,  0, -1 ],
    [ 0,  0,  0,  0,  0,  0,  0,  0 ],
]);

// Sentrert maske for L0-spørring:
// r = 0..8  -> summerer prefiks i første cache-linje (CL0)
// r = 9..15 -> summerer suffiks i andre cache-linje (CL1) og trekker fra neste blokk
#[repr(C, align(64))]
struct AlignedQMask16([[i64; 8]; 16]);

static QMASK16: AlignedQMask16 = AlignedQMask16([
    [  0,  0,  0,  0,  0,  0,  0,  0 ],
    [ -1,  0,  0,  0,  0,  0,  0,  0 ],
    [ -1, -1,  0,  0,  0,  0,  0,  0 ],
    [ -1, -1, -1,  0,  0,  0,  0,  0 ],
    [ -1, -1, -1, -1,  0,  0,  0,  0 ],
    [ -1, -1, -1, -1, -1,  0,  0,  0 ],
    [ -1, -1, -1, -1, -1, -1,  0,  0 ],
    [ -1, -1, -1, -1, -1, -1, -1,  0 ],
    [ -1, -1, -1, -1, -1, -1, -1, -1 ],
    [  0, -1, -1, -1, -1, -1, -1, -1 ],
    [  0,  0, -1, -1, -1, -1, -1, -1 ],
    [  0,  0,  0, -1, -1, -1, -1, -1 ],
    [  0,  0,  0,  0, -1, -1, -1, -1 ],
    [  0,  0,  0,  0,  0, -1, -1, -1 ],
    [  0,  0,  0,  0,  0,  0, -1, -1 ],
    [  0,  0,  0,  0,  0,  0,  0, -1 ],
]);

#[repr(C, align(4))]
#[derive(Copy, Clone)]
struct Digits4([u8; 4]);

// 10001 oppføringer slik at grenløs 4-byte-kopi fra DIGITS4[v].0[4 - len..] alltid er innenfor
const fn make_digits4() -> [Digits4; 10001] {
    let mut tbl = [Digits4([0; 4]); 10001];
    let mut i = 0;
    while i < 10000 {
        tbl[i].0[0] = b'0' + (i / 1000) as u8;
        tbl[i].0[1] = b'0' + ((i / 100) % 10) as u8;
        tbl[i].0[2] = b'0' + ((i / 10) % 10) as u8;
        tbl[i].0[3] = b'0' + (i % 10) as u8;
        i += 1;
    }
    tbl
}

static DIGITS4: [Digits4; 10001] = make_digits4();

const OUT_SIZE: usize = 1 << 22; // 4 MB utdata-buffer

struct OutBuf {
    buf: Box<[u8]>,
    pos: usize,
}

impl OutBuf {
    fn new() -> Self {
        Self {
            buf: vec![0u8; OUT_SIZE + 64].into_boxed_slice(),
            pos: 0,
        }
    }

    #[inline(always)]
    fn flush(&mut self, out: &mut impl Write) {
        if self.pos > 0 {
            let _ = out.write_all(&self.buf[..self.pos]);
            self.pos = 0;
        }
    }

    // Helt grenløs utskrift av 0..9999
    #[inline(always)]
    unsafe fn write_small(&mut self, v: u32) {
        let len = 1usize
            + (v >= 10) as usize
            + (v >= 100) as usize
            + (v >= 1000) as usize;
        let src = DIGITS4.as_ptr().add(v as usize).cast::<u8>().add(4 - len);
        let dst = self.buf.as_mut_ptr().add(self.pos);
        core::ptr::copy_nonoverlapping(src, dst, 4);
        self.pos += len;
    }

    // Rekursjonsfri utskrift for 0 <= ux <= 5*10^15 (< 10^16)
    #[inline(always)]
    unsafe fn write_ll(&mut self, x: i64, out: &mut impl Write) {
        if self.pos > OUT_SIZE - 32 {
            self.flush(out);
        }
        let ptr = self.buf.as_mut_ptr();
        *ptr.add(self.pos) = b'-';
        self.pos += (x < 0) as usize;
        let mask = (x >> 63) as u64;
        let ux = ((x as u64) ^ mask).wrapping_sub(mask);

        if ux < 10_000 {
            self.write_small(ux as u32);
        } else if ux < 100_000_000 {
            let v = ux as u32;
            let hi = v / 10_000;
            let lo = v - hi * 10_000;
            self.write_small(hi);
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(lo as usize).cast::<u8>(),
                ptr.add(self.pos),
                4,
            );
            self.pos += 4;
        } else if ux < 1_000_000_000_000 {
            let q1 = ux / 100_000_000;
            let rem = (ux - q1 * 100_000_000) as u32;
            let mid = rem / 10_000;
            let lo = rem - mid * 10_000;
            self.write_small(q1 as u32);
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(mid as usize).cast::<u8>(),
                ptr.add(self.pos),
                4,
            );
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(lo as usize).cast::<u8>(),
                ptr.add(self.pos + 4),
                4,
            );
            self.pos += 8;
        } else {
            let hi8 = ux / 100_000_000;
            let lo8 = (ux - hi8 * 100_000_000) as u32;
            let h32 = hi8 as u32;
            let c3 = h32 / 10_000;
            let c2 = h32 - c3 * 10_000;
            let c1 = lo8 / 10_000;
            let c0 = lo8 - c1 * 10_000;
            self.write_small(c3);
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(c2 as usize).cast::<u8>(),
                ptr.add(self.pos),
                4,
            );
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(c1 as usize).cast::<u8>(),
                ptr.add(self.pos + 4),
                4,
            );
            core::ptr::copy_nonoverlapping(
                DIGITS4.as_ptr().add(c0 as usize).cast::<u8>(),
                ptr.add(self.pos + 8),
                4,
            );
            self.pos += 12;
        }
        *ptr.add(self.pos) = b'\n';
        self.pos += 1;
    }
}

// Forenklet grenløs SWAR-parser (alle skilletegn ' ', '\n', '\r' er < '0')
#[inline(always)]
unsafe fn parse_swar8(pp: &mut *const u8) -> u32 {
    let p = *pp;
    let val = u64::from_le(p.cast::<u64>().read_unaligned());
    let mut t = val.wrapping_sub(0x3030_3030_3030_3030);
    let non_digit = t & 0x8080_8080_8080_8080;
    let tz = if non_digit != 0 {
        non_digit.trailing_zeros()
    } else {
        71
    };
    *pp = p.add((tz >> 3) as usize);
    t = t.wrapping_shl(71 - tz);
    t = (t.wrapping_mul(10).wrapping_add(t >> 8)) & 0x00FF_00FF_00FF_00FF;
    t = (t.wrapping_mul(100).wrapping_add(t >> 16)) & 0x0000_FFFF_0000_FFFF;
    t = (t.wrapping_mul(10_000).wrapping_add(t >> 32)) & 0x0000_0000_FFFF_FFFF;
    t as u32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_block8_avx2(blk: *mut i64, pos: u32, vd: __m256i) {
    let m = MASK8.0[pos as usize].as_ptr().cast::<__m256i>();
    let dst = blk.cast::<__m256i>();
    let v0 = _mm256_load_si256(dst);
    let v1 = _mm256_load_si256(dst.add(1));
    let m0 = _mm256_load_si256(m);
    let m1 = _mm256_load_si256(m.add(1));
    _mm256_store_si256(dst, _mm256_add_epi64(v0, _mm256_and_si256(vd, m0)));
    _mm256_store_si256(dst.add(1), _mm256_add_epi64(v1, _mm256_and_si256(vd, m1)));
}

#[inline(always)]
unsafe fn add_block8_scalar(blk: *mut i64, pos: u32, d: i64) {
    let m = &MASK8.0[pos as usize];
    for k in 0..8 {
        *blk.add(k) += d & m[k];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn update_avx2(tr: *mut i64, i: i32, d: i64) {
    let u = i as u32 as usize;
    *tr.add(u) += d;

    let mut b = (u >> 4) as u32;
    let vd = _mm256_set1_epi64x(d);
    let p1 = b & 7;
    if p1 != 7 {
        add_block8_avx2(tr.add(OFF1 + (b & !7) as usize), p1, vd);
    }
    b >>= 3;
    add_block8_avx2(tr.add(OFF2 + (b & !7) as usize), b & 7, vd);
    b >>= 3;
    add_block8_avx2(tr.add(OFF3 + (b & !7) as usize), b & 7, vd);
    b >>= 3;
    add_block8_avx2(tr.add(OFF4 + (b & !7) as usize), b & 7, vd);
    b >>= 3;
    add_block8_avx2(tr.add(OFF5 + (b & !7) as usize), b & 7, vd);
    b >>= 3;
    add_block8_avx2(tr.add(OFF6), if b < 7 { b } else { 7 }, vd);

    *tr.add(OFF6 + 8) += d & -((b < 8) as i64);
    *tr.add(OFF6 + 9) += d & -((b < 9) as i64);
}

unsafe fn update_scalar(tr: *mut i64, i: i32, d: i64) {
    let u = i as u32 as usize;
    *tr.add(u) += d;

    let mut b = (u >> 4) as u32;
    let p1 = b & 7;
    if p1 != 7 {
        add_block8_scalar(tr.add(OFF1 + (b & !7) as usize), p1, d);
    }
    b >>= 3;
    add_block8_scalar(tr.add(OFF2 + (b & !7) as usize), b & 7, d);
    b >>= 3;
    add_block8_scalar(tr.add(OFF3 + (b & !7) as usize), b & 7, d);
    b >>= 3;
    add_block8_scalar(tr.add(OFF4 + (b & !7) as usize), b & 7, d);
    b >>= 3;
    add_block8_scalar(tr.add(OFF5 + (b & !7) as usize), b & 7, d);
    b >>= 3;
    add_block8_scalar(tr.add(OFF6), if b < 7 { b } else { 7 }, d);

    *tr.add(OFF6 + 8) += d & -((b < 8) as i64);
    *tr.add(OFF6 + 9) += d & -((b < 9) as i64);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn query_avx2(tr: *const i64, i: i32) -> i64 {
    let u = i as u32;
    let r = u & 15;
    let b = ((u + 7) >> 4) as usize;

    let mut s = *tr.add(OFF1 + b)
        + *tr.add(OFF2 + (b >> 3))
        + *tr.add(OFF3 + (b >> 6))
        + *tr.add(OFF4 + (b >> 9))
        + *tr.add(OFF5 + (b >> 12))
        + *tr.add(OFF6 + (b >> 15));

    if r != 0 {
        let cl = tr.add((u & !15) as usize + if r > 8 { 8 } else { 0 });
        let src = cl.cast::<__m256i>();
        let m = QMASK16.0[r as usize].as_ptr().cast::<__m256i>();
        let v0 = _mm256_and_si256(_mm256_load_si256(src), _mm256_load_si256(m));
        let v1 = _mm256_and_si256(_mm256_load_si256(src.add(1)), _mm256_load_si256(m.add(1)));
        let s4 = _mm256_add_epi64(v0, v1);
        let lo = _mm256_castsi256_si128(s4);
        let hi = _mm256_extracti128_si256::<1>(s4);
        let s2 = _mm_add_epi64(lo, hi);
        let part = _mm_cvtsi128_si64(s2) + _mm_extract_epi64::<1>(s2);
        s += if r > 8 { -part } else { part };
    }
    s
}

unsafe fn query_scalar(tr: *const i64, i: i32) -> i64 {
    let u = i as u32;
    let r = u & 15;
    let b = ((u + 7) >> 4) as usize;

    let mut s = *tr.add(OFF1 + b)
        + *tr.add(OFF2 + (b >> 3))
        + *tr.add(OFF3 + (b >> 6))
        + *tr.add(OFF4 + (b >> 9))
        + *tr.add(OFF5 + (b >> 12))
        + *tr.add(OFF6 + (b >> 15));

    if r != 0 {
        let cl = tr.add((u & !15) as usize + if r > 8 { 8 } else { 0 });
        let m = &QMASK16.0[r as usize];
        let mut part = 0i64;
        for k in 0..8 {
            part += *cl.add(k) & m[k];
        }
        s += if r > 8 { -part } else { part };
    }
    s
}

#[derive(Copy, Clone)]
struct Op {
    i: i32,
    d: i32, // i32::MIN betyr spørring ('?'), siden |delta| <= 10^9
}

const RING_SIZE: usize = 32;
const RING_MASK: usize = RING_SIZE - 1;

#[inline(always)]
unsafe fn prefetch_read_nta(ptr: *const i64) {
    #[cfg(target_arch = "x86_64")]
    _mm_prefetch(ptr.cast::<i8>(), _MM_HINT_NTA);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

#[inline(always)]
unsafe fn prefetch_read_t1(ptr: *const i64) {
    #[cfg(target_arch = "x86_64")]
    _mm_prefetch(ptr.cast::<i8>(), _MM_HINT_T1);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

#[inline(always)]
unsafe fn push_one(
    tr: *const i64,
    pp: &mut *const u8,
    safe_end: *const u8,
    q_rem: &mut i32,
    ring: &mut [Op; RING_SIZE],
    head: &mut usize,
) -> bool {
    let mut p = *pp;
    let mut rem = *q_rem;

    while rem > 0 && p < safe_end {
        let op = *p;
        p = p.add(2); // '+' / '?' + ' '
        let i = parse_swar8(&mut p) as i32;
        rem -= 1;

        if op == b'+' {
            p = p.add(1); // ' '
            let neg = *p == b'-';
            p = p.add(neg as usize);

            let mut d_abs = parse_swar8(&mut p);
            if *p >= b'0' {
                d_abs = d_abs * 10 + (*p - b'0') as u32;
                p = p.add(1);
                if *p >= b'0' {
                    d_abs = d_abs * 10 + (*p - b'0') as u32;
                    p = p.add(1);
                }
            }
            if *p == b'\n' {
                p = p.add(1);
            } else {
                while *p != b'\n' {
                    p = p.add(1);
                }
                p = p.add(1);
            }
            if d_abs != 0 {
                let d = if neg { -(d_abs as i32) } else { d_abs as i32 };
                let h = *head;
                ring[h & RING_MASK] = Op { i, d };
                *head = h + 1;
                let u = i as u32 as usize;
                prefetch_read_nta(tr.add(u));
                let b = u >> 4;
                if (b & 7) != 7 {
                    prefetch_read_t1(tr.add(OFF1 + (b & !7)));
                }
                *pp = p;
                *q_rem = rem;
                return true;
            }
        } else {
            if *p == b'\n' {
                p = p.add(1);
            } else {
                while *p != b'\n' {
                    p = p.add(1);
                }
                p = p.add(1);
            }
            let h = *head;
            ring[h & RING_MASK] = Op { i, d: i32::MIN };
            *head = h + 1;
            let u = i as u32;
            let r = u & 15;
            if r != 0 {
                prefetch_read_nta(tr.add((u & !15) as usize + if r > 8 { 8 } else { 0 }));
            }
            prefetch_read_t1(tr.add(OFF1 + ((u + 7) >> 4) as usize));
            *pp = p;
            *q_rem = rem;
            return true;
        }
    }

    *pp = p;
    *q_rem = rem;
    false
}

// Kontinuerlig 32-elementers ringbuffer-pipeline: holder alltid 32 DRAM-prefetches i gang
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn process_fast_avx2(
    tr: *mut i64,
    mut p: *const u8,
    safe_end: *const u8,
    q_rem: &mut i32,
    out_buf: &mut OutBuf,
    stdout: &mut impl Write,
) -> *const u8 {
    let mut ring = [Op { i: 0, d: 0 }; RING_SIZE];
    let mut head = 0usize;
    let mut tail = 0usize;

    while head < RING_SIZE && push_one(tr, &mut p, safe_end, q_rem, &mut ring, &mut head) {}

    while tail < head {
        let cur = ring[tail & RING_MASK];
        tail += 1;
        push_one(tr, &mut p, safe_end, q_rem, &mut ring, &mut head);
        if cur.d == i32::MIN {
            out_buf.write_ll(query_avx2(tr, cur.i), stdout);
        } else {
            update_avx2(tr, cur.i, cur.d as i64);
        }
    }

    p
}

unsafe fn process_fast_scalar(
    tr: *mut i64,
    mut p: *const u8,
    safe_end: *const u8,
    q_rem: &mut i32,
    out_buf: &mut OutBuf,
    stdout: &mut impl Write,
) -> *const u8 {
    let mut ring = [Op { i: 0, d: 0 }; RING_SIZE];
    let mut head = 0usize;
    let mut tail = 0usize;

    while head < RING_SIZE && push_one(tr, &mut p, safe_end, q_rem, &mut ring, &mut head) {}

    while tail < head {
        let cur = ring[tail & RING_MASK];
        tail += 1;
        push_one(tr, &mut p, safe_end, q_rem, &mut ring, &mut head);
        if cur.d == i32::MIN {
            out_buf.write_ll(query_scalar(tr, cur.i), stdout);
        } else {
            update_scalar(tr, cur.i, cur.d as i64);
        }
    }

    p
}

#[inline]
unsafe fn read_uint_safe(pp: &mut *const u8, end: *const u8) -> i32 {
    let mut p = *pp;
    while p < end && (*p < b'0' || *p > b'9') {
        p = p.add(1);
    }
    let mut val = 0i32;
    while p < end && *p >= b'0' && *p <= b'9' {
        val = val * 10 + (*p - b'0') as i32;
        p = p.add(1);
    }
    *pp = p;
    val
}

#[cfg(unix)]
mod sys {
    use core::ffi::c_void;
    use std::fs::File;
    use std::mem::ManuallyDrop;
    use std::os::unix::io::FromRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MADV_SEQUENTIAL: i32 = 2;
    #[cfg(target_os = "linux")]
    const MADV_HUGEPAGE: i32 = 14;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    pub unsafe fn advise_hugepage(ptr: *mut c_void, len: usize) {
        #[cfg(target_os = "linux")]
        {
            madvise(ptr, len, MADV_HUGEPAGE);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (ptr, len);
        }
    }

    pub unsafe fn try_mmap_stdin() -> Option<(*const u8, usize)> {
        let stdin_file = ManuallyDrop::new(File::from_raw_fd(0));
        let meta = stdin_file.metadata().ok()?;
        if !meta.file_type().is_file() || meta.len() == 0 {
            return None;
        }
        let sz = meta.len() as usize;
        let mapped = mmap(core::ptr::null_mut(), sz, PROT_READ, MAP_PRIVATE, 0, 0);
        if mapped == usize::MAX as *mut c_void {
            return None;
        }
        madvise(mapped, sz, MADV_SEQUENTIAL);
        Some((mapped.cast::<u8>(), sz))
    }
}

fn main() {
    unsafe {
        let tr = core::ptr::addr_of_mut!(TREE).cast::<i64>();

        #[cfg(unix)]
        sys::advise_hugepage(tr.cast(), core::mem::size_of::<AlignedTree>());

        let mut _fallback_buf: Option<Vec<u8>> = None;
        let (mut p, end): (*const u8, *const u8) = {
            #[cfg(unix)]
            {
                if let Some((mapped, sz)) = sys::try_mmap_stdin() {
                    (mapped, mapped.add(sz))
                } else {
                    read_fallback(&mut _fallback_buf)
                }
            }
            #[cfg(not(unix))]
            {
                read_fallback(&mut _fallback_buf)
            }
        };

        let _n = read_uint_safe(&mut p, end);
        let q = read_uint_safe(&mut p, end);
        while p < end && *p != b'\n' {
            p = p.add(1);
        }
        if p < end {
            p = p.add(1);
        }

        let mut out_buf = OutBuf::new();
        let stdout_handle = io::stdout();
        let mut stdout = stdout_handle.lock();

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        let mut q_rem = q;
        if end.offset_from(p) > 64 {
            let safe_end = end.sub(64);
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                p = process_fast_avx2(tr, p, safe_end, &mut q_rem, &mut out_buf, &mut stdout);
            } else {
                p = process_fast_scalar(tr, p, safe_end, &mut q_rem, &mut out_buf, &mut stdout);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                p = process_fast_scalar(tr, p, safe_end, &mut q_rem, &mut out_buf, &mut stdout);
            }
        }

        while q_rem > 0 && p < end {
            while p < end && *p != b'+' && *p != b'?' {
                p = p.add(1);
            }
            if p >= end {
                break;
            }
            let op = *p;
            p = p.add(1);
            let i = read_uint_safe(&mut p, end);
            if op == b'+' {
                while p < end && (*p < b'0' || *p > b'9') && *p != b'-' {
                    p = p.add(1);
                }
                let mut neg = false;
                if p < end && *p == b'-' {
                    neg = true;
                    p = p.add(1);
                }
                let mut d = 0i64;
                while p < end && *p >= b'0' && *p <= b'9' {
                    d = d * 10 + (*p - b'0') as i64;
                    p = p.add(1);
                }
                if neg {
                    d = -d;
                }
                if d != 0 {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        update_avx2(tr, i, d);
                    } else {
                        update_scalar(tr, i, d);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    update_scalar(tr, i, d);
                }
            } else {
                let res = {
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        query_avx2(tr, i)
                    } else {
                        query_scalar(tr, i)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    query_scalar(tr, i)
                };
                out_buf.write_ll(res, &mut stdout);
            }
            q_rem -= 1;
        }

        out_buf.flush(&mut stdout);
    }
}

unsafe fn read_fallback(slot: &mut Option<Vec<u8>>) -> (*const u8, *const u8) {
    const FALLBACK_BUF_SIZE: usize = 128 * 1024 * 1024;
    let mut buf = vec![0u8; FALLBACK_BUF_SIZE + 64];
    let mut total = 0usize;
    let stdin = io::stdin();
    let mut lock = stdin.lock();
    while total < FALLBACK_BUF_SIZE {
        match lock.read(&mut buf[total..FALLBACK_BUF_SIZE]) {
            Ok(0) | Err(_) => break,
            Ok(n) => total += n,
        }
    }
    let ptr = buf.as_ptr();
    let end = ptr.add(total);
    *slot = Some(buf);
    (ptr, end)
}
