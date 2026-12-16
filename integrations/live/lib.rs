// Single-worker MXFP4 execution. Both layouts use identical FP64 accumulation
// order, without horizontal reductions, reassociation or multiply-add contraction.
use std::cell::RefCell;
const N: usize = 8192;
const ROW: usize = N / 2 + N / 32;
const RAW: usize = N * 34;
const FP4: [f64; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];
struct Kernel {
    data: Vec<u8>,
    x: Vec<f32>,
    y: Vec<f64>,
    tmp: Vec<f64>,
    values: Vec<[f64; 16]>,
    read: usize,
    active: usize,
}
thread_local! {
    static K: RefCell<Kernel> = RefCell::new(Kernel{
        data:Vec::new(), x:vec![0.;N],y:vec![0.;N],tmp:vec![0.;N],
        values:(0..255).map(|i| FP4.map(|v|v*2f64.powi(i-127))).collect(),
        read:0,active:0,
    });
}
#[no_mangle]
pub extern "C" fn init(size: usize) -> *mut u8 {
    assert!(size > 0 && size <= 128 * (RAW + 128));
    K.with_borrow_mut(|k| {
        k.data.resize(size, 0);
        k.data.as_mut_ptr()
    })
}
#[no_mangle]
pub extern "C" fn input() -> *mut f32 {
    K.with_borrow_mut(|k| k.x.as_mut_ptr())
}
#[no_mangle]
pub extern "C" fn output() -> *const f64 {
    K.with_borrow(|k| k.y.as_ptr())
}
#[no_mangle]
pub extern "C" fn active() -> usize {
    K.with_borrow(|k| k.active)
}

// Independent row accumulators hide the latency of dependent double adds.
// Each group reads the same 32 input coordinates and its own scale.
fn dot<const R: usize>(u: &[u8], s: &[u8], x: &[f32], table: &[[f64; 16]]) -> [f64; R] {
    let mut sum = [0.; R];
    let codes: [&[u8]; R] = std::array::from_fn(|i| &u[i * N / 2..][..N / 2]);
    for block in 0..N / 32 {
        let lut: [&[f64; 16]; R] =
            std::array::from_fn(|i| &table[s[i * (N / 32) + block] as usize]);
        for j in block * 16..block * 16 + 16 {
            let a = x[j * 2] as f64;
            let b = x[j * 2 + 1] as f64;
            for r in 0..R {
                let z = codes[r][j] as usize;
                sum[r] += lut[r][z & 15] * a;
                sum[r] += lut[r][z >> 4] * b;
            }
        }
    }
    sum
}
fn up(u: &[u8], s: &[u8], x: &[f32], table: &[[f64; 16]], n: usize) -> [f64; 32] {
    let mut h = [0.; 32];
    let mut i = 0;
    while i + 4 <= n {
        let a = dot::<4>(&u[i * N / 2..], &s[i * N / 32..], x, table);
        h[i..i + 4].copy_from_slice(&a);
        i += 4;
    }
    while i < n {
        h[i] = dot::<1>(&u[i * N / 2..], &s[i * N / 32..], x, table)[0];
        i += 1;
    }
    for v in &mut h[..n] {
        *v = if *v > 0. { *v * *v } else { 0. };
    }
    h
}
fn raw<const LATE: bool>(k: &mut Kernel) {
    assert!(k.data.len() % RAW == 0);
    for page in k.data.chunks_exact(RAW) {
        let (u, rest) = page.split_at(16 * N);
        let (s, rest) = rest.split_at(N);
        let (d, t) = rest.split_at(16 * N);
        let h = up(u, s, &k.x, &k.values, 32);
        k.read += 17 * N;
        let mut ids = [0; 32];
        let mut count = 0;
        for (i, &a) in h.iter().enumerate() {
            if a != 0. {
                ids[count] = i;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        k.active += count;
        k.read += N;
        let mut prev = 32;
        for &i in &ids[..count] {
            if i / 2 != prev {
                k.read += N;
                prev = i / 2;
            }
        }
        for j in 0..N {
            let lut = if LATE { &FP4 } else { &k.values[t[j] as usize] };
            let mut sum = 0.;
            for &i in &ids[..count] {
                let c = (d[j * 16 + i / 2] >> (4 * (i & 1))) & 15;
                sum += lut[c as usize] * h[i];
            }
            k.y[j] += if LATE {
                sum * k.values[t[j] as usize][2]
            } else {
                sum
            };
        }
    }
}

fn compact<const LATE: bool, const PAIR: bool>(k: &mut Kernel) {
    let mut page = &k.data[..];
    while !page.is_empty() {
        let live = u32::from_le_bytes(page[..4].try_into().unwrap());
        let n = live.count_ones() as usize;
        let head = 4 + 2 * n;
        let ends = &page[4..head];
        let (u, rest) = page[head..].split_at(n * N / 2);
        let (s, rest) = rest.split_at(n * N / 32);
        let (t, down) = rest.split_at(if n == 0 { 0 } else { N });
        let h = up(u, s, &k.x, &k.values, n);
        k.read += head + n * ROW;
        let mut pos = 0;
        let mut touched = false;
        for i in 0..n {
            let size = u16::from_le_bytes([ends[i * 2], ends[i * 2 + 1]]) as usize;
            assert!(size == N / 2 || (N / 8..N / 2).contains(&size));
            let col = &down[pos..pos + size];
            pos += size;
            let a = h[i];
            if a == 0. {
                continue;
            }
            if !touched {
                k.tmp.fill(0.);
                k.read += N;
                touched = true;
            }
            k.active += 1;
            k.read += size;
            if PAIR && size == N / 2 {
                for (pair, &c) in k.tmp.chunks_exact_mut(2).zip(col) {
                    let w = &PAIRS[c as usize];
                    pair[0] += w[0] * a;
                    pair[1] += w[1] * a;
                }
            } else if size == N / 2 {
                for (j, &v) in col.iter().enumerate() {
                    k.tmp[2 * j] += (if LATE {
                        &FP4
                    } else {
                        &k.values[t[2 * j] as usize]
                    })[(v & 15) as usize]
                        * a;
                    k.tmp[2 * j + 1] += (if LATE {
                        &FP4
                    } else {
                        &k.values[t[2 * j + 1] as usize]
                    })[(v >> 4) as usize]
                        * a;
                }
            } else {
                let mut idx = 0;
                for g in 0..N / 32 {
                    let mut mask = u32::from_le_bytes(col[g * 4..g * 4 + 4].try_into().unwrap());
                    while mask != 0 {
                        let j = 32 * g + mask.trailing_zeros() as usize;
                        let c = (col[N / 8 + idx / 2] >> (4 * (idx & 1))) & 15;
                        k.tmp[j] +=
                            (if LATE { &FP4 } else { &k.values[t[j] as usize] })[c as usize] * a;
                        idx += 1;
                        mask &= mask - 1;
                    }
                }
                assert_eq!(N / 8 + (idx + 1) / 2, size);
            }
        }
        if touched {
            for j in 0..N {
                k.y[j] += if LATE {
                    k.tmp[j] * k.values[t[j] as usize][2]
                } else {
                    k.tmp[j]
                };
            }
        }
        page = &down[pos..];
    }
}
#[no_mangle]
pub extern "C" fn project(mode: u32) -> usize {
    K.with_borrow_mut(|k| {
        k.y.fill(0.);
        k.read = 0;
        k.active = 0;
        match mode {
            0 => raw::<false>(k),
            1 => compact::<false, false>(k),
            2 => raw::<true>(k),
            3 => compact::<true, false>(k),
            4 => compact::<true, true>(k),
            _ => panic!(),
        }
        k.read
    })
}

// A packed byte indexes the two unscaled FP4 values for adjacent outputs.
// E8M0 is a power of two shared by all 32 contributions to a given output.
// Apply it once, after the same sequence of FP64 additions.
const PAIRS: [[f64; 2]; 256] = {
    let mut table = [[0.; 2]; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = [FP4[i & 15], FP4[i >> 4]];
        i += 1;
    }
    table
};
