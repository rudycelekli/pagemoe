// PageMoE scale switches. Single-threaded Wasm instance per worker.
// All offsets relative to the model are range checked by safe slices.
use std::cell::RefCell;
const TILE: usize = 65536;
struct Engine {
    data: Vec<u8>,
    x: [f32; TILE],
    y: [f32; TILE],
    steps: [f32; 256],
}
thread_local! {
    static ENGINE: RefCell<Engine> = RefCell::new(Engine {
        data: Vec::new(), x: [0.;TILE], y: [0.;TILE],
        steps: std::array::from_fn(|i| ((i as f32 - 192.)/12.).exp2())
    });
}
#[no_mangle]
pub extern "C" fn init(n: usize) -> *mut u8 {
    assert!(n <= 160_000_000);
    ENGINE.with_borrow_mut(|e| {
        e.data.resize(n, 0);
        e.data.as_mut_ptr()
    })
}
#[no_mangle]
pub extern "C" fn input() -> *mut f32 {
    ENGINE.with_borrow_mut(|e| e.x.as_mut_ptr())
}
#[no_mangle]
pub extern "C" fn output() -> *mut f32 {
    ENGINE.with_borrow_mut(|e| e.y.as_mut_ptr())
}

fn stride(b: usize) -> usize {
    assert!(matches!(b, 2..=4 | 8));
    if b == 8 {
        68
    } else {
        2 + b * 8
    }
}
#[inline(always)]
fn code(v: f32, inv: f32, levels: u32) -> u32 {
    ((v * inv + (levels / 2) as f32) as u32).min(levels - 1)
}
#[inline(always)]
fn loss(x: &[f32], s: f32, l: u32) -> f32 {
    let inv = 1. / s;
    let mut cost = 0.;
    for &v in x {
        let d = v - (code(v, inv, l) as f32 - (l - 1) as f32 * 0.5) * s;
        cost += d * d;
    }
    cost
}
fn center(x: &[f32], levels: u32) -> i32 {
    let peak = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    if peak == 0. {
        0
    } else {
        (192. + 12. * (2. * peak / (levels - 1) as f32).log2()).round() as i32
    }
}
// mode 0 = two independent log steps, mode 1 = one anchor and eight switches.
// A shift of 9 ticks lets overlapping anchor candidates reuse the same costs.
fn fit(x: &[f32], table: &[f32], l: u32, mode: u32) -> (u8, u8) {
    if mode == 0 {
        let best = |z: &[f32]| {
            let k = center(z, l);
            let mut best = (f32::INFINITY, 0);
            for i in (k - 20).clamp(0, 255)..=(k + 6).clamp(0, 255) {
                let c = loss(z, table[i as usize], l);
                if c < best.0 {
                    best = (c, i as u8)
                }
            }
            best.1
        };
        return (best(&x[..32]), best(&x[32..]));
    }
    let k = center(x, l).min(249);
    let mut costs = [[0.; 8]; SHIFT];
    let mut best = (f32::INFINITY, 0, 0);
    for (j, i) in (k - (12 + SHIFT as i32)..=k + 6).enumerate() {
        let i = i.clamp(0, 255) as usize;
        let mut mask = 0;
        let mut total = 0.;
        for (g, z) in x.chunks_exact(8).enumerate() {
            let c = loss(z, table[i], l);
            let small = costs[j % SHIFT][g];
            costs[j % SHIFT][g] = c;
            if small < c {
                mask |= 1 << g;
                total += small
            } else {
                total += c
            }
        }
        if j >= SHIFT && total < best.0 {
            best = (total, i as u8, mask)
        }
    }
    (best.1, best.2)
}
#[inline(always)]
fn step(table: &[f32], a: u8, m: u8, g: usize, mode: u32) -> f32 {
    let i = if mode == 0 {
        if g < 4 {
            a
        } else {
            m
        }
    } else {
        a.saturating_sub(SHIFT as u8 * ((m >> g) & 1))
    };
    table[i as usize]
}
#[no_mangle]
pub extern "C" fn pack(off: usize, n: usize, b: usize, mode: u32) {
    let size = stride(b);
    assert!(b != 8 && mode <= 1 && n <= TILE && n % 64 == 0);
    ENGINE.with_borrow_mut(|e| {
        let l = 1 << b;
        let target = &mut e.data[off..][..n / 64 * size];
        for (z, out) in e.x[..n].chunks_exact(64).zip(target.chunks_exact_mut(size)) {
            let (a, m) = fit(z, &e.steps, l, mode);
            out[0] = a;
            out[1] = m;
            for (g, group) in z.chunks_exact(8).enumerate() {
                let inv = 1. / step(&e.steps, a, m, g, mode);
                let mut word = 0;
                for (j, &v) in group.iter().enumerate() {
                    word |= code(v, inv, l) << (b * j)
                }
                out[2 + g * b..][..b].copy_from_slice(&word.to_le_bytes()[..b]);
            }
        }
    })
}
fn half(v: &[u8]) -> f32 {
    let h = u16::from_le_bytes([v[0], v[1]]) as u32;
    let sign = (h & 32768) << 16;
    let f = if h & 0x7c00 == 0 {
        ((h & 1023) as f32 * 2f32.powi(-24)).to_bits()
    } else {
        ((h & 32767) << 13) + (112 << 23)
    };
    f32::from_bits(sign | f)
}
#[inline(always)]
fn row<const B: usize, const DOT: bool>(
    data: &[u8],
    x: &[f32],
    y: &mut [f32],
    table: &[f32],
    mode: u32,
) -> f32 {
    let mut sum = 0.;
    for (i, p) in data.chunks_exact(stride(B)).enumerate() {
        if B == 8 {
            let s = half(p);
            let bias = half(&p[2..]);
            for j in 0..64 {
                let v = p[j + 4] as f32 * s + bias;
                if DOT {
                    sum += v * x[i * 64 + j]
                } else {
                    y[i * 64 + j] = v
                }
            }
        } else {
            for g in 0..8 {
                let s = step(table, p[0], p[1], g, mode);
                let bytes = &p[2 + g * B..];
                let mut q = bytes[0] as u32 | ((bytes[1] as u32) << 8);
                if B >= 3 {
                    q |= (bytes[2] as u32) << 16
                }
                if B == 4 {
                    q |= (bytes[3] as u32) << 24
                }
                let mask = (1u32 << B) - 1;
                for j in 0..8 {
                    let k = i * 64 + g * 8 + j;
                    let v = ((q & mask) as f32 - mask as f32 * 0.5) * s;
                    if DOT {
                        sum += v * x[k]
                    } else {
                        y[k] = v
                    }
                    q >>= B;
                }
            }
        }
    }
    sum
}
fn run<const B: usize>(e: &mut Engine, off: usize, n: usize, rows: usize, mode: u32) {
    let size = n / 64 * stride(B);
    let data = &e.data[off..][..rows.max(1) * size];
    if rows == 0 {
        row::<B, false>(data, &[], &mut e.y, &e.steps, mode);
    } else {
        for (y, p) in e.y[..rows].iter_mut().zip(data.chunks_exact(size)) {
            *y = row::<B, true>(p, &e.x, &mut [], &e.steps, mode);
        }
    }
}
#[no_mangle]
pub extern "C" fn apply(off: usize, n: usize, rows: usize, b: usize, mode: u32) {
    assert!(n > 0 && n <= TILE && n % 64 == 0 && rows <= TILE && mode <= 1);
    ENGINE.with_borrow_mut(|e| match b {
        2 => run::<2>(e, off, n, rows, mode),
        3 => run::<3>(e, off, n, rows, mode),
        4 => run::<4>(e, off, n, rows, mode),
        8 => run::<8>(e, off, n, rows, mode),
        _ => panic!(),
    })
}

#[cfg(half_scale)]
const SHIFT: usize = 12;
#[cfg(not(half_scale))]
const SHIFT: usize = 9;
