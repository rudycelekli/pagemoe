// Three-block prefill. Reuse the weight windows between dense and routed work.
include!("fleet.rs");
#[cfg(fast)]
include!("unpack.rs");

// Sign and mantissa, then a nibble per exponent, then literal escapes.
#[no_mangle]
pub extern "C" fn expand_bf16(count: usize, size: usize) {
    SLOTS.with_borrow_mut(|slots| {
        let (src, rest) = slots.split_at_mut(1);
        let block = &src[0][..size];
        let out = &mut rest[1][..count * 2];
        assert!(count % 2 == 0);
        #[cfg(fast)]
        if count >= 16 && count % 16 == 0 {
            return expand_groups(block, out, count);
        }
        let mut at = 15 + count + count / 2;
        for (i, pair) in out.chunks_exact_mut(2).enumerate() {
            let sign = block[15 + i];
            let code = (block[15 + count + i / 2] >> (4 * (i % 2))) & 15;
            let exp = if code == 15 {
                at += 1;
                block[at - 1]
            } else {
                block[code as usize]
            };
            pair[0] = (sign & 127) | (exp << 7);
            pair[1] = (sign & 128) | (exp >> 1);
        }
        assert_eq!(at, size);
    });
}

// Slot 1 holds up to four FP32 activation rows. Keep FP64 addition order
// within each dot, vectorizing over independent prompt positions.
#[no_mangle]
pub extern "C" fn matrix(slot: usize, scratch: usize, rows: usize, cols: usize, lanes: usize) {
    match lanes {
        1 => project_rows::<1>(slot, scratch, rows, cols),
        2 => project_rows::<2>(slot, scratch, rows, cols),
        3 => project_rows::<3>(slot, scratch, rows, cols),
        4 => project_rows::<4>(slot, scratch, rows, cols),
        _ => panic!(),
    }
}
fn project_rows<const L: usize>(slot: usize, scratch: usize, rows: usize, cols: usize) {
    let lanes = L;
    assert!(scratch == 1 || scratch == 3);
    assert!((slot == 0 || slot == 2) && (1..=4).contains(&lanes));
    assert!(rows * lanes <= N && cols > 0);
    SLOTS.with_borrow(|slots| {
        let weights = &slots[slot][..2 * rows * cols];
        let inputs = &slots[scratch][..4 * lanes * cols];
        K.with_borrow_mut(|k| {
            for (r, row) in weights.chunks_exact(2 * cols).enumerate() {
                let mut sums = [0f64; 4];
                for (pair, x) in row.chunks_exact(2).zip(inputs.chunks_exact(4 * lanes)) {
                    let weight = f32::from_bits((u16::from_le_bytes([pair[0], pair[1]]) as u32) << 16);
                    for i in 0..L {
                        let v = &x[4*i..4*i+4];
                        sums[i] += weight as f64 * f32::from_le_bytes(v.try_into().unwrap()) as f64;
                    }
                }
                k.y[r * lanes..(r + 1) * lanes].copy_from_slice(&sums[..lanes]);
            }
        })
    });
}
