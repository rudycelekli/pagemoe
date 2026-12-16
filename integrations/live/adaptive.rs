// Keep chain.rs frozen as a timing control. Reuse its allocator and decoders.
include!("chain.rs");

// One weight serves four positions. Two output rows share each load and
// FP32-to-FP64 conversion. Keep each lane's accumulation in column order.
#[no_mangle]
pub extern "C" fn matrix_four(slot: usize, rows: usize, cols: usize) {
    assert!(slot == 0 || slot == 2);
    assert!(rows > 0 && rows <= N / 4 && rows % 2 == 0 && cols > 0 && cols <= 32768);
    SLOTS.with_borrow(|slots| {
        let weights = &slots[slot][..2 * rows * cols];
        let x = &slots[1][..16 * cols];
        K.with_borrow_mut(|k| {
            for (r, pair) in weights.chunks_exact(4 * cols).enumerate() {
                let (a, b) = pair.split_at(2 * cols);
                let mut al = f64x2_splat(0.);
                let mut ah = al;
                let mut bl = al;
                let mut bh = al;
                for ((va, vb), v) in a.chunks_exact(2).zip(b.chunks_exact(2)).zip(x.chunks_exact(16)) {
                    let aw = f64x2_splat(f32::from_bits((u16::from_le_bytes([va[0], va[1]]) as u32) << 16) as f64);
                    let bw = f64x2_splat(f32::from_bits((u16::from_le_bytes([vb[0], vb[1]]) as u32) << 16) as f64);
                    // An exact 16-byte input chunk, unaligned loads permitted.
                    let src = unsafe { v128_load(v.as_ptr().cast()) };
                    let lo = f64x2_promote_low_f32x4(src);
                    let hi = f64x2_promote_low_f32x4(i32x4_shuffle::<2,3,2,3>(src,src));
                    al = f64x2_add(al, f64x2_mul(aw, lo));
                    ah = f64x2_add(ah, f64x2_mul(aw, hi));
                    bl = f64x2_add(bl, f64x2_mul(bw, lo));
                    bh = f64x2_add(bh, f64x2_mul(bw, hi));
                }
                for (dst, sum) in k.y[8*r..8*r+8].chunks_exact_mut(2).zip([al,ah,bl,bh]) {
                    dst[0] = f64x2_extract_lane::<0>(sum);
                    dst[1] = f64x2_extract_lane::<1>(sum);
                }
            }
        });
    });
}
