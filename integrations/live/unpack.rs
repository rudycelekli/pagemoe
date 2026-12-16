// SIMD fast path for a 15-entry bank. Decode 16 BF16 words together.
// Literal escape locations are uncommon and repaired in increasing order.
use std::arch::wasm32::*;
fn expand_groups(block: &[u8], out: &mut [u8], count: usize) {
    assert!(count % 16 == 0 && out.len() == count * 2 && count >= 16);
    let (encoded, literals) = block.split_at(15 + count + count / 2);
    let (signs, codes) = encoded[15..].split_at(count);
    let mut escapes = literals.iter();
    // Each read and write is bounded by an exact-size slice. The sixteenth
    // lookup entry is ignored after escape repair.
    let table = unsafe { v128_load(block.as_ptr().cast()) };
    for ((sign, code), dst) in signs.chunks_exact(16)
        .zip(codes.chunks_exact(8)).zip(out.chunks_exact_mut(32)) {
        let mut mask;
        unsafe {
            let source = v128_load64_zero(code.as_ptr().cast());
            let ids = u8x16_shuffle::<0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23>(
                v128_and(source,u8x16_splat(15)),u8x16_shr(source,4));
            mask = u8x16_bitmask(u8x16_eq(ids,u8x16_splat(15)));
            let exp = u8x16_swizzle(table,ids);
            let sig = v128_load(sign.as_ptr().cast());
            let lo = v128_or(v128_and(sig,u8x16_splat(127)),u8x16_shl(exp,7));
            let hi = v128_or(v128_and(sig,u8x16_splat(128)),u8x16_shr(exp,1));
            v128_store(dst.as_mut_ptr().cast(),
                u8x16_shuffle::<0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23>(lo,hi));
            v128_store(dst[16..].as_mut_ptr().cast(),
                u8x16_shuffle::<8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31>(lo,hi));
        }
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            let exp = *escapes.next().unwrap();
            dst[2*i] = (sign[i] & 127) | (exp << 7);
            dst[2*i+1] = (sign[i] & 128) | (exp >> 1);
            mask &= mask - 1;
        }
    }
    assert!(escapes.next().is_none());
}
