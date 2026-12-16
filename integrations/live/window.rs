// Share the frozen arithmetic. Each storage window adds to the same running
// output, even across file reads. Never sum rounded partial projections.
include!("lib.rs");

thread_local! {
    static SLOTS: RefCell<Vec<Vec<u8>>> = const {RefCell::new(Vec::new())};
}

// Grow the allocator once for the complete plan. Growing for individual
// slots can waste nearly one Wasm page per allocation on some layouts.
#[no_mangle]
pub extern "C" fn prepare_windows(size: usize) {
    assert!(size > 0 && size <= 128 * (RAW + 128) + 8 * RAW);
    SLOTS.with_borrow_mut(|slots| slots.reserve_exact(32));
    let pool = Vec::<u8>::with_capacity(size + 8192);
    std::hint::black_box(&pool);
}

#[no_mangle]
pub extern "C" fn reserve_window(size: usize) -> usize {
    assert!(size > 0 && size <= 128 * (RAW + 128));
    SLOTS.with_borrow_mut(|slots| {
        assert!(slots.len() < 32);
        let mut v = vec![0u8; size];
        let ptr = v.as_mut_ptr() as usize;
        slots.push(v);
        ptr
    })
}

#[no_mangle]
pub extern "C" fn begin_expert() {
    K.with_borrow_mut(|k| {
        k.y.fill(0.);
        k.read = 0;
        k.active = 0;
    })
}

#[no_mangle]
pub extern "C" fn add_window(id: usize, size: usize, mode: u32) {
    SLOTS.with_borrow_mut(|slots| {
        let slot = &mut slots[id];
        let capacity = slot.len();
        assert!(size > 0 && size <= capacity);
        K.with_borrow_mut(|k| {
            std::mem::swap(&mut k.data, slot);
            k.data.truncate(size);
            match mode {
                0 => raw::<false>(k),
                2 => raw::<true>(k),
                4 => compact::<true, true>(k),
                _ => panic!(),
            }
            k.data.resize(capacity, 0);
            std::mem::swap(&mut k.data, slot);
        });
    });
}
