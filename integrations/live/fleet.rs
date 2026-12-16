// One shared allocation for the entire bank. Swap accumulation lanes instead
// of copying partial results or starting a second worker for another token.
include!("window.rs");

thread_local! {
    static LANES: RefCell<Vec<Vec<f64>>> =
        RefCell::new((0..3).map(|_| vec![0.;N]).collect());
}

#[no_mangle]
pub extern "C" fn clear_lanes() {
    begin_expert();
    LANES.with_borrow_mut(|lanes| {
        for lane in lanes {
            lane.fill(0.);
        }
    });
}

#[no_mangle]
pub extern "C" fn swap_lane(lane: usize) {
    assert!(lane < 4);
    if lane > 0 {
        LANES.with_borrow_mut(|lanes| {
            K.with_borrow_mut(|k| std::mem::swap(&mut k.y, &mut lanes[lane - 1]))
        });
    }
}
