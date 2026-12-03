//! Deliberate undefined behavior for checking that Miri reports it (package D8). The failing tests are
//! `#[ignore]`d and are never run by a normal `cargo test`.
#![allow(unsafe_code)]

#[cfg(test)]
mod tests {
    #[test]
    fn clean_passes() {
        let mut x = 1u32;
        let p = &raw mut x;
        unsafe { *p += 1 };
        assert_eq!(x, 2);
    }

    #[test]
    #[ignore = "deliberate out-of-bounds read"]
    fn ub_out_of_bounds() {
        let v = vec![0u8; 8].into_boxed_slice();
        let x = unsafe { std::ptr::read(v.as_ptr().add(std::hint::black_box(8))) };
        std::hint::black_box(x);
    }

    #[test]
    #[ignore = "deliberate use after free"]
    fn ub_use_after_free() {
        let p = Box::into_raw(Box::new(5u64));
        drop(unsafe { Box::from_raw(p) });
        let x = unsafe { std::ptr::read(std::hint::black_box(p)) };
        std::hint::black_box(x);
    }

    #[test]
    #[ignore = "deliberate aliasing violation (a write through a raw pointer invalidates a shared reference)"]
    fn ub_aliasing() {
        let mut x = 1u32;
        let p = &raw mut x;
        let r = &x;
        unsafe { *p = 2 };
        std::hint::black_box(*r);
    }
}
