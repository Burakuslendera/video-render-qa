//! Deliberate memory errors for checking the ASan runner. The failing tests are `#[ignore]`d.
#![allow(unsafe_code)]

#[cfg(test)]
mod tests {
    #[test]
    fn clean_passes() {
        let v = vec![1u8, 2, 3];
        assert_eq!(v.iter().map(|b| u32::from(*b)).sum::<u32>(), 6);
    }

    #[test]
    #[ignore = "deliberate heap-buffer-overflow"]
    fn heap_overflow() {
        let v = vec![0u8; 8].into_boxed_slice();
        let p = v.as_ptr();
        let x = unsafe { std::ptr::read_volatile(p.add(std::hint::black_box(8))) };
        std::hint::black_box(x);
    }

    #[test]
    #[ignore = "deliberate stack-buffer-overflow"]
    fn stack_overflow() {
        let a = std::hint::black_box([0u8; 8]);
        let p = a.as_ptr();
        let x = unsafe { std::ptr::read_volatile(p.add(std::hint::black_box(8))) };
        std::hint::black_box(x);
    }
}
