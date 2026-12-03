//! Deliberate memory errors for checking the sanitizer and Valgrind runners (package D8). The failing tests are
//! `#[ignore]`d; only `clean_passes` runs in a normal `cargo test`. Nothing depends on this crate.
//!
//! Bug classes: heap buffer overflow, stack buffer overflow, use after free, and a leak. A runner that cannot
//! report each class it claims to cover has not been shown to work, so its workspace result is NOTM.
#![allow(unsafe_code)]

/// The leak lives in its own function so that no pointer to the block stays in a live stack slot of the caller
/// (a leak checker treats a block that is still pointed to as reachable, not as lost).
#[cfg(test)]
#[inline(never)]
fn leak_one_block() {
    let v: Vec<u8> = vec![0xA5u8; 4096];
    std::mem::forget(std::hint::black_box(v));
}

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

    #[test]
    #[ignore = "deliberate heap-use-after-free"]
    fn use_after_free() {
        let b = Box::new([7u8; 16]);
        let p = Box::into_raw(b);
        drop(unsafe { Box::from_raw(p) });
        let x = unsafe { std::ptr::read_volatile(std::hint::black_box(p).cast::<u8>()) };
        std::hint::black_box(x);
    }

    #[test]
    #[ignore = "deliberate memory leak"]
    fn memory_leak() {
        super::leak_one_block();
    }
}
