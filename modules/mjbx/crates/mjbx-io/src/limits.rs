//! Size limits of the reader. Every limit is checked before memory is committed, and a test lowers each one
//! to prove the guard is live.

/// Reader limits. `Default` is sized for real clips (a 600 Hz record of a few minutes is about 12 MB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest accepted `.npz` file, bytes.
    pub max_file_bytes: u64,
    /// Largest accepted number of zip entries.
    pub max_entries: usize,
    /// Largest accepted size of one `.npy` entry after decompression, bytes.
    pub max_array_bytes: u64,
    /// Largest accepted sum of all entries after decompression, bytes.
    pub max_total_bytes: u64,
    /// Largest accepted `.npy` header, bytes.
    pub max_header_bytes: usize,
    /// Largest accepted array rank.
    pub max_ndim: usize,
    /// Largest accepted JSON sidecar, bytes.
    pub max_sidecar_bytes: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_file_bytes: 2 << 30,
            max_entries: 4096,
            max_array_bytes: 1 << 30,
            max_total_bytes: 2 << 30,
            max_header_bytes: 1 << 20,
            max_ndim: 8,
            max_sidecar_bytes: 64 << 20,
        }
    }
}
