//! File identity: the one `same_file` of the workspace (moved here from the `mjbx` command line so the
//! Blender bridge binary uses the same rule).

use std::path::Path;

/// The directory part of a path, `.` for a bare file name.
pub fn parent_of(p: &Path) -> &Path {
    p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// True when `a` and `b` are the same file. Compared by file identity (volume serial number and file index
/// on Windows, device and inode on Unix), so every spelling of a path agrees: relative, `..`, junctions,
/// `\\?\` and `\\?\UNC\` prefixes, an administrative share (`\\localhost\D$\...`), hard links. A path
/// that does not exist yet cannot be an existing file; two paths that both do not exist are the same when
/// their parent directories are the same file and the names are equal (ignoring case on Windows).
pub fn same_file(a: &Path, b: &Path) -> bool {
    match (a.exists(), b.exists()) {
        (true, true) => same_file::is_same_file(a, b).unwrap_or(true),
        (false, false) => {
            let names = match (a.file_name(), b.file_name()) {
                (Some(x), Some(y)) => {
                    if cfg!(windows) {
                        x.to_string_lossy().to_lowercase() == y.to_string_lossy().to_lowercase()
                    } else {
                        x == y
                    }
                }
                _ => false,
            };
            names && same_file::is_same_file(parent_of(a), parent_of(b)).unwrap_or(true)
        }
        _ => false,
    }
}
