//! `.npz` container: a reader that accepts what NumPy writes (stored or deflated, zip64) and a writer that
//! produces one fixed byte layout.
//!
//! Writer layout (the determinism contract, repeated in `CLIP_FORMAT.md`): entries sorted by key, named
//! `<key>.npy`, method *stored*, DOS time 00:00:00 on 1980-01-01, no extra fields, no data descriptors, no
//! comment, no zip64, `version needed` 20, `version made by` 20 (MS-DOS), all attributes 0. Nothing in the
//! output depends on the clock, the host, the working directory or the order of insertion.

use std::collections::BTreeMap;
use std::io::{Cursor, Read};

use sha2::{Digest, Sha256};

use crate::error::{IoError, Result, Stage};
use crate::limits::Limits;
use crate::npy::{NpyArray, parse_npy, write_npy};

const DOS_DATE_1980_01_01: u16 = 0x0021;

/// True for a key the writer accepts and the reader reports: `[A-Za-z0-9_.-]+`, no leading dot.
pub fn is_valid_key(k: &str) -> bool {
    !k.is_empty()
        && !k.starts_with('.')
        && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Read every array of an `.npz` image. Any problem (not a zip, bad entry name, duplicate entry, CRC
/// mismatch, size over a limit, bad `.npy`) is an error; the result never holds a partial set.
pub fn read_npz(bytes: &[u8], limits: &Limits) -> Result<BTreeMap<String, NpyArray>> {
    let zerr = |e: zip::result::ZipError| IoError::data(Stage::Container, format!("zip: {e}"));
    if bytes.len() as u64 > limits.max_file_bytes {
        return Err(IoError::limit(Stage::Container, format!("file of {} bytes exceeds the limit", bytes.len())));
    }
    let names = central_directory_names(bytes)?;
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(zerr)?;
    // The zip crate keeps one entry per name, so a duplicated name would be read as one entry while
    // other readers may take the other. Count the central directory ourselves and refuse any difference.
    if names.len() != archive.len() {
        return Err(IoError::data(
            Stage::Container,
            format!(
                "the central directory lists {} entries but {} distinct names (duplicate entry names)",
                names.len(),
                archive.len()
            ),
        ));
    }
    if archive.len() > limits.max_entries {
        return Err(IoError::limit(Stage::Container, format!("{} entries exceed the limit", archive.len())));
    }
    if archive.is_empty() {
        return Err(IoError::data(Stage::Container, "the archive holds no arrays"));
    }
    let mut out = BTreeMap::new();
    let mut total: u64 = 0;
    for i in 0..archive.len() {
        let mut f = archive.by_index(i).map_err(zerr)?;
        let name = f.name().map_err(|e| IoError::data(Stage::Container, format!("entry {i}: name: {e}")))?.to_string();
        if f.is_dir() {
            return Err(IoError::data(Stage::Container, format!("entry {name:?} is a directory")));
        }
        let Some(key) = name.strip_suffix(".npy") else {
            return Err(IoError::data(Stage::Container, format!("entry {name:?} is not a .npy file")));
        };
        if !is_valid_key(key) {
            return Err(IoError::data(Stage::Container, format!("entry name {name:?} is not a plain array name")));
        }
        if f.size() > limits.max_array_bytes.saturating_add(limits.max_header_bytes as u64) {
            return Err(IoError::limit(
                Stage::Container,
                format!("entry {name:?} declares {} bytes, over the limit", f.size()),
            ));
        }
        total = total.saturating_add(f.size());
        if total > limits.max_total_bytes {
            return Err(IoError::limit(Stage::Container, "the entries together exceed the total size limit"));
        }
        let cap = limits.max_array_bytes.saturating_add(limits.max_header_bytes as u64 + 16);
        let mut buf = Vec::new();
        (&mut f)
            .take(cap + 1)
            .read_to_end(&mut buf)
            .map_err(|e| IoError::data(Stage::Container, format!("entry {name:?}: {e}")))?;
        if buf.len() as u64 > cap {
            return Err(IoError::limit(Stage::Container, format!("entry {name:?} inflates past the limit")));
        }
        if buf.len() as u64 != f.size() {
            return Err(IoError::data(
                Stage::Container,
                format!("entry {name:?} holds {} bytes, header says {}", buf.len(), f.size()),
            ));
        }
        let arr = parse_npy(&buf, limits).map_err(|mut e| {
            e.msg = format!("array {key:?}: {}", e.msg);
            e
        })?;
        if out.insert(key.to_string(), arr).is_some() {
            return Err(IoError::data(Stage::Container, format!("duplicate array {key:?}")));
        }
    }
    Ok(out)
}

fn u16_at(b: &[u8], i: usize) -> Option<usize> {
    b.get(i..i + 2).map(|s| usize::from(u16::from_le_bytes([s[0], s[1]])))
}
fn u32_at(b: &[u8], i: usize) -> Option<u64> {
    b.get(i..i + 4).map(|s| u64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]])))
}
fn u64_at(b: &[u8], i: usize) -> Option<u64> {
    b.get(i..i + 8).map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// The raw entry names of the central directory, in order (zip32 and zip64), found without the zip crate.
fn central_directory_names(b: &[u8]) -> Result<Vec<Vec<u8>>> {
    let bad = |m: &str| IoError::data(Stage::Container, format!("zip: {m}"));
    let lo = b.len().saturating_sub(22 + 65535);
    let eocd = (lo..b.len().saturating_sub(21))
        .rev()
        .find(|&i| u32_at(b, i) == Some(0x0605_4b50))
        .ok_or_else(|| bad("no end-of-central-directory record"))?;
    let comment = u16_at(b, eocd + 20).ok_or_else(|| bad("truncated end record"))?;
    if eocd + 22 + comment != b.len() {
        return Err(bad(&format!(
            "{} bytes follow the end-of-central-directory record and its comment",
            b.len().saturating_sub(eocd + 22 + comment)
        )));
    }
    let mut count = u16_at(b, eocd + 10).ok_or_else(|| bad("truncated end record"))? as u64;
    let mut cd_size = u32_at(b, eocd + 12).ok_or_else(|| bad("truncated end record"))?;
    let mut cd_off = u32_at(b, eocd + 16).ok_or_else(|| bad("truncated end record"))?;
    if count == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_off == 0xFFFF_FFFF {
        let loc = eocd.checked_sub(20).ok_or_else(|| bad("zip64 locator is missing"))?;
        if u32_at(b, loc) != Some(0x0706_4b50) {
            return Err(bad("zip64 locator is missing"));
        }
        let rec = usize::try_from(u64_at(b, loc + 8).ok_or_else(|| bad("truncated zip64 locator"))?)
            .map_err(|_| bad("zip64 offset"))?;
        if u32_at(b, rec) != Some(0x0606_4b50) {
            return Err(bad("zip64 end record is missing"));
        }
        count = u64_at(b, rec + 32).ok_or_else(|| bad("truncated zip64 end record"))?;
        cd_size = u64_at(b, rec + 40).ok_or_else(|| bad("truncated zip64 end record"))?;
        cd_off = u64_at(b, rec + 48).ok_or_else(|| bad("truncated zip64 end record"))?;
    }
    let (mut i, end) = (
        usize::try_from(cd_off).map_err(|_| bad("central directory offset"))?,
        usize::try_from(cd_off.saturating_add(cd_size)).map_err(|_| bad("central directory size"))?,
    );
    if end > b.len() {
        return Err(bad("central directory runs past the end of the file"));
    }
    let mut names = Vec::new();
    while i < end {
        if u32_at(b, i) != Some(0x0201_4b50) {
            return Err(bad("bad central directory entry"));
        }
        let (n, m, k) =
            (u16_at(b, i + 28).unwrap_or(0), u16_at(b, i + 30).unwrap_or(0), u16_at(b, i + 32).unwrap_or(0));
        let name = b.get(i + 46..i + 46 + n).ok_or_else(|| bad("truncated central directory entry"))?;
        check_local_header(b, i, name)?;
        names.push(name.to_vec());
        i += 46 + n + m + k;
        if names.len() as u64 > count.max(1 << 20) {
            return Err(bad("more central directory entries than the end record says"));
        }
    }
    if names.len() as u64 != count {
        return Err(bad("the end record count disagrees with the central directory"));
    }
    Ok(names)
}

/// The local header of an entry must say what the central directory says (name, method, and the CRC and
/// sizes unless they are deferred or zip64). A flipped byte in one copy of a name is not covered by any
/// CRC; this comparison is what catches it.
fn check_local_header(b: &[u8], cd: usize, name: &[u8]) -> Result<()> {
    let bad = |m: String| IoError::data(Stage::Container, format!("zip: {m}"));
    let shown = String::from_utf8_lossy(name).into_owned();
    let off =
        usize::try_from(u32_at(b, cd + 42).unwrap_or(0xFFFF_FFFF)).map_err(|_| bad("local header offset".into()))?;
    if off == 0xFFFF_FFFF {
        return Ok(()); // zip64 offset: the zip crate resolves it; the name check below cannot be placed
    }
    if u32_at(b, off) != Some(0x0403_4b50) {
        return Err(bad(format!("entry {shown:?}: no local header at offset {off}")));
    }
    let (ln, le) = (u16_at(b, off + 26).unwrap_or(0), u16_at(b, off + 28).unwrap_or(0));
    let lname =
        b.get(off + 30..off + 30 + ln).ok_or_else(|| bad(format!("entry {shown:?}: truncated local header")))?;
    if lname != name {
        return Err(bad(format!("entry {shown:?}: the local header names it {:?}", String::from_utf8_lossy(lname))));
    }
    let _ = le;
    if u16_at(b, off + 8) != u16_at(b, cd + 10) {
        return Err(bad(format!("entry {shown:?}: compression method differs between local and central headers")));
    }
    let deferred = u16_at(b, cd + 8).unwrap_or(0) & 8 != 0 || u16_at(b, off + 6).unwrap_or(0) & 8 != 0;
    let (lc, ls, lu) = (u32_at(b, off + 14), u32_at(b, off + 18), u32_at(b, off + 22));
    let (cc, cs, cu) = (u32_at(b, cd + 16), u32_at(b, cd + 20), u32_at(b, cd + 24));
    let z64 = [ls, lu, cs, cu].contains(&Some(0xFFFF_FFFF));
    if !deferred && !z64 && (lc != cc || ls != cs || lu != cu) {
        return Err(bad(format!("entry {shown:?}: CRC or sizes differ between local and central headers")));
    }
    Ok(())
}

fn le16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn le32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// Write the arrays as an `.npz` image in the fixed layout described in the module docs.
pub fn write_npz(arrays: &BTreeMap<String, NpyArray>) -> Result<Vec<u8>> {
    let mut entries = Vec::with_capacity(arrays.len());
    for (key, arr) in arrays {
        if !is_valid_key(key) {
            return Err(IoError::data(Stage::Write, format!("array name {key:?} is not a plain name")));
        }
        entries.push((format!("{key}.npy"), write_npy(arr)?));
    }
    zip_stored(&entries)
}

/// The fixed zip layout for already serialised entries, in the order given. `write_npz` passes them sorted;
/// the self test uses it to build deliberately broken archives.
pub fn zip_stored(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
    let too_big = || IoError::limit(Stage::Write, "npz does not fit the zip32 layout the writer uses");
    if entries.is_empty() || entries.len() > usize::from(u16::MAX) {
        return Err(IoError::data(Stage::Write, "an npz needs between 1 and 65535 arrays"));
    }
    let mut body: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (name, npy) in entries {
        let size = u32::try_from(npy.len()).map_err(|_| too_big())?;
        let offset = u32::try_from(body.len()).map_err(|_| too_big())?;
        let crc = crc32fast::hash(npy);
        let name_len = u16::try_from(name.len()).map_err(|_| too_big())?;
        le32(&mut body, 0x0403_4b50);
        le16(&mut body, 20);
        le16(&mut body, 0);
        le16(&mut body, 0);
        le16(&mut body, 0);
        le16(&mut body, DOS_DATE_1980_01_01);
        le32(&mut body, crc);
        le32(&mut body, size);
        le32(&mut body, size);
        le16(&mut body, name_len);
        le16(&mut body, 0);
        body.extend_from_slice(name.as_bytes());
        body.extend_from_slice(npy);
        le32(&mut central, 0x0201_4b50);
        le16(&mut central, 20);
        le16(&mut central, 20);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, DOS_DATE_1980_01_01);
        le32(&mut central, crc);
        le32(&mut central, size);
        le32(&mut central, size);
        le16(&mut central, name_len);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le16(&mut central, 0);
        le32(&mut central, 0);
        le32(&mut central, offset);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = u32::try_from(body.len()).map_err(|_| too_big())?;
    let cd_size = u32::try_from(central.len()).map_err(|_| too_big())?;
    let n = entries.len() as u16;
    let mut out = body;
    out.extend_from_slice(&central);
    le32(&mut out, 0x0605_4b50);
    le16(&mut out, 0);
    le16(&mut out, 0);
    le16(&mut out, n);
    le16(&mut out, n);
    le32(&mut out, cd_size);
    le32(&mut out, cd_offset);
    le16(&mut out, 0);
    u32::try_from(out.len()).map_err(|_| too_big())?;
    Ok(out)
}

/// sha256 of bytes as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex(&h.finalize())
}

fn hex(b: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(char::from(D[usize::from(x >> 4)]));
        s.push(char::from(D[usize::from(x & 15)]));
    }
    s
}

/// The canonical content hash of a set of arrays: sha256 over, for each array in name order,
/// `u32 len(name) | name | u32 len(descr) | descr | u32 ndim | u64 dims | u64 len(data) | data`
/// (all integers little endian). It does not depend on the zip container, so a file NumPy wrote and the
/// file `mjbx` writes from it have the same content hash. `tools/npz_interop.py` computes the same value
/// from NumPy arrays.
pub fn content_sha256(arrays: &BTreeMap<String, NpyArray>) -> String {
    let mut h = Sha256::new();
    for (name, a) in arrays {
        h.update((name.len() as u32).to_le_bytes());
        h.update(name.as_bytes());
        h.update((a.descr.len() as u32).to_le_bytes());
        h.update(a.descr.as_bytes());
        h.update((a.shape.len() as u32).to_le_bytes());
        for d in &a.shape {
            h.update((*d as u64).to_le_bytes());
        }
        h.update((a.data.len() as u64).to_le_bytes());
        h.update(&a.data);
    }
    hex(&h.finalize())
}
