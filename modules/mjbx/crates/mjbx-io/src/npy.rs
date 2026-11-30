//! `.npy` reader and writer (NumPy format 1.0, 2.0 and 3.0 on read; 1.0 on write).
//!
//! Only plain little-endian numeric, bool and unicode dtypes are supported. Object arrays (pickles),
//! structured dtypes, big-endian data and Fortran order are refused with an explicit error. The data
//! length must match the header exactly: a short payload is "truncated", a long one is "trailing bytes".

use crate::error::{IoError, Result, Stage};
use crate::limits::Limits;

const MAGIC: &[u8; 6] = b"\x93NUMPY";
const ALIGN: usize = 64;
const QUOTE: u8 = 39;

/// A dtype of an array that `mjbx` reads, writes or carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `<f8`
    F64,
    /// `<i8`
    I64,
    /// `|b1`
    Bool,
    /// `<U<n>` (UTF-32 little endian, `n` characters)
    Str(usize),
    /// A fixed-width numeric type that is carried verbatim but never interpreted.
    Other(usize),
}

/// Parse a dtype string; returns the kind and the item size in bytes.
pub fn parse_descr(descr: &str) -> Result<(Kind, usize)> {
    let unsupported = |d: &str| IoError::unsupported(Stage::Container, format!("dtype {d:?} is not supported"));
    match descr {
        "<f8" => Ok((Kind::F64, 8)),
        "<i8" => Ok((Kind::I64, 8)),
        "|b1" => Ok((Kind::Bool, 1)),
        "<f4" | "<i4" | "<u4" => Ok((Kind::Other(4), 4)),
        "<u8" => Ok((Kind::Other(8), 8)),
        "<i2" | "<u2" => Ok((Kind::Other(2), 2)),
        "|i1" | "|u1" => Ok((Kind::Other(1), 1)),
        d if d.starts_with("<U") => {
            let digits = &d[2..];
            if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(unsupported(d));
            }
            let n: usize = digits.parse().map_err(|_| unsupported(d))?;
            if n > 4096 {
                return Err(unsupported(d));
            }
            Ok((Kind::Str(n), 4 * n))
        }
        d if d.starts_with('>') => Err(IoError::unsupported(
            Stage::Container,
            format!("dtype {d:?} is big-endian; only little-endian data is read"),
        )),
        d if d.contains('O') => Err(IoError::unsupported(
            Stage::Container,
            format!("dtype {d:?} is an object array; pickled data is never read"),
        )),
        d => Err(unsupported(d)),
    }
}

/// One array: dtype string, shape and the raw little-endian C-order bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpyArray {
    /// NumPy `descr`, for example `<f8`.
    pub descr: String,
    /// Dimensions; empty for a scalar.
    pub shape: Vec<usize>,
    /// Raw bytes, `product(shape) * itemsize` of them.
    pub data: Vec<u8>,
}

fn product(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
}

impl NpyArray {
    /// Number of elements (1 for a scalar).
    pub fn len(&self) -> usize {
        product(&self.shape).unwrap_or(0)
    }

    /// True when the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_new(descr: &str, shape: &[usize], data: Vec<u8>) -> Result<NpyArray> {
        let (_, item) = parse_descr(descr)?;
        let n = product(shape).ok_or_else(|| IoError::data(Stage::Write, "array shape overflows"))?;
        let want = n.checked_mul(item).ok_or_else(|| IoError::data(Stage::Write, "array size overflows"))?;
        if data.len() != want {
            return Err(IoError::data(Stage::Write, format!("{} bytes for shape {shape:?} of {descr}", data.len())));
        }
        Ok(NpyArray { descr: descr.to_string(), shape: shape.to_vec(), data })
    }

    /// A float64 array.
    pub fn from_f64(shape: &[usize], v: &[f64]) -> Result<NpyArray> {
        let mut data = Vec::with_capacity(v.len() * 8);
        for x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        NpyArray::check_new("<f8", shape, data)
    }

    /// An int64 array.
    pub fn from_i64(shape: &[usize], v: &[i64]) -> Result<NpyArray> {
        let mut data = Vec::with_capacity(v.len() * 8);
        for x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        NpyArray::check_new("<i8", shape, data)
    }

    /// A bool array.
    pub fn from_bool(shape: &[usize], v: &[bool]) -> Result<NpyArray> {
        NpyArray::check_new("|b1", shape, v.iter().map(|&b| u8::from(b)).collect())
    }

    /// A 1-D unicode array whose width is the longest string (at least 1).
    pub fn from_strings(v: &[String]) -> Result<NpyArray> {
        let w = v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1);
        let mut data = Vec::with_capacity(v.len() * w * 4);
        for s in v {
            let mut k = 0;
            for c in s.chars() {
                if c == '\0' {
                    return Err(IoError::data(Stage::Write, "string contains NUL"));
                }
                data.extend_from_slice(&(c as u32).to_le_bytes());
                k += 1;
            }
            data.resize(data.len() + (w - k) * 4, 0);
        }
        NpyArray::check_new(&format!("<U{w}"), &[v.len()], data)
    }

    fn expect(&self, descr: &str) -> Result<()> {
        if self.descr != descr {
            return Err(IoError::data(Stage::Structure, format!("dtype {} where {descr} is required", self.descr)));
        }
        Ok(())
    }

    /// Read as float64.
    pub fn f64s(&self) -> Result<Vec<f64>> {
        self.expect("<f8")?;
        Ok(self.data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect())
    }

    /// Read as int64.
    pub fn i64s(&self) -> Result<Vec<i64>> {
        self.expect("<i8")?;
        Ok(self.data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
    }

    /// Read as bool; a byte other than 0 or 1 is an error.
    pub fn bools(&self) -> Result<Vec<bool>> {
        self.expect("|b1")?;
        self.data
            .iter()
            .enumerate()
            .map(|(i, &b)| match b {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(IoError::data(Stage::Structure, format!("bool array holds byte {b} at element {i}"))),
            })
            .collect()
    }

    /// Read a unicode array as strings (trailing NULs trimmed, invalid scalar values refused).
    pub fn strings(&self) -> Result<Vec<String>> {
        let (kind, item) = parse_descr(&self.descr)?;
        let Kind::Str(w) = kind else {
            return Err(IoError::data(
                Stage::Structure,
                format!("dtype {} where a unicode array is required", self.descr),
            ));
        };
        let mut out = Vec::new();
        for (i, el) in self.data.chunks_exact(item).enumerate() {
            let mut cps = Vec::with_capacity(w);
            for c in el.as_chunks::<4>().0 {
                cps.push(u32::from_le_bytes(*c));
            }
            while cps.last() == Some(&0) {
                cps.pop();
            }
            let mut s = String::new();
            for cp in cps {
                let ch = char::from_u32(cp).filter(|&c| c != '\0').ok_or_else(|| {
                    IoError::data(Stage::Structure, format!("string element {i} holds code point {cp:#x}"))
                })?;
                s.push(ch);
            }
            out.push(s);
        }
        Ok(out)
    }
}

/// Parse one `.npy` file image.
pub fn parse_npy(bytes: &[u8], limits: &Limits) -> Result<NpyArray> {
    let bad = |m: String| IoError::data(Stage::Container, m);
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(bad("not an npy file (bad magic)".into()));
    }
    let (major, minor) = (bytes[6], bytes[7]);
    let (hlen, start) = match (major, minor) {
        (1, 0) => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10usize),
        (2, 0) | (3, 0) => {
            if bytes.len() < 12 {
                return Err(bad("npy header is truncated".into()));
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
        }
        _ => {
            return Err(IoError::unsupported(Stage::Container, format!("npy format version {major}.{minor}")));
        }
    };
    if hlen > limits.max_header_bytes {
        return Err(IoError::limit(Stage::Container, format!("npy header of {hlen} bytes exceeds the limit")));
    }
    let end = start.checked_add(hlen).ok_or_else(|| bad("npy header length overflows".into()))?;
    if bytes.len() < end {
        return Err(bad("npy header is truncated".into()));
    }
    let header = &bytes[start..end];
    if !header.is_ascii() {
        return Err(bad("npy header holds non-ASCII bytes".into()));
    }
    let header = std::str::from_utf8(header).map_err(|_| bad("npy header is not text".into()))?;
    if !header.ends_with('\n') {
        return Err(bad("npy header does not end with a newline".into()));
    }
    let (descr, fortran, shape) = parse_header(header)?;
    if fortran {
        return Err(IoError::unsupported(Stage::Container, "fortran_order arrays are not read"));
    }
    if shape.len() > limits.max_ndim {
        return Err(IoError::limit(Stage::Container, format!("array rank {} exceeds the limit", shape.len())));
    }
    let (_, item) = parse_descr(&descr)?;
    let n = product(&shape).ok_or_else(|| bad("array shape overflows".into()))?;
    let want = n.checked_mul(item).ok_or_else(|| bad("array size overflows".into()))?;
    if want as u64 > limits.max_array_bytes {
        return Err(IoError::limit(Stage::Container, format!("array of {want} bytes exceeds the limit")));
    }
    let payload = &bytes[end..];
    if payload.len() < want {
        return Err(bad(format!("npy payload is truncated: {} of {want} bytes", payload.len())));
    }
    if payload.len() > want {
        return Err(bad(format!("npy payload has {} trailing bytes", payload.len() - want)));
    }
    Ok(NpyArray { descr, shape, data: payload.to_vec() })
}

fn parse_header(h: &str) -> Result<(String, bool, Vec<usize>)> {
    let bad = |m: &str| IoError::data(Stage::Container, format!("npy header: {m}"));
    let b = h.as_bytes();
    let mut i = 0;
    let ws = |i: &mut usize| {
        while *i < b.len() && (b[*i] == b' ' || b[*i] == b'\n' || b[*i] == b'\t') {
            *i += 1;
        }
    };
    let string = |i: &mut usize| -> Result<String> {
        let q = *b.get(*i).ok_or_else(|| bad("string expected"))?;
        if q != QUOTE && q != b'"' {
            return Err(bad("string expected"));
        }
        *i += 1;
        let s = *i;
        while *i < b.len() && b[*i] != q {
            if b[*i] == b'\\' {
                return Err(bad("escape sequences are not supported"));
            }
            *i += 1;
        }
        if *i >= b.len() {
            return Err(bad("unterminated string"));
        }
        let out = h[s..*i].to_string();
        *i += 1;
        Ok(out)
    };
    ws(&mut i);
    if b.get(i) != Some(&b'{') {
        return Err(bad("dict expected"));
    }
    i += 1;
    let (mut descr, mut fortran, mut shape) = (None, None, None);
    loop {
        ws(&mut i);
        match b.get(i) {
            Some(b'}') => {
                i += 1;
                break;
            }
            Some(_) => {}
            None => return Err(bad("unterminated dict")),
        }
        let key = string(&mut i)?;
        ws(&mut i);
        if b.get(i) != Some(&b':') {
            return Err(bad("':' expected"));
        }
        i += 1;
        ws(&mut i);
        match key.as_str() {
            "descr" => {
                if descr.is_some() {
                    return Err(bad("duplicate key 'descr'"));
                }
                if b.get(i) == Some(&b'[') || b.get(i) == Some(&b'(') {
                    return Err(IoError::unsupported(Stage::Container, "structured dtypes are not read"));
                }
                descr = Some(string(&mut i)?);
            }
            "fortran_order" => {
                if fortran.is_some() {
                    return Err(bad("duplicate key 'fortran_order'"));
                }
                if h[i..].starts_with("True") {
                    fortran = Some(true);
                    i += 4;
                } else if h[i..].starts_with("False") {
                    fortran = Some(false);
                    i += 5;
                } else {
                    return Err(bad("True or False expected"));
                }
            }
            "shape" => {
                if shape.is_some() {
                    return Err(bad("duplicate key 'shape'"));
                }
                if b.get(i) != Some(&b'(') {
                    return Err(bad("'(' expected"));
                }
                i += 1;
                let mut dims = Vec::new();
                loop {
                    ws(&mut i);
                    match b.get(i) {
                        Some(b')') => {
                            i += 1;
                            break;
                        }
                        Some(c) if c.is_ascii_digit() => {
                            let s = i;
                            while i < b.len() && b[i].is_ascii_digit() {
                                i += 1;
                            }
                            let d: usize = h[s..i].parse().map_err(|_| bad("dimension overflows"))?;
                            dims.push(d);
                            ws(&mut i);
                            match b.get(i) {
                                Some(b',') => i += 1,
                                Some(b')') => {}
                                _ => return Err(bad("',' or ')' expected in shape")),
                            }
                        }
                        _ => return Err(bad("bad shape tuple")),
                    }
                }
                shape = Some(dims);
            }
            other => return Err(bad(&format!("unknown key {other:?}"))),
        }
        ws(&mut i);
        if b.get(i) == Some(&b',') {
            i += 1;
        }
    }
    ws(&mut i);
    if i != b.len() {
        return Err(bad("data after the dict"));
    }
    match (descr, fortran, shape) {
        (Some(d), Some(f), Some(s)) => Ok((d, f, s)),
        _ => Err(bad("one of 'descr', 'fortran_order', 'shape' is missing")),
    }
}

/// Serialise to `.npy` format 1.0 with the same header text and 64-byte alignment as NumPy writes.
pub fn write_npy(a: &NpyArray) -> Result<Vec<u8>> {
    let (_, item) = parse_descr(&a.descr)?;
    let n = product(&a.shape).ok_or_else(|| IoError::data(Stage::Write, "array shape overflows"))?;
    if n.checked_mul(item) != Some(a.data.len()) {
        return Err(IoError::data(Stage::Write, "array data does not match its shape"));
    }
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!("({})", a.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}", a.descr);
    let hlen = header.len() + 1;
    let pad = ALIGN - ((10 + hlen) % ALIGN);
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let hl = u16::try_from(header.len()).map_err(|_| IoError::limit(Stage::Write, "npy header exceeds format 1.0"))?;
    let mut out = Vec::with_capacity(10 + header.len() + a.data.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&hl.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&a.data);
    Ok(out)
}
