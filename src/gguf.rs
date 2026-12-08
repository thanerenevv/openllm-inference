//! GGUF (v2/v3) reader. The file is memory-mapped read-only; tensor data is
//! never copied. Every offset and size read from the file is bounds-checked.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::sync::Arc;

use memmap2::{Advice, Mmap};

use crate::error::{Error, Result};
use crate::quant::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Hard caps so a corrupt header cannot make us allocate absurd amounts of memory.
const MAX_STRING_LEN: u64 = 64 << 20;
const MAX_ARRAY_LEN: u64 = 1 << 26;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KV: u64 = 1 << 20;
const MAX_DIMS: u32 = 4;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            Value::Bool(b) => Some(b as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            _ => self.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => self.as_u64().map(|v| v != 0),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::U8(v) => write!(f, "{v}"),
            Value::I8(v) => write!(f, "{v}"),
            Value::U16(v) => write!(f, "{v}"),
            Value::I16(v) => write!(f, "{v}"),
            Value::U32(v) => write!(f, "{v}"),
            Value::I32(v) => write!(f, "{v}"),
            Value::U64(v) => write!(f, "{v}"),
            Value::I64(v) => write!(f, "{v}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Str(s) => {
                let short: String = s.chars().take(80).collect();
                if short.len() < s.len() {
                    write!(f, "{:?}… ({} chars)", short, s.chars().count())
                } else {
                    write!(f, "{s:?}")
                }
            }
            Value::Array(a) => {
                write!(f, "[")?;
                for (i, v) in a.iter().take(6).enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v}")?;
                }
                if a.len() > 6 {
                    write!(f, ", … ({} items)", a.len())?;
                }
                write!(f, "]")
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dims[0] is the innermost (contiguous) dimension.
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    /// Absolute byte offset in the file.
    pub offset: usize,
    pub size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
}

enum Storage {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Storage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Storage::Mapped(m) => m,
            Storage::Owned(v) => v,
        }
    }
}

pub struct GgufFile {
    pub path: String,
    pub version: u32,
    mmap: Storage,
    pub metadata: Vec<(String, Value)>,
    meta_index: HashMap<String, usize>,
    pub tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::Gguf(format!("unexpected end of file at byte {}", self.pos)))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_LEN {
            return Err(Error::Gguf(format!("string length {len} is too large")));
        }
        let bytes = self.take(len as usize)?;
        // Be lenient: some tokenizers carry invalid UTF-8 in token strings.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err(Error::Gguf("arrays nested too deeply".into()));
                }
                let elem_ty = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY_LEN {
                    return Err(Error::Gguf(format!("array length {n} is too large")));
                }
                // Each element needs at least one byte; reject lengths the file cannot hold.
                if n as usize > self.buf.len() - self.pos {
                    return Err(Error::Gguf(format!("array length {n} exceeds file size")));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(elem_ty, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(Error::Gguf(format!("unknown metadata value type {t}"))),
        })
    }
}

impl GgufFile {
    pub fn open(path: &str) -> Result<Arc<GgufFile>> {
        let io = |source| Error::Io { path: path.to_string(), source };
        let file = File::open(path).map_err(io)?;
        // SAFETY: the file is opened read-only and we never hand out mutable views.
        // If another process truncates the file while it is mapped, reads may fault;
        // that is the accepted risk of mmap-based loading (same as llama.cpp).
        let mmap = unsafe { Mmap::map(&file) }.map_err(io)?;
        Self::parse(path.to_string(), Storage::Mapped(mmap)).map(Arc::new)
    }

    /// Parse a GGUF image held in memory (tests, tools).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Arc<GgufFile>> {
        Self::parse("<memory>".into(), Storage::Owned(bytes)).map(Arc::new)
    }

    fn parse(path: String, mmap: Storage) -> Result<GgufFile> {
        let mut r = Reader { buf: &mmap[..], pos: 0 };
        if r.take(4)? != GGUF_MAGIC {
            return Err(Error::Gguf("bad magic (not a GGUF file)".into()));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(Error::Gguf(format!("unsupported GGUF version {version}")));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
            return Err(Error::Gguf("tensor or metadata count is implausibly large".into()));
        }

        let mut metadata = Vec::with_capacity(n_kv as usize);
        let mut meta_index = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let val = r.value(ty, 0)?;
            meta_index.insert(key.clone(), metadata.len());
            metadata.push((key, val));
        }

        let alignment = meta_index
            .get("general.alignment")
            .and_then(|&i| metadata[i].1.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Gguf(format!("bad alignment {alignment}")));
        }

        struct Raw {
            name: String,
            dims: Vec<usize>,
            ty: u32,
            rel: u64,
        }
        let mut raws = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()?;
            if nd == 0 || nd > MAX_DIMS {
                return Err(Error::Gguf(format!("tensor '{name}' has {nd} dimensions")));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                let d = r.u64()?;
                if d == 0 || d > (1u64 << 40) {
                    return Err(Error::Gguf(format!("tensor '{name}' has bad dimension {d}")));
                }
                dims.push(d as usize);
            }
            let ty = r.u32()?;
            let rel = r.u64()?;
            raws.push(Raw { name, dims, ty, rel });
        }

        let data_start = (r.pos as u64).div_ceil(alignment) * alignment;
        let file_len = mmap.len() as u64;

        let mut tensors = Vec::with_capacity(raws.len());
        let mut tensor_index = HashMap::new();
        for raw in raws {
            let ty = GgmlType::from_id(raw.ty).ok_or_else(|| Error::UnsupportedType {
                tensor: raw.name.clone(),
                ty: format!("ggml type id {}", raw.ty),
            })?;
            let n_elem = raw
                .dims
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| Error::Gguf(format!("tensor '{}' is too large", raw.name)))?;
            if raw.dims[0] % ty.block_size() != 0 {
                return Err(Error::Gguf(format!(
                    "tensor '{}' row length {} is not a multiple of the {} block size {}",
                    raw.name,
                    raw.dims[0],
                    ty.name(),
                    ty.block_size()
                )));
            }
            let size = n_elem / ty.block_size() * ty.block_bytes();
            if raw.rel % alignment != 0 {
                return Err(Error::Gguf(format!("tensor '{}' is not aligned", raw.name)));
            }
            let offset = data_start
                .checked_add(raw.rel)
                .filter(|&o| o.checked_add(size as u64).is_some_and(|e| e <= file_len))
                .ok_or_else(|| {
                    Error::Gguf(format!("tensor '{}' data lies outside the file (truncated download?)", raw.name))
                })?;
            if tensor_index.insert(raw.name.clone(), tensors.len()).is_some() {
                return Err(Error::Gguf(format!("duplicate tensor '{}'", raw.name)));
            }
            tensors.push(TensorInfo { name: raw.name, dims: raw.dims, ty, offset: offset as usize, size });
        }

        Ok(GgufFile { path, version, mmap, metadata, meta_index, tensors, tensor_index })
    }

    /// Hint the kernel to start paging the weights in.
    pub fn prefetch(&self) {
        if let Storage::Mapped(m) = &self.mmap {
            let _ = m.advise(Advice::WillNeed);
        }
    }

    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).map(|&i| &self.metadata[i].1)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }

    pub fn req_str(&self, key: &str) -> Result<&str> {
        self.get_str(key).ok_or_else(|| Error::MissingKey(key.into()))
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }

    pub fn req_usize(&self, key: &str) -> Result<usize> {
        self.get_u64(key).map(|v| v as usize).ok_or_else(|| Error::MissingKey(key.into()))
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f64()).map(|v| v as f32)
    }

    pub fn architecture(&self) -> Result<&str> {
        self.req_str("general.architecture")
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// The raw bytes of a tensor, borrowed from the mmap.
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        // Offsets were bounds-checked in `parse`.
        &self.mmap[t.offset..t.offset + t.size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_str(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    /// A small valid GGUF: two metadata keys, one 2x32 F32 tensor and one Q8_0 tensor.
    fn tiny_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // kv
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "test");
        put_str(&mut b, "test.list");
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for v in [1u32, 2, 3] {
            b.extend(v.to_le_bytes());
        }
        put_str(&mut b, "a");
        b.extend(2u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes());
        put_str(&mut b, "b");
        b.extend(1u32.to_le_bytes());
        b.extend(64u64.to_le_bytes());
        b.extend(8u32.to_le_bytes()); // Q8_0
        b.extend(256u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend(std::iter::repeat_n(0u8, 256 + 2 * 34));
        b
    }

    #[test]
    fn parses_valid_file() {
        let f = GgufFile::from_bytes(tiny_gguf()).unwrap();
        assert_eq!(f.architecture().unwrap(), "test");
        assert_eq!(f.tensor("a").unwrap().dims, vec![32, 2]);
        assert_eq!(f.tensor("b").unwrap().size, 68);
        assert_eq!(f.get("test.list").unwrap().as_array().unwrap().len(), 3);
    }

    #[test]
    fn truncation_never_panics() {
        let full = tiny_gguf();
        for n in 0..full.len() {
            let r = GgufFile::from_bytes(full[..n].to_vec());
            assert!(r.is_err(), "truncated to {n} bytes should fail");
        }
    }

    #[test]
    fn corruption_never_panics() {
        let full = tiny_gguf();
        let mut seed = 99u64;
        for i in 0..full.len() {
            for _ in 0..8 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mut b = full.clone();
                b[i] = seed as u8;
                // Must return Ok or Err; a panic fails the test.
                let _ = GgufFile::from_bytes(b);
            }
        }
    }
}
