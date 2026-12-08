//! Weight matrices: typed views over memory-mapped (or repacked, owned) bytes.

use std::any::Any;
use std::sync::Arc;

use crate::quant::GgmlType;

/// A 2-D weight matrix, `rows x cols`, stored row-major in its GGML block format.
/// (In GGUF terms: dims = [cols, rows].) Borrowing is enforced by keeping the
/// backing storage (the mmapped file) alive through `_keep`.
#[derive(Clone)]
pub struct Weight {
    pub name: String,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    ptr: *const u8,
    row_bytes: usize,
    _keep: Arc<dyn Any + Send + Sync>,
}

// SAFETY: the bytes behind `ptr` are immutable for the lifetime of `_keep`.
unsafe impl Send for Weight {}
unsafe impl Sync for Weight {}

impl Weight {
    /// `data` must stay valid and unchanged for as long as `keep` is alive.
    pub fn new(
        name: String,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        data: &[u8],
        keep: Arc<dyn Any + Send + Sync>,
    ) -> Weight {
        let row_bytes = ty.row_bytes(cols);
        assert_eq!(data.len(), row_bytes * rows, "weight '{name}' byte size mismatch");
        Weight { name, ty, rows, cols, ptr: data.as_ptr(), row_bytes, _keep: keep }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(r < self.rows);
        // SAFETY: bounds checked above; storage kept alive by `_keep`.
        unsafe { std::slice::from_raw_parts(self.ptr.add(r * self.row_bytes), self.row_bytes) }
    }

    /// Rows `r0..r1` as one contiguous slice.
    #[inline]
    pub fn rows_slice(&self, r0: usize, r1: usize) -> &[u8] {
        assert!(r0 <= r1 && r1 <= self.rows);
        unsafe { std::slice::from_raw_parts(self.ptr.add(r0 * self.row_bytes), (r1 - r0) * self.row_bytes) }
    }

    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows
    }

    /// Dequantize one row to f32 (used for embedding lookups).
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        crate::quant::dequantize_row(self.ty, self.row(r), &mut out[..self.cols]);
    }
}

impl std::fmt::Debug for Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Weight({} {} {}x{})", self.name, self.ty.name(), self.rows, self.cols)
    }
}
