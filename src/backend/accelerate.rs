//! Apple Accelerate SGEMM (runs on the matrix coprocessor). Used for prompt
//! processing, where many tokens share each weight and compute dominates.

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

pub const AVAILABLE: bool = cfg!(target_os = "macos");

/// `c[i][j] = sum_k a[i][k] * b[j][k]` for `i < m`, `j < n`: A is `m x k`
/// (stride `lda`), B is `n x k` (stride `ldb`), C is `m x n` (stride `ldc`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_abt(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize) {
    gemm(true, m, n, k, a, lda, b, ldb, c, ldc)
}

/// `c[i][j] = sum_k a[i][k] * b[k][j]`: A is `m x k`, B is `k x n` (stride `ldb`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_ab(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize) {
    gemm(false, m, n, k, a, lda, b, ldb, c, ldc)
}

#[allow(clippy::too_many_arguments)]
fn gemm(bt: bool, m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize) {
    assert!(m > 0 && n > 0 && k > 0);
    assert!(lda >= k && ldc >= n);
    assert!(a.len() >= (m - 1) * lda + k && c.len() >= (m - 1) * ldc + n);
    if bt {
        assert!(ldb >= k && b.len() >= (n - 1) * ldb + k);
    } else {
        assert!(ldb >= n && b.len() >= (k - 1) * ldb + n);
    }
    assert!(m <= i32::MAX as usize && n <= i32::MAX as usize && k <= i32::MAX as usize && ldc <= i32::MAX as usize);
    #[cfg(target_os = "macos")]
    // SAFETY: dimensions and buffer extents were checked above.
    unsafe {
        const ROW_MAJOR: i32 = 101;
        const NO_TRANS: i32 = 111;
        const TRANS: i32 = 112;
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            if bt { TRANS } else { NO_TRANS },
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            0.0,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f32;
            for l in 0..k {
                s += a[i * lda + l] * if bt { b[j * ldb + l] } else { b[l * ldb + j] };
            }
            c[i * ldc + j] = s;
        }
    }
}
