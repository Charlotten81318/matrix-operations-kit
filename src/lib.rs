//! Fixed-size matrix operations for small square matrices.
//!
//! This crate provides multiplication, transpose, and determinant for a
//! single concrete matrix type: [`Matrix`] wraps a `[[f64; 3]; 3]`.
//! Keeping the size fixed lets the compiler unroll the loops and keeps the
//! API free of heap allocation, which is the whole point: small matrices are
//! common in graphics and physics, and dynamically sized storage is pure
//! overhead there.
//!
//! The trade-off is explicit: you get exactly one size. If you need 4x4 or
//! arbitrary sizes, this crate is not for you. The determinant is computed
//! by cofactor expansion along the first row, which is exact for 3x3 and
//! avoids the numerical noise of a general LU decomposition.

/// A 3x3 matrix of `f64` values stored in row-major order.
///
/// Row-major means `data[row][column]`. This matches the order in which
/// matrices are written in math notation, so construction from literals is
/// readable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix {
    data: [[f64; 3]; 3],
}

impl Matrix {
    /// Builds a matrix from a row-major array.
    ///
    /// The argument is taken by value because `[[f64; 3]; 3]` is `Copy`;
    /// passing a reference would only add a dereference.
    pub fn new(data: [[f64; 3]; 3]) -> Self {
        Matrix { data }
    }

    /// Returns the identity matrix.
    pub fn identity() -> Self {
        Matrix {
            data: [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
        }
    }

    /// Returns the value at `row`, `column`.
    ///
    /// Panics if either index is out of bounds, matching normal slice
    /// indexing behaviour.
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.data[row][column]
    }

    /// Returns the transpose: element `(i, j)` becomes `(j, i)`.
    pub fn transpose(&self) -> Matrix {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[j][i] = self.data[i][j];
            }
        }
        Matrix { data: out }
    }

    /// Multiplies two matrices.
    ///
    /// The loops are written in the order `i, k, j` rather than `i, j, k`
    /// so that the inner loop walks both matrices contiguously in memory.
    /// For 3x3 this is a micro-optimisation, but it also makes the index
    /// arithmetic easier to read.
    pub fn mul(&self, rhs: &Matrix) -> Matrix {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let a = self.data[i][k];
                for j in 0..3 {
                    out[i][j] += a * rhs.data[k][j];
                }
            }
        }
        Matrix { data: out }
    }

    /// Computes the determinant by cofactor expansion along the first row.
    ///
    /// For a 3x3 matrix this is three 2x2 determinants, which is cheaper
    /// and more accurate than a general elimination routine. The result is
    /// exact for matrices whose entries are small integers.
    pub fn determinant(&self) -> f64 {
        let d = &self.data;
        d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1])
            - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0])
            + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(got: f64, want: f64) {
        let eps = 1e-9;
        assert!(
            (got - want).abs() < eps,
            "expected {want}, got {got}"
        );
    }

    #[test]
    fn identity_is_multiplicative_unit() {
        let a = Matrix::new([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        let i = Matrix::identity();
        assert_eq!(a.mul(&i), a);
        assert_eq!(i.mul(&a), a);
    }

    #[test]
    fn multiplication_matches_hand_computed_example() {
        let a = Matrix::new([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        let b = Matrix::new([
            [9.0, 8.0, 7.0],
            [6.0, 5.0, 4.0],
            [3.0, 2.0, 1.0],
        ]);
        let c = a.mul(&b);
        assert_close(c.get(0, 0), 30.0);
        assert_close(c.get(0, 1), 24.0);
        assert_close(c.get(0, 2), 18.0);
        assert_close(c.get(1, 0), 84.0);
        assert_close(c.get(1, 1), 69.0);
        assert_close(c.get(1, 2), 54.0);
        assert_close(c.get(2, 0), 138.0);
        assert_close(c.get(2, 1), 114.0);
        assert_close(c.get(2, 2), 90.0);
    }

    #[test]
    fn transpose_is_its_own_inverse() {
        let a = Matrix::new([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        let t = a.transpose();
        assert_close(t.get(0, 1), 4.0);
        assert_close(t.get(1, 0), 2.0);
        assert_close(t.get(2, 0), 3.0);
        assert_eq!(t.transpose(), a);
    }

    #[test]
    fn transpose_of_identity_is_identity() {
        assert_eq!(Matrix::identity().transpose(), Matrix::identity());
    }

    #[test]
    fn determinant_of_identity_is_one() {
        assert_close(Matrix::identity().determinant(), 1.0);
    }

    #[test]
    fn determinant_of_singular_matrix_is_zero() {
        // Rows are linearly dependent, so the determinant must vanish.
        let a = Matrix::new([
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        assert_close(a.determinant(), 0.0);
    }

    #[test]
    fn determinant_of_upper_triangular_is_product_of_diagonal() {
        let a = Matrix::new([
            [2.0, 1.0, 1.0],
            [0.0, 3.0, 1.0],
            [0.0, 0.0, 4.0],
        ]);
        assert_close(a.determinant(), 24.0);
    }

    #[test]
    fn determinant_of_negative_entries() {
        // det = -1 * (1*1 - 0*0) - 0 + 0 = -1
        let a = Matrix::new([
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert_close(a.determinant(), -1.0);
    }

    #[test]
    fn multiplication_is_not_commutative_in_general() {
        let a = Matrix::new([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]);
        let b = Matrix::new([
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        assert_ne!(a.mul(&b), b.mul(&a));
    }

    #[test]
    fn zero_matrix_has_zero_determinant() {
        let z = Matrix::new([[0.0; 3]; 3]);
        assert_close(z.determinant(), 0.0);
    }
}
