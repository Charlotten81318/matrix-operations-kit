# matrix-operations-kit

Fixed-size 3x3 matrix multiplication, transpose, and determinant for `f64` values.

```rust
use matrix_operations_kit::Matrix;

let a = Matrix::new([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
]);
let b = Matrix::identity();

let product = a.mul(&b);
assert_eq!(product, a);

let transposed = a.transpose();
assert_eq!(transposed.get(0, 1), 4.0);

let det = a.determinant();
assert!(det.abs() < 1e-9); // singular, rows are dependent
```

## Why this exists

Small matrices show up constantly in graphics, physics, and robotics, where
allocation and dynamic sizing are pure overhead. This crate fixes the size at
3x3 and stores the data inline in a `[[f64; 3]; 3]`, so a `Matrix` is `Copy`,
lives on the stack, and can be passed by value without a heap round-trip.

The trade-off is deliberate: you cannot build a 4x4 or an arbitrarily sized
matrix with this type. If you need that, a general linear algebra crate is the
right tool. Here, the fixed size lets the determinant use cofactor expansion
along the first row, which is exact for the small integer-valued matrices that
come up in practice and avoids the numerical noise of a general elimination.

## The awkward edge

`Matrix::get` and the internal indexing panic on out-of-bounds indices, the
same way slice indexing does. That is intentional: this is a fixed-size type,
so an out-of-range index is a programming error rather than a recoverable
condition. If you are writing code that might compute an index from user
input, bounds-check it yourself before calling `get`.

## API

- `Matrix::new(data: [[f64; 3]; 3]) -> Matrix`
- `Matrix::identity() -> Matrix`
- `Matrix::get(&self, row: usize, column: usize) -> f64`
- `Matrix::transpose(&self) -> Matrix`
- `Matrix::mul(&self, rhs: &Matrix) -> Matrix`
- `Matrix::determinant(&self) -> f64`
