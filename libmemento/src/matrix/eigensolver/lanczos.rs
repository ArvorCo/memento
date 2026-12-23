//! Deterministic Lanczos eigensolver for sparse symmetric matrices.
//!
//! Retrieval depends on learned eigenvectors, so using a random starting vector
//! makes rankings drift between identical runs. This implementation uses a
//! deterministic SplitMix64 start sequence, full reorthogonalization, stable
//! eigenpair ordering, and canonical eigenvector signs.

use super::EigenSolver;
use crate::matrix::eigen::EigenDecomposition;
use crate::matrix::error::{Result, SemanticMatrixError};
use nalgebra::{DMatrix, DVector};
use nalgebra_sparse::CsrMatrix;
use sprs::CsMat;

/// Sparse top-k eigensolver with deterministic initialization.
pub struct LanczosEigenSolver {
    tolerance: f64,
}

impl LanczosEigenSolver {
    pub fn new() -> Self {
        Self { tolerance: 1e-10 }
    }

    fn convert_to_nalgebra_sparse(&self, matrix: &CsMat<f64>) -> Result<CsrMatrix<f64>> {
        let (rows, cols) = matrix.shape();
        CsrMatrix::try_from_csr_data(
            rows,
            cols,
            matrix.indptr().raw_storage().to_vec(),
            matrix.indices().to_vec(),
            matrix.data().to_vec(),
        )
        .map_err(|error| {
            SemanticMatrixError::EigenDecompositionFailed(format!(
                "failed to convert sparse matrix for Lanczos: {error}"
            ))
        })
    }

    fn decompose_sparse(&self, matrix: &CsrMatrix<f64>, k: usize) -> Result<EigenDecomposition> {
        let dimension = matrix.nrows();
        if dimension != matrix.ncols() {
            return Err(SemanticMatrixError::EigenDecompositionFailed(
                "Lanczos requires a square matrix".to_string(),
            ));
        }
        let iterations = k.min(dimension);
        if iterations == 0 {
            return Err(SemanticMatrixError::EigenDecompositionFailed(
                "Lanczos requires at least one component".to_string(),
            ));
        }

        let mut basis = DMatrix::<f64>::zeros(dimension, iterations);
        let mut alpha = DVector::<f64>::zeros(iterations);
        let mut beta = DVector::<f64>::zeros(iterations.saturating_sub(1));
        let mut current = deterministic_unit_vector(dimension, 0);
        let mut previous = DVector::<f64>::zeros(dimension);
        let mut previous_beta = 0.0;

        for column in 0..iterations {
            basis.set_column(column, &current);
            let mut residual = matrix * &current;
            alpha[column] = current.dot(&residual);
            residual -= &current * alpha[column];
            if column > 0 {
                residual -= &previous * previous_beta;
            }

            // Full double reorthogonalization keeps the Krylov basis stable for
            // clustered eigenvalues and long memory graphs.
            for _ in 0..2 {
                for prior in 0..=column {
                    let vector = basis.column(prior);
                    let projection = vector.dot(&residual);
                    residual -= vector * projection;
                }
            }

            if column + 1 == iterations {
                break;
            }

            let norm = residual.norm();
            previous = current;
            if norm > self.tolerance {
                beta[column] = norm;
                previous_beta = norm;
                current = residual / norm;
            } else {
                beta[column] = 0.0;
                previous_beta = 0.0;
                current = deterministic_orthogonal_vector(
                    dimension,
                    column + 1,
                    &basis,
                    column + 1,
                    self.tolerance,
                )?;
            }
        }

        let mut tridiagonal = DMatrix::<f64>::zeros(iterations, iterations);
        for index in 0..iterations {
            tridiagonal[(index, index)] = alpha[index];
            if index + 1 < iterations {
                tridiagonal[(index, index + 1)] = beta[index];
                tridiagonal[(index + 1, index)] = beta[index];
            }
        }

        let decomposition = tridiagonal.symmetric_eigen();
        let mut order = decomposition
            .eigenvalues
            .iter()
            .copied()
            .enumerate()
            .collect::<Vec<_>>();
        order.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });

        let eigenvalues = DVector::from_iterator(iterations, order.iter().map(|(_, value)| *value));
        let mut ritz_vectors = DMatrix::<f64>::zeros(iterations, iterations);
        for (target, (source, _)) in order.iter().enumerate() {
            ritz_vectors.set_column(target, &decomposition.eigenvectors.column(*source));
        }
        let mut eigenvectors = basis * ritz_vectors;
        canonicalize_eigenvector_signs(&mut eigenvectors);

        EigenDecomposition::new(eigenvectors, eigenvalues)
    }
}

impl EigenSolver for LanczosEigenSolver {
    fn decompose(&self, matrix: &CsMat<f64>, k: usize) -> Result<EigenDecomposition> {
        let matrix = self.convert_to_nalgebra_sparse(matrix)?;
        self.decompose_sparse(&matrix, k)
    }

    fn name(&self) -> &str {
        "DeterministicLanczos"
    }

    fn is_suitable(&self, nnz: usize, vocabulary_size: usize) -> bool {
        let density = nnz as f64 / (vocabulary_size * vocabulary_size).max(1) as f64;
        density < 0.1 && vocabulary_size >= 1_000
    }
}

impl Default for LanczosEigenSolver {
    fn default() -> Self {
        Self::new()
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn deterministic_unit_vector(dimension: usize, stream: usize) -> DVector<f64> {
    let mut state = 0x6a09_e667_f3bc_c909u64 ^ (stream as u64).wrapping_mul(0x9e37_79b9);
    let mut vector = DVector::from_fn(dimension, |_, _| {
        let bits = splitmix64(&mut state) >> 11;
        (bits as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    });
    let norm = vector.norm();
    if norm > f64::EPSILON {
        vector /= norm;
    } else if dimension > 0 {
        vector[stream % dimension] = 1.0;
    }
    vector
}

fn deterministic_orthogonal_vector(
    dimension: usize,
    stream: usize,
    basis: &DMatrix<f64>,
    basis_columns: usize,
    tolerance: f64,
) -> Result<DVector<f64>> {
    for attempt in 0..dimension.max(8) {
        let mut candidate = deterministic_unit_vector(dimension, stream + attempt);
        for _ in 0..2 {
            for column in 0..basis_columns {
                let vector = basis.column(column);
                let projection = vector.dot(&candidate);
                candidate -= vector * projection;
            }
        }
        let norm = candidate.norm();
        if norm > tolerance {
            return Ok(candidate / norm);
        }
    }
    Err(SemanticMatrixError::EigenDecompositionFailed(
        "could not construct a deterministic orthogonal Lanczos vector".to_string(),
    ))
}

fn canonicalize_eigenvector_signs(eigenvectors: &mut DMatrix<f64>) {
    for column in 0..eigenvectors.ncols() {
        let pivot = (0..eigenvectors.nrows()).max_by(|left, right| {
            eigenvectors[(*left, column)]
                .abs()
                .total_cmp(&eigenvectors[(*right, column)].abs())
                .then_with(|| right.cmp(left))
        });
        if pivot.is_some_and(|row| eigenvectors[(row, column)] < 0.0) {
            for row in 0..eigenvectors.nrows() {
                eigenvectors[(row, column)] = -eigenvectors[(row, column)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sprs::TriMat;

    fn symmetric_fixture() -> CsMat<f64> {
        let mut matrix = TriMat::new((1_000, 1_000));
        for index in 0..1_000 {
            matrix.add_triplet(index, index, 2.0 + (index % 11) as f64 / 10.0);
            if index + 1 < 1_000 {
                matrix.add_triplet(index, index + 1, 0.25);
                matrix.add_triplet(index + 1, index, 0.25);
            }
        }
        matrix.to_csr()
    }

    #[test]
    fn repeated_sparse_decomposition_is_bit_reproducible() {
        let solver = LanczosEigenSolver::new();
        let matrix = symmetric_fixture();
        let first = solver.decompose(&matrix, 8).unwrap();
        let second = solver.decompose(&matrix, 8).unwrap();

        assert_eq!(first.eigenvalues, second.eigenvalues);
        assert_eq!(first.eigenvectors, second.eigenvectors);
        assert_eq!(first.coherence_score, second.coherence_score);
    }

    #[test]
    fn deterministic_sparse_decomposition_is_finite_and_ordered() {
        let decomposition = LanczosEigenSolver::new()
            .decompose(&symmetric_fixture(), 8)
            .unwrap();

        assert_eq!(decomposition.eigenvalues.len(), 8);
        assert!(decomposition
            .eigenvalues
            .iter()
            .all(|value| value.is_finite()));
        assert!(decomposition
            .eigenvalues
            .as_slice()
            .windows(2)
            .all(|pair| pair[0] >= pair[1]));
        for column in decomposition.eigenvectors.column_iter() {
            assert!((column.norm() - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn full_k_recovers_a_small_diagonal_spectrum() {
        let mut matrix = TriMat::new((4, 4));
        for (index, value) in [1.0, 4.0, 2.0, 3.0].into_iter().enumerate() {
            matrix.add_triplet(index, index, value);
        }
        let decomposition = LanczosEigenSolver::new()
            .decompose(&matrix.to_csr(), 4)
            .unwrap();

        for (actual, expected) in decomposition.eigenvalues.iter().zip([4.0, 3.0, 2.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
        }
    }
}
