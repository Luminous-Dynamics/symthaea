//! Approximate Markov aggregation with a finite-horizon TV certificate.
//!
//! Kept separate from exact MarkovKernel::quotient: exact quotienting
//! continues to reject non-strongly-lumpable partitions. This module returns a
//! barycentric approximation and an explicit error contract instead.

use crate::{MarkovKernel, TraceError};
use std::hash::Hash;

/// A barycentric quotient plus its maximum within-block one-step TV defect.
#[derive(Debug, Clone, PartialEq)]
pub struct ApproximateQuotientResult {
    /// Quotient rows are uniform barycentres; block IDs follow input order.
    pub kernel: MarkovKernel<usize>,
    /// Maps each original state index to its partition block.
    pub state_to_block: Vec<usize>,
    /// max_C max_{x,y in C} TV(P(phi(X_1)|x), P(phi(X_1)|y)).
    /// TV uses the conventional one-half L1 normalization.
    pub max_pairwise_block_tv_defect: f64,
}

impl ApproximateQuotientResult {
    /// Coupling bound for the TV distance between the original abstract
    /// block-path law and the quotient-chain path law over the given transitions.
    ///
    /// This bounds block trajectories, not hidden-state paths, rewards, or
    /// arbitrary continuous-time quantities.
    pub fn horizon_tv_bound(&self, steps: usize) -> f64 {
        (steps as f64 * self.max_pairwise_block_tv_defect).min(1.0)
    }
}

impl<S> MarkovKernel<S>
where
    S: Eq + Hash,
{
    /// Construct an approximate quotient and a finite-horizon TV certificate.
    ///
    /// Each quotient row is the uniform mean of its states' transition mass
    /// into destination blocks. If the maximum within-block pairwise TV
    /// defect is epsilon, every H-step abstract path law differs from the
    /// quotient path law by at most min(1, H*epsilon).
    pub fn approximate_quotient(
        &self,
        blocks: &[Vec<usize>],
    ) -> Result<ApproximateQuotientResult, TraceError> {
        if blocks.is_empty() {
            return Err(TraceError::EmptyPartition);
        }

        let n = self.state_count();
        let block_count = blocks.len();
        let mut state_to_block = vec![usize::MAX; n];
        for (block_id, block) in blocks.iter().enumerate() {
            if block.is_empty() {
                return Err(TraceError::EmptyPartitionBlock { block: block_id });
            }
            for &state in block {
                if state >= n {
                    return Err(TraceError::PartitionStateOutOfBounds {
                        state,
                        state_count: n,
                    });
                }
                if state_to_block[state] != usize::MAX {
                    return Err(TraceError::DuplicatePartitionState { state });
                }
                state_to_block[state] = block_id;
            }
        }
        if let Some(state) = state_to_block.iter().position(|&owner| owner == usize::MAX) {
            return Err(TraceError::IncompletePartition { state });
        }

        let mut block_rows = vec![vec![0.0; block_count]; n];
        for state in 0..n {
            for (next_state, probability) in self.transitions()[state].iter().copied().enumerate() {
                block_rows[state][state_to_block[next_state]] += probability;
            }
        }

        let mut epsilon = 0.0_f64;
        for block in blocks {
            for left in 0..block.len() {
                for right in (left + 1)..block.len() {
                    let x = block[left];
                    let y = block[right];
                    let tv = 0.5
                        * (0..block_count)
                            .map(|destination| {
                                (block_rows[x][destination] - block_rows[y][destination]).abs()
                            })
                            .sum::<f64>();
                    epsilon = epsilon.max(tv);
                }
            }
        }

        // Convexity gives TV(q_x, barycentre(q)) <= epsilon for every
        // concrete state x in the source block.
        let mut quotient = vec![vec![0.0; block_count]; block_count];
        for (block_id, block) in blocks.iter().enumerate() {
            let denominator = block.len() as f64;
            for &state in block {
                for destination in 0..block_count {
                    quotient[block_id][destination] +=
                        block_rows[state][destination] / denominator;
                }
            }
        }

        Ok(ApproximateQuotientResult {
            kernel: MarkovKernel::new((0..block_count).collect(), quotient)?,
            state_to_block,
            max_pairwise_block_tv_defect: epsilon,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() <= 1.0e-12, "{actual} != {expected}");
    }

    #[test]
    fn exact_lumpability_has_zero_approximation_defect() {
        let chain = MarkovKernel::new(
            vec![0, 1, 2, 3],
            vec![
                vec![0.3, 0.3, 0.2, 0.2],
                vec![0.1, 0.5, 0.3, 0.1],
                vec![0.1, 0.1, 0.4, 0.4],
                vec![0.2, 0.0, 0.2, 0.6],
            ],
        )
        .unwrap();
        let result = chain.approximate_quotient(&[vec![0, 1], vec![2, 3]]).unwrap();
        close(result.max_pairwise_block_tv_defect, 0.0);
        close(result.horizon_tv_bound(100), 0.0);
        assert_eq!(result.kernel.states(), &[0, 1]);
    }

    #[test]
    fn non_lumpable_partition_returns_barycentre_and_certificate() {
        let chain = MarkovKernel::new(
            vec![0, 1, 2],
            vec![
                vec![0.8, 0.0, 0.2],
                vec![0.0, 0.7, 0.3],
                vec![0.1, 0.0, 0.9],
            ],
        )
        .unwrap();
        let result = chain.approximate_quotient(&[vec![0, 1], vec![2]]).unwrap();
        close(result.max_pairwise_block_tv_defect, 0.1);
        close(result.kernel.transitions()[0][0], 0.75);
        close(result.kernel.transitions()[0][1], 0.25);
        close(result.horizon_tv_bound(3), 0.3);
        close(result.horizon_tv_bound(20), 1.0);
    }

    #[test]
    fn malformed_partitions_are_rejected() {
        let chain = MarkovKernel::new(vec![0, 1], vec![vec![0.5, 0.5], vec![0.5, 0.5]]).unwrap();
        assert!(matches!(
            chain.approximate_quotient(&[vec![0]]),
            Err(TraceError::IncompletePartition { state: 1 })
        ));
        assert!(matches!(
            chain.approximate_quotient(&[vec![0, 1], vec![1]]),
            Err(TraceError::DuplicatePartitionState { state: 1 })
        ));
    }
}
