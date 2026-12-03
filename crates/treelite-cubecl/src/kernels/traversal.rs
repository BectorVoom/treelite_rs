//! Break-free `#[cube]` numerical tree descent.
//!
//! This is the cubecl re-expression of the scalar
//! `treelite_gtil::evaluate_tree` (`crates/treelite-gtil/src/lib.rs:432-502`)
//! restricted to the numerical-dense path (categorical / sparse ride the scalar
//! fallback this phase, D-02). It is authored ONCE here and reused verbatim by
//! the Wave-3 launch kernels (`predict_default` etc., D-11
//! registration-not-refactor).
//!
//! cubecl 0.10.0 control-flow / math constraints that shape this code
//! (RESEARCH "Anti-Patterns to Avoid" + the CubeCL manual):
//! - the loop-skip keyword is unsupported in 0.10.0; the descent is naturally
//!   skip-free — every iteration computes and assigns the next node. We use a
//!   `while !is_leaf` loop with no early-exit/loop-skip keyword at all.
//! - if-STATEMENTS that assign a `let mut next`, never an `if`-EXPRESSION value
//!   (an `if`-expr inside `#[cube]` fails E0308 `ExpandElementTyped vs {float}`).
//! - NaN detection is the self-inequality `fv != fv` (NaN is the only value not
//!   equal to itself). The `Float`-trait NaN associated fn returns
//!   `Self::WithScalar<bool>` (an associated type, not a plain `bool`) for a
//!   generic `F: Float`, so the associated-fn form fails E0308 (`expected bool,
//!   found associated type`). `fv != fv` lowers to the same in-kernel NaN test
//!   and is the verbatim equivalent of `evaluate_tree`'s `fvalue.is_nan_val()`.
//!   Math intrinsics elsewhere still use the associated-fn form `F::exp(x)` /
//!   `F::exp2(x)` (NOT the equivalent method call, which fails E0599
//!   `__expand_exp_method`).
//! - `u32`/`i32` for indices/counters; cast to `usize` only at the array-index
//!   site (`arr[idx as usize]`).
//! - `default_left` is uploaded as a `u32` 0/1 column (cubecl `Array` has no
//!   natural `bool` element — RESEARCH Pitfall 4); compared `== 1u32` in-kernel.

use cubecl::prelude::*;

/// Descend one numerical tree from its root to a leaf, break-free.
///
/// Ports `evaluate_tree`'s numerical path line-by-line:
/// - leaf test: `cleft[node] == -1` (the leaf sentinel);
/// - NaN feature → the default child (`default_left == 1` ? left : right),
///   matching `predict.cc:158-159`;
/// - otherwise XGBoost's always-`kLT` route: `fvalue < threshold ? left : right`
///   (`predict.cc`, `next_node` lib.rs:333-355).
///
/// The columns are the ragged-SoA concatenation across the whole forest: tree
/// `t`'s node `n` lives at `concat[base + n]` where `base == tree_node_offset[t]`
/// (the prefix-sum index built host-side in Wave 2 upload). `row_off` is the
/// row's base offset into the flat `(num_row, num_feature)` `input` matrix, so
/// feature `fi` of the current row is `input[row_off + fi]`.
///
/// Returns the leaf node id (relative to this tree's `base`, i.e. the raw `nid`
/// the caller adds `base` to when reading `leaf_value[base + nid]`).
///
/// Generic over BOTH the input element `F` (the feature matrix) and the
/// threshold element `T` (the preset's threshold column) — Pitfall 6, mirroring
/// `predict_preset<T, O>`. The numerical comparison promotes BOTH operands to
/// `f64` before comparing (`f64::cast_from(fv) < f64::cast_from(threshold[...])`),
/// exactly reproducing the scalar reference `next_node`, which takes both
/// `fvalue` and `threshold` as `f64` (treelite-gtil/src/lib.rs:324-355; the
/// f32→f64 widening is exact and order-preserving, the 05-02 GTIL promotion
/// contract). This is a WIDENING for f32 and the identity for f64 — it NEVER
/// narrows an f64 threshold down to the input width. For the matching-width
/// presets (f32/f32, f64/f64) the f64 promotion of equal-width operands is
/// order-preserving, so the spike/predict_kinds/determinism behavior is unchanged.
#[cube]
pub fn descend<F: Float, T: Float>(
    cleft: &[i32],
    cright: &[i32],
    split_index: &[i32],
    threshold: &[T],
    default_left: &[u32],
    base: u32,
    row_off: u32,
    input: &[F],
) -> u32 {
    let mut nid = 0u32;
    // Break-free bounded descent. `cleft[base + nid] != -1` is the
    // `!tree.is_leaf(nid)` loop guard. No early-exit/loop-skip keyword — every
    // iteration assigns `nid` exactly once.
    while cleft[(base + nid) as usize] != -1i32 {
        // Hoist the per-iteration node index once: `idx == (base + nid) as usize`
        // for the current `nid`. Pure CSE — every removed in-body
        // `(base + nid) as usize` indexing site reads the exact same element in
        // the exact same order, so routing/numerics are byte-identical. The loop
        // guard above still recomputes the index for the NEXT iteration's
        // `!is_leaf` test (after `nid` is reassigned at the loop bottom).
        let idx = (base + nid) as usize;
        let fi = split_index[idx];
        let fv = input[(row_off + fi as u32) as usize];
        // Default route is RIGHT; if-statements (never an if-expr value) flip it.
        let mut next: i32 = cright[idx];
        // NaN test via self-inequality (`fv != fv`): NaN is the only value not
        // equal to itself. Verbatim equivalent of `evaluate_tree`'s
        // `fvalue.is_nan_val()`; avoids the `Float`-trait NaN associated fn whose
        // `WithScalar<bool>` return is an associated type (not plain `bool`) on
        // generic `F` in cubecl 0.10.0. The self-inequality is intentional (it IS
        // the cube-frontend NaN check, decided in plan 06-02); clippy's
        // `eq_op` deny-lint flags it, so it is scoped-allowed here (deferred-items.md).
        #[allow(clippy::eq_op)]
        if fv != fv {
            // Missing value → default child (predict.cc:158-159). default_left is
            // the u32 0/1 column (Pitfall 4): 1 ⇒ left, else the right default.
            if default_left[idx] == 1u32 {
                next = cleft[idx];
            }
        } else {
            // kLT: fvalue < threshold ? left : right. Promote BOTH operands to
            // f64 before comparing, matching the scalar reference `next_node`,
            // which compares in f64 (treelite-gtil/src/lib.rs:324-355). The
            // f32→f64 widening is exact and order-preserving; for the f64 preset
            // it is the identity. This never narrows an f64 threshold to f32 (the
            // CR-02 bug), so an f64 threshold falling between two adjacent f32
            // values routes to the SAME child as the scalar twin.
            if f64::cast_from(fv) < f64::cast_from(threshold[idx]) {
                next = cleft[idx];
            }
        }
        nid = next as u32;
    }
    nid
}
