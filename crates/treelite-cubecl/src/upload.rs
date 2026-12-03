//! Per-column ragged-SoA host→device upload (Wave 2 / plan 06-03).
//!
//! For each `Tree<T>` column (`tree.rs:18-52`) this concatenates the column
//! across EVERY tree in the forest into one host `Vec`, byte-casts it via
//! [`bytemuck::cast_slice`] (a checked size/alignment cast, never a hand-rolled
//! raw-pointer reinterpret, T-06-07), and uploads it as ONE device handle for the
//! whole forest via `client.create_from_slice` — exactly one handle for each
//! COLUMN. The SC3/GPU-05 anti-pattern this avoids is allocating a separate
//! handle for every tree (handle explosion). A
//! parallel `tree_node_offset` prefix sum over `num_nodes` lets a kernel address
//! tree `t`'s node `n` at `concat[tree_node_offset[t] + n]`; a
//! `tree_leafvec_offset` prefix sum does the same for the per-tree leaf-vector
//! value column (multiclass broadcast).
//!
//! Column type discipline (RESEARCH Pitfall 4):
//! - `cleft`/`cright`/`split_index` upload as `i32` (the native column type) via
//!   [`TreeBuf::as_bytes`] — zero-copy, the column is already the right numeric
//!   type.
//! - `threshold`/`leaf_value`/`leaf_vector` upload as the element width `F` via
//!   `as_bytes` — zero-copy.
//! - `leaf_vector_begin`/`leaf_vector_end` narrow from `u64` to `u32` at
//!   materialization (mirroring the kernel's u32-index discipline) — a small
//!   materialized `Vec<u32>` column.
//! - `default_left` (bool) materializes to a `Vec<u32>` of 0/1 — `bool` is not a
//!   cubecl `Array` element.
//! - `node_type` (enum) materializes to an `i32` discriminant column so a kernel
//!   can detect `kCategoricalTestNode` and route to fallback.
//!
//! Host-side validation precedes EVERY `client.create_from_slice`: a model whose
//! `split_index` exceeds `num_feature`, or whose `data` buffer is too small for
//! the declared `num_row × num_feature` shape, returns a typed [`CubeclError`]
//! BEFORE any device op — never an out-of-bounds device write (T-06-06,
//! mirroring `treelite_gtil::predict`'s up-front validation, lib.rs:902-926).
//
// cubecl 0.11.4 API: upload=Client::create_from_slice(&[u8]) -> Handle (zero-copy SoA; create(Bytes) is the owned variant). Read-back via client.read_one / client.read_one_unchecked + bytemuck::cast_slice.

use cubecl::client::Client;

use treelite_core::{ModelPreset, Tree};

use crate::error::CubeclError;

/// The per-column device handles + the two prefix-sum offset indices for one
/// uploaded forest.
///
/// Every field is ONE handle for the WHOLE forest (the concatenated ragged-SoA
/// column), never one allocated separately for each tree (SC3). The offset
/// vectors
/// are kept host-side (they are tiny and the kernel reads them as their own
/// uploaded `&[u32]` — uploaded by the caller alongside the columns, or via
/// [`UploadedForest::node_off`] / [`UploadedForest::leafvec_off`]).
pub struct UploadedForest {
    /// `cleft` concatenated across the forest (one `i32` handle).
    pub cleft: cubecl::server::Handle,
    /// `cright` concatenated across the forest (one `i32` handle).
    pub cright: cubecl::server::Handle,
    /// `split_index` concatenated across the forest (one `i32` handle).
    pub split_index: cubecl::server::Handle,
    /// `threshold` concatenated across the forest (one `F`-width handle).
    pub threshold: cubecl::server::Handle,
    /// `leaf_value` concatenated across the forest (one `F`-width handle).
    pub leaf_value: cubecl::server::Handle,
    /// `leaf_vector` concatenated across the forest (one `F`-width handle).
    pub leaf_vector: cubecl::server::Handle,
    /// `leaf_vector_begin` narrowed to `u32`, concatenated (one handle).
    pub leaf_vector_begin: cubecl::server::Handle,
    /// `leaf_vector_end` narrowed to `u32`, concatenated (one handle).
    pub leaf_vector_end: cubecl::server::Handle,
    /// `default_left` materialized to `u32` 0/1, concatenated (one handle).
    pub default_left: cubecl::server::Handle,
    /// `node_type` materialized to its `i32` discriminant, concatenated (one
    /// handle).
    pub node_type: cubecl::server::Handle,

    /// Element count of each concatenated NODE column (`sum(num_nodes)`); the
    /// length to pass to `BufferArg::from_raw_parts` for the node columns.
    pub num_nodes_total: usize,
    /// Element count of the concatenated leaf-vector value column
    /// (`sum(leaf_vector.len())`).
    pub num_leafvec_total: usize,

    /// Prefix sum over per-tree `num_nodes`: `[0, n0, n0+n1, …]` (length
    /// `num_tree + 1`). `tree_node_offset[t]` is the base of tree `t`'s nodes in
    /// every node column; `concat[tree_node_offset[t] + n]` addresses tree `t`'s
    /// node `n`.
    pub tree_node_offset: Vec<u32>,
    /// Prefix sum over per-tree leaf-vector lengths (length `num_tree + 1`).
    pub tree_leafvec_offset: Vec<u32>,
}

impl UploadedForest {
    /// Upload `tree_node_offset` as its own `u32` device handle (the kernel reads
    /// it as `&[u32]`).
    pub fn node_off(&self, client: &Client) -> cubecl::server::Handle {
        client.create_from_slice(bytemuck::cast_slice(&self.tree_node_offset))
    }

    /// Upload `tree_leafvec_offset` as its own `u32` device handle.
    pub fn leafvec_off(&self, client: &Client) -> cubecl::server::Handle {
        client.create_from_slice(bytemuck::cast_slice(&self.tree_leafvec_offset))
    }
}

/// Build the host-side concatenated ragged-SoA columns + the two prefix-sum
/// offset indices for a forest, WITHOUT touching the device.
///
/// Returned in upload order so [`upload_forest`] (and tests) can round-trip each
/// column independently. `F` is the element width (`f32`/`f64`).
#[allow(clippy::type_complexity)]
pub fn concat_columns<F: Copy + bytemuck::Pod>(
    preset: &ModelPreset<F>,
) -> HostColumns<F> {
    let trees: &[Tree<F>] = &preset.trees;
    let num_tree = trees.len();

    let mut cleft: Vec<i32> = Vec::new();
    let mut cright: Vec<i32> = Vec::new();
    let mut split_index: Vec<i32> = Vec::new();
    let mut threshold: Vec<F> = Vec::new();
    let mut leaf_value: Vec<F> = Vec::new();
    let mut leaf_vector: Vec<F> = Vec::new();
    let mut leaf_vector_begin: Vec<u32> = Vec::new();
    let mut leaf_vector_end: Vec<u32> = Vec::new();
    let mut default_left: Vec<u32> = Vec::new();
    let mut node_type: Vec<i32> = Vec::new();

    // Prefix sums: length num_tree + 1, both starting at 0.
    let mut tree_node_offset: Vec<u32> = Vec::with_capacity(num_tree + 1);
    let mut tree_leafvec_offset: Vec<u32> = Vec::with_capacity(num_tree + 1);
    let mut node_acc: u32 = 0;
    let mut leafvec_acc: u32 = 0;

    for t in trees {
        tree_node_offset.push(node_acc);
        tree_leafvec_offset.push(leafvec_acc);

        cleft.extend_from_slice(t.cleft.as_slice());
        cright.extend_from_slice(t.cright.as_slice());
        split_index.extend_from_slice(t.split_index.as_slice());
        threshold.extend_from_slice(t.threshold.as_slice());
        leaf_value.extend_from_slice(t.leaf_value.as_slice());
        leaf_vector.extend_from_slice(t.leaf_vector.as_slice());
        // u64 CSR offsets narrow to u32 at materialization (kernel u32-index
        // discipline). leaf_vector_begin/end are per-node offsets INTO this
        // tree's leaf_vector; they ride as u32 columns of node length.
        leaf_vector_begin.extend(t.leaf_vector_begin.as_slice().iter().map(|&x| x as u32));
        leaf_vector_end.extend(t.leaf_vector_end.as_slice().iter().map(|&x| x as u32));
        // bool -> u32 0/1 (Pitfall 4): bool is not a cubecl Array element.
        default_left.extend(t.default_left.as_slice().iter().map(|&b| b as u32));
        // enum -> i32 discriminant (Pitfall 4).
        node_type.extend(t.node_type.as_slice().iter().map(|&n| n as i32));

        node_acc += t.cleft.as_slice().len() as u32;
        leafvec_acc += t.leaf_vector.as_slice().len() as u32;
    }
    tree_node_offset.push(node_acc);
    tree_leafvec_offset.push(leafvec_acc);

    HostColumns {
        cleft,
        cright,
        split_index,
        threshold,
        leaf_value,
        leaf_vector,
        leaf_vector_begin,
        leaf_vector_end,
        default_left,
        node_type,
        tree_node_offset,
        tree_leafvec_offset,
    }
}

/// The host-side concatenated ragged-SoA columns + offset indices (pre-upload).
///
/// Exposed so tests can assert the host concatenation before/after the device
/// round-trip, and so the host launcher can re-use a column without re-walking
/// the trees.
pub struct HostColumns<F: Copy> {
    /// Concatenated `cleft` (`i32`).
    pub cleft: Vec<i32>,
    /// Concatenated `cright` (`i32`).
    pub cright: Vec<i32>,
    /// Concatenated `split_index` (`i32`).
    pub split_index: Vec<i32>,
    /// Concatenated `threshold` (`F`).
    pub threshold: Vec<F>,
    /// Concatenated `leaf_value` (`F`).
    pub leaf_value: Vec<F>,
    /// Concatenated `leaf_vector` (`F`).
    pub leaf_vector: Vec<F>,
    /// Concatenated `leaf_vector_begin` narrowed to `u32`.
    pub leaf_vector_begin: Vec<u32>,
    /// Concatenated `leaf_vector_end` narrowed to `u32`.
    pub leaf_vector_end: Vec<u32>,
    /// Concatenated `default_left` materialized as `u32` 0/1.
    pub default_left: Vec<u32>,
    /// Concatenated `node_type` materialized as `i32` discriminant.
    pub node_type: Vec<i32>,
    /// Prefix sum over per-tree `num_nodes` (length `num_tree + 1`).
    pub tree_node_offset: Vec<u32>,
    /// Prefix sum over per-tree leaf-vector lengths (length `num_tree + 1`).
    pub tree_leafvec_offset: Vec<u32>,
}

/// Validate the model shape + input buffer up front, mirroring
/// [`treelite_gtil::predict`]'s checks (lib.rs:902-926), BEFORE any device op.
///
/// - A negative `num_feature` casts to a huge `usize`; treat it as a (0-sized)
///   impossible shape so the buffer-length check rejects it
///   ([`CubeclError::InvalidInputShape`]).
/// - The `data` buffer must hold at least `num_row × num_feature` elements
///   (saturating, so an overflow pins to `usize::MAX` and rejects).
/// - Every node's `split_index` (on a non-leaf node, `cleft != -1`) must be a
///   valid feature index `0 <= split_index < num_feature`
///   ([`CubeclError::FeatureIndexOutOfBounds`]).
///
/// This runs against the HOST columns — there is no device write until it
/// returns `Ok` (T-06-06: no OOB device write on a malformed model).
pub fn validate_shape<F: Copy>(
    num_feature: i32,
    num_row: usize,
    data_len: usize,
    cols: &HostColumns<F>,
) -> Result<(), CubeclError> {
    // num_feature < 0 -> impossible shape (mirror predict's WR-02 guard).
    if num_feature < 0 {
        return Err(CubeclError::InvalidInputShape {
            num_row,
            num_feature: 0,
            required: usize::MAX,
            got: data_len,
        });
    }
    let nf = num_feature as usize;
    let required = num_row.saturating_mul(nf);
    if data_len < required {
        return Err(CubeclError::InvalidInputShape {
            num_row,
            num_feature: nf,
            required,
            got: data_len,
        });
    }
    // Per-node split_index bounds on internal nodes (T-06-06 / T-03-01). A leaf
    // node has cleft == -1 and split_index == -1 (the sentinel); only an
    // internal node's split_index addresses a feature.
    for (node, (&cl, &fi)) in cols.cleft.iter().zip(cols.split_index.iter()).enumerate() {
        if cl != -1 && (fi < 0 || fi >= num_feature) {
            return Err(CubeclError::FeatureIndexOutOfBounds {
                node,
                feature: fi,
                num_feature,
            });
        }
    }
    Ok(())
}

/// Validate every leaf node's `[leaf_vector_begin, leaf_vector_end)` span lies
/// within its tree's leaf-vector segment, HOST-side, BEFORE any device op
/// (T-06-09; no out-of-bounds leaf-vector device read on a malformed model).
///
/// CR-01 (BLOCKER, Approach A — routing-aware bound): the `default_raw` kernel
/// reads a DIFFERENT span per tree depending on that tree's
/// `(target_id, class_id)` routing (`default_raw.rs:113-158`), so a single
/// `begin + num_target * max_num_class <= seg_len` bound applied to EVERY node
/// over-rejects valid non-broadcast models (e.g. a per-target leaf vector with
/// `num_target == 1, max_num_class > 1`). This validator therefore bounds each
/// leaf by the SAME span its tree's routing actually reads in the kernel:
///
///   - `(tid == -1, cid == -1)` full broadcast → reads up to
///     `num_target * max_num_class` cells from `begin` (default_raw.rs:115-129);
///   - `(tid == -1, cid >= 0)` per-target → reads `num_target` cells
///     (default_raw.rs:131-139);
///   - `(tid >= 0, cid == -1)` per-class → reads `num_class[tid]` cells
///     (default_raw.rs:141-150);
///   - `(tid >= 0, cid >= 0)` scalar → reads `1` cell (default_raw.rs:152-156).
///
/// The kernels also read `leaf_vector[leafvec_off[t] + offset]` over
/// `[begin, end)` directly on the `score_per_tree` / `leaf_id` paths (no
/// broadcast routing). On those paths the caller passes EMPTY `target_id` /
/// `class_id` slices and the routing bound is skipped — only `begin <= end` and
/// `end <= segment_len` apply, which already cover the `[begin, end)` device
/// read.
///
/// The per-tree segment length for tree `t` is
/// `tree_leafvec_offset[t+1] - tree_leafvec_offset[t]`. For EVERY leaf node
/// (`cleft == -1`) with a non-empty span (`begin != end`) this asserts:
///   - `begin <= end` (not inverted), and
///   - `end <= segment_len` (the declared span fits the segment), and
///   - `begin + routing_read_span(tid, cid) <= segment_len` (the span the kernel
///     would actually read for THIS tree's routing also fits).
///
/// Any violation returns [`CubeclError::MalformedLeafVector`]. A well-formed
/// model — including a multi-target / `max_num_class > 1` per-target or per-class
/// leaf vector — passes; only a genuinely out-of-range span is rejected. The
/// no-OOB guarantee is preserved: every span the kernel reads is bounds-checked
/// host-side before any device op.
pub fn validate_leaf_vectors<F: Copy>(
    cols: &HostColumns<F>,
    num_target: usize,
    max_num_class: usize,
    num_class: &[i32],
    target_id: &[i32],
    class_id: &[i32],
) -> Result<(), CubeclError> {
    let num_tree = cols.tree_node_offset.len().saturating_sub(1);
    // Routing columns are present only on the broadcast (`default_raw`) path; the
    // `score_per_tree` / `leaf_id` paths pass empty slices and read only
    // `[begin, end)` (no broadcast), so the routing bound is skipped there.
    let has_routing = !target_id.is_empty() && !class_id.is_empty();
    for t in 0..num_tree {
        let node_base = cols.tree_node_offset[t] as usize;
        let node_end = cols.tree_node_offset[t + 1] as usize;
        // WR-01: saturating subtraction — a non-monotonic (corrupt/hand-built)
        // offset column must NOT underflow-panic; it yields seg_len == 0 and is
        // rejected by the `end > seg_len` check below.
        let seg_len =
            cols.tree_leafvec_offset[t + 1].saturating_sub(cols.tree_leafvec_offset[t]);
        // The span this tree's routing reads from `begin` (mirrors the four-way
        // branch in default_raw.rs:113-158). Read defensively with the kernel's
        // `-1` default for absent routing entries.
        let tid = target_id.get(t).copied().unwrap_or(-1);
        let cid = class_id.get(t).copied().unwrap_or(-1);
        let routing_span: u32 = if !has_routing {
            // No broadcast on this path; `[begin, end)` is the only read, already
            // covered by `end <= seg_len`.
            0
        } else if tid == -1 && cid == -1 {
            // Full broadcast: up to num_target * max_num_class cells.
            num_target.saturating_mul(max_num_class) as u32
        } else if tid == -1 {
            // Per-target (cid >= 0): num_target cells.
            num_target as u32
        } else if cid == -1 {
            // Per-class (tid >= 0): num_class[tid] cells (clamped to
            // max_num_class as a defensive upper bound if the column is short).
            let nc = num_class.get(tid as usize).copied().unwrap_or(0).max(0) as usize;
            nc.min(max_num_class.max(nc)) as u32
        } else {
            // Scalar (tid >= 0, cid >= 0): a single cell.
            1
        };
        for n in node_base..node_end {
            // Internal node: cleft != -1, no leaf-vector access. Skip.
            if cols.cleft[n] != -1 {
                continue;
            }
            // Absent/short CSR offset columns (a binary scalar model never
            // populated `leaf_vector_begin/end`) carry no leaf-vector span — the
            // kernel never reads `leaf_vector` for such a leaf. Treat as scalar.
            if n >= cols.leaf_vector_begin.len() || n >= cols.leaf_vector_end.len() {
                continue;
            }
            let begin = cols.leaf_vector_begin[n];
            let end = cols.leaf_vector_end[n];
            // Empty span (scalar leaf) → no leaf-vector read; nothing to bound.
            if begin == end {
                continue;
            }
            let node_rel = n - node_base;
            // Inverted span, or the declared end past the segment.
            if begin > end || end > seg_len {
                return Err(CubeclError::MalformedLeafVector {
                    tree: t,
                    node: node_rel,
                    begin,
                    end,
                    segment_len: seg_len,
                });
            }
            // The span the kernel actually reads for THIS tree's routing
            // (default_raw.rs:113-158) must also fit the segment. Only the
            // full-broadcast arm can read past the declared `end`.
            let routing_end = begin.saturating_add(routing_span);
            if routing_end > seg_len {
                return Err(CubeclError::MalformedLeafVector {
                    tree: t,
                    node: node_rel,
                    begin,
                    end: routing_end,
                    segment_len: seg_len,
                });
            }
        }
    }
    Ok(())
}

/// Concatenate the forest's columns, VALIDATE the shape + leaf-vector spans, then
/// upload each column as ONE device handle (no per-tree explosion). Validation
/// precedes every `client.create_from_slice` (T-06-06 / T-06-09).
///
/// `num_row`/`data_len` describe the input matrix the kernel will read; they are
/// validated here so a malformed model never reaches a device launch.
/// `num_target`/`max_num_class`/`num_class` plus the per-tree `target_id` /
/// `class_id` routing columns bound the leaf-vector span the kernel actually
/// reads for each tree (CR-01, routing-aware), so a malformed leaf-vector span is
/// rejected with a typed [`CubeclError::MalformedLeafVector`] before any device
/// op. On the non-broadcast paths (`score_per_tree` / `leaf_id`) the caller
/// passes empty `target_id` / `class_id` slices and only the `[begin, end)`
/// bound applies.
#[allow(clippy::too_many_arguments)]
pub fn upload_forest<F: Copy + bytemuck::Pod>(
    client: &Client,
    preset: &ModelPreset<F>,
    num_feature: i32,
    num_row: usize,
    data_len: usize,
    num_target: usize,
    max_num_class: usize,
    num_class: &[i32],
    target_id: &[i32],
    class_id: &[i32],
) -> Result<UploadedForest, CubeclError> {
    let cols = concat_columns(preset);
    // VALIDATE BEFORE ANY DEVICE OP (no OOB device write on a malformed model).
    validate_shape(num_feature, num_row, data_len, &cols)?;
    // Leaf-vector span validation (T-06-09: no OOB leaf-vector device read),
    // routing-aware per tree (CR-01).
    validate_leaf_vectors(&cols, num_target, max_num_class, num_class, target_id, class_id)?;

    let num_nodes_total = cols.cleft.len();
    let num_leafvec_total = cols.leaf_vector.len();

    Ok(UploadedForest {
        cleft: client.create_from_slice(bytemuck::cast_slice(&cols.cleft)),
        cright: client.create_from_slice(bytemuck::cast_slice(&cols.cright)),
        split_index: client.create_from_slice(bytemuck::cast_slice(&cols.split_index)),
        threshold: client.create_from_slice(bytemuck::cast_slice(&cols.threshold)),
        leaf_value: client.create_from_slice(bytemuck::cast_slice(&cols.leaf_value)),
        leaf_vector: client.create_from_slice(bytemuck::cast_slice(&cols.leaf_vector)),
        leaf_vector_begin: client.create_from_slice(bytemuck::cast_slice(&cols.leaf_vector_begin)),
        leaf_vector_end: client.create_from_slice(bytemuck::cast_slice(&cols.leaf_vector_end)),
        default_left: client.create_from_slice(bytemuck::cast_slice(&cols.default_left)),
        node_type: client.create_from_slice(bytemuck::cast_slice(&cols.node_type)),
        num_nodes_total,
        num_leafvec_total,
        tree_node_offset: cols.tree_node_offset,
        tree_leafvec_offset: cols.tree_leafvec_offset,
    })
}
