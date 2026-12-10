//! drynet — native kernel for multi-layer drying-net thermal scan.
//!
//! C ABI, no external crates, offline-buildable with `rustc`.
//!
//! Data model
//! ----------
//! A batch is a sequence of layers. Each layer is a `rows x cols` integer
//! grid stored in a caller-supplied buffer. Two physical layouts are
//! supported through the same descriptor:
//!
//!   * row-major / contiguous: row stride (`stride`) == `cols`,
//!     layer offsets are cumulative products of `rows*cols`.
//!   * strided / leading-dimension: `stride >= cols`; each row may carry
//!     padding that is *not* a grid cell. Layer base is given by `offset`
//!     (in i32 elements).
//!
//! Cell `(r,c)` of layer `L` is physically at `offset + r*stride + c`.
//! Its *geometry ordinal* (used for deterministic, layout-independent
//! results) is `base + r*cols + c`, where `base` is the cumulative
//! sum of `rows*cols` of all previous layers. Geometry ordinals are
//! identical for both layouts.
//!
//! `flags[idx]` is a bitfield: bit0 = structurally working cell (a hole /
//! non-working grid has bit0 clear), bit1 = a temperature reading is
//! present. A cell is a *valid measurement* iff `flags & 3 == 3`.
//! Negative temperatures (including `i32::MIN`) are legal data; no
//! sentinel is used for "missing".
//!
//! Unified adjacency
//! -----------------
//! 4-neighbourhood (right, down) on the layer grid, evaluated exactly
//! once per undirected pair:
//!   right neighbour of `(r,c)` exists iff `c + 1 < cols`  (this is the
//!   guard that keeps a row-end hole from wrapping into the next row or
//!   the next layer);
//!   down neighbour of `(r,c)` exists iff `r + 1 < rows`.
//! Only pairs where both endpoints are valid measurements are considered.
//! Differences are computed in i64, so i32 temperature extremes never
//! overflow.
//!
//! Result selection
//! ----------------
//! `max_absdiff` is the maximum absolute temperature difference over all
//! valid adjacency pairs. Ties are broken deterministically by the
//! lexicographically smallest pair `(a,b)` of geometry ordinals (`a<b`);
//! the "selected cell" (并列时选中的网格) is `a`, reported together with
//! the full pair so the choice is auditable. Each layer also reports its
//! own max / selected cell / valid count and echoes its `cal_version`.

#![allow(non_snake_case)]

use core::cmp::Ordering;

#[repr(C)]
pub struct DryLayerC {
    pub temps: *const i32,
    pub flags: *const u8,
    pub offset: u32,
    pub rows: u32,
    pub cols: u32,
    pub stride: u32,
    pub cal_version: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LayerOutC {
    pub max_absdiff: i64,
    pub sel_cell: u64,
    pub sel_a: u64,
    pub sel_b: u64,
    pub valid_count: u64,
    pub has_pair: i32,
    pub _pad: i32,
    pub cal_version: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GlobalOutC {
    pub max_absdiff: i64,
    pub sel_cell: u64,
    pub sel_a: u64,
    pub sel_b: u64,
    pub valid_count: u64,
    pub has_pair: i32,
    pub layers: u32,
}

const NONE: u64 = u64::MAX;

/// Version tag of the ABI/kernel semantics. Bumped whenever the
/// result-selection or adjacency rules change, so callers can pin
/// results to a kernel build.
pub const DRYNET_KERNEL_VERSION: u32 = 1;

#[no_mangle]
pub extern "C" fn drynet_kernel_version() -> u32 {
    DRYNET_KERNEL_VERSION
}

/// Report struct sizes so the ctypes layer can assert ABI agreement
/// instead of guessing.
/// out[0]=sizeof(DryLayerC) out[1]=sizeof(LayerOutC)
/// out[2]=sizeof(GlobalOutC) out[3]=align_of(DryLayerC) etc.
#[no_mangle]
pub unsafe extern "C" fn drynet_sizes(out: *mut u64) {
    let o = core::slice::from_raw_parts_mut(out, 6);
    o[0] = core::mem::size_of::<DryLayerC>() as u64;
    o[1] = core::mem::size_of::<LayerOutC>() as u64;
    o[2] = core::mem::size_of::<GlobalOutC>() as u64;
    o[3] = core::mem::align_of::<DryLayerC>() as u64;
    o[4] = core::mem::align_of::<LayerOutC>() as u64;
    o[5] = core::mem::align_of::<GlobalOutC>() as u64;
}

#[inline(always)]
fn lex_smaller(a: u64, b: u64, ca: u64, cb: u64) -> bool {
    match a.cmp(&ca) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => b < cb,
    }
}

/// Accumulates the maximum |ΔT| with a deterministic lexicographic
/// tie-break on the pair of geometry ordinals.
struct Acc {
    max: i64,
    a: u64,
    b: u64,
    has: bool,
}

impl Acc {
    #[inline(always)]
    fn new() -> Self {
        Acc { max: 0, a: NONE, b: NONE, has: false }
    }

    /// Offer an undirected pair. `a < b` is required.
    #[inline(always)]
    fn offer(&mut self, d: i64, a: u64, b: u64) {
        if !self.has || d > self.max || (d == self.max && lex_smaller(a, b, self.a, self.b)) {
            self.max = d;
            self.a = a;
            self.b = b;
            self.has = true;
        }
    }
}

/// Scan all layers. Returns the total number of valid measurement cells.
///
/// * `out_layers` receives one `LayerOutC` per layer (must have capacity
///   `n_layers`).
/// * `out_global` receives the batch-level result.
/// * `valid_out` (optional) receives geometry ordinals of valid
///   measurement cells, up to `valid_cap` entries; the return value is
///   the *total* count even if it exceeds `valid_cap`.
#[no_mangle]
pub unsafe extern "C" fn drynet_scan(
    layers: *const DryLayerC,
    n_layers: u32,
    out_layers: *mut LayerOutC,
    out_global: *mut GlobalOutC,
    valid_out: *mut u64,
    valid_cap: u64,
) -> u64 {
    let n = n_layers as usize;
    let mut base: u64 = 0;
    let mut vcount: u64 = 0;
    let mut gacc = Acc::new();

    for li in 0..n {
        let l = &*layers.add(li);
        let rows = l.rows as usize;
        let cols = l.cols as usize;
        let stride = l.stride as usize;

        // per-layer accumulator
        let mut lacc = Acc::new();
        let mut lvalid: u64 = 0;

        for r in 0..rows {
            let row_base = l.offset as usize + r * stride;
            for c in 0..cols {
                let idx = row_base + c;
                let f = *l.flags.add(idx);
                if (f & 3) != 3 {
                    continue;
                }
                let ord: u64 = base + (r * cols + c) as u64;
                lvalid += 1;
                if valid_out != core::ptr::null_mut() {
                    if vcount < valid_cap {
                        *valid_out.add(vcount as usize) = ord;
                    }
                    vcount += 1;
                }
                let t = *l.temps.add(idx) as i64;

                // right neighbour: guarded by c+1<cols -> never wraps rows/layers
                if c + 1 < cols {
                    let jdx = idx + 1;
                    let g2 = *l.flags.add(jdx);
                    if (g2 & 3) == 3 {
                        let t2 = *l.temps.add(jdx) as i64;
                        let d = if t >= t2 { t - t2 } else { t2 - t };
                        lacc.offer(d, ord, ord + 1);
                    }
                }
                // down neighbour: guarded by r+1<rows
                if r + 1 < rows {
                    let jdx = idx + stride;
                    let g2 = *l.flags.add(jdx);
                    if (g2 & 3) == 3 {
                        let t2 = *l.temps.add(jdx) as i64;
                        let d = if t >= t2 { t - t2 } else { t2 - t };
                        lacc.offer(d, ord, ord + cols as u64);
                    }
                }
            }
        }

        // Fold this layer into the global accumulator. Adjacency never
        // crosses layer boundaries, so the global max is the max over
        // all layer-local pairs; the lexicographic tie-break is preserved.
        if lacc.has {
            gacc.offer(lacc.max, lacc.a, lacc.b);
        }

        if out_layers != core::ptr::null_mut() {
            let o = &mut *out_layers.add(li);
            o.max_absdiff = lacc.max;
            o.sel_a = lacc.a;
            o.sel_b = lacc.b;
            o.sel_cell = if lacc.has { lacc.a } else { NONE };
            o.valid_count = lvalid;
            o.has_pair = if lacc.has { 1 } else { 0 };
            o._pad = 0;
            o.cal_version = l.cal_version;
        }

        base += (rows * cols) as u64;
    }

    if out_global != core::ptr::null_mut() {
        let o = &mut *out_global;
        o.max_absdiff = gacc.max;
        o.sel_a = gacc.a;
        o.sel_b = gacc.b;
        o.sel_cell = if gacc.has { gacc.a } else { NONE };
        o.valid_count = vcount;
        o.has_pair = if gacc.has { 1 } else { 0 };
        o.layers = n_layers;
    }

    vcount
}
