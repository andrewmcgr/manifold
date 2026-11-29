use bevy::prelude::*;

use crate::config::{ArrangementConfig, BedShape, PrintBedConfig};
use crate::hull::SimplifiedConvexHull;

/// Input footprint description for a single object to be arranged on the print bed.
#[derive(Clone, Debug)]
pub struct ArrangeItem {
    pub object_id: u64,
    /// Half-extents of the object's rotated world-space AABB in XY (`(half_width_x, half_depth_y)`).
    pub half_extents_xy: Vec2,
    /// Offset of the object's rotated world-space XY center from its `Transform::translation.xy()`.
    pub center_offset_xy: Vec2,
    /// Total world-space Z height ($z_{\max} - z_{\min}$) of the object in its current orientation.
    pub height_z: f32,
    /// 2D convex-hull shadow polygon vertices in bed XY relative to `Transform::translation.xy()`.
    /// When empty, falls back to the 4 corners of `center_offset_xy ± half_extents_xy`.
    pub hull_xy: Vec<Vec2>,
}

/// Output placement result from [`auto_arrange_plate`] / [`auto_arrange_spiral`].
#[derive(Clone, Debug)]
pub struct ArrangePlacement {
    pub object_id: u64,
    /// Target `Transform::translation.x` on the print bed after rotation and centering.
    pub target_x: f32,
    /// Target `Transform::translation.y` on the print bed after rotation and centering.
    pub target_y: f32,
    /// Number of counter-clockwise 90° rotations (`0..=3`) applied around the bed `+Z` axis.
    pub rotation_z_steps: u8,
    /// True if the object fits completely inside the configured print bed boundaries.
    pub fits_on_bed: bool,
}

/// Projects an object's 3D simplified convex hull onto the horizontal bed XY plane
/// relative to `transform.translation.xy()`, returning its CCW 2D convex shadow polygon.
pub fn project_hull_shadow_xy(hull: &SimplifiedConvexHull, transform: &Transform) -> Vec<Vec2> {
    let mut pts: Vec<Vec2> = Vec::new();
    let base_xy = transform.translation.xy();
    for face in &hull.faces {
        for &p in &face.polygon {
            let wp = transform.transform_point(p);
            pts.push(wp.xy() - base_xy);
        }
    }
    convex_hull_2d(&pts)
}

/// Backward-compatible alias for [`auto_arrange_plate`].
pub fn auto_arrange_spiral(
    items: &[ArrangeItem],
    bed: &PrintBedConfig,
    cfg: &ArrangementConfig,
) -> Vec<ArrangePlacement> {
    auto_arrange_plate(items, bed, cfg)
}

/// Arranges objects on the print bed using exact 2D convex-hull No-Fit Polygons (NFP),
/// 90° Z-rotations (`cfg.allow_90_deg_rotations`), multi-order search, local compaction,
/// and final bounding-box centering on `(0, 0)`.
pub fn auto_arrange_plate(
    items: &[ArrangeItem],
    bed: &PrintBedConfig,
    cfg: &ArrangementConfig,
) -> Vec<ArrangePlacement> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }

    let rot_count: usize = if cfg.allow_90_deg_rotations { 4 } else { 1 };
    let half_clearance = 0.5 * cfg.part_clearance_mm.max(0.0);
    // Tiny safety epsilon guarantees strict Euclidean separation >= `part_clearance_mm`
    // even with 16-sided circumscribed clearance polygon and floating-point tolerances.
    let pad_disk = circumscribed_regular_polygon(half_clearance + 0.005, 16);

    let precomputed: Vec<PrecomputedItem> = items
        .iter()
        .map(|item| PrecomputedItem::build(item, rot_count, &pad_disk))
        .collect();

    // Build candidate placement orderings (Multi-Order Portfolio)
    let mut orderings: Vec<Vec<usize>> = Vec::new();

    // 1. Descending area (best-fit-decreasing for 2D nesting; tie-break descending height)
    let mut ord_area: Vec<usize> = (0..n).collect();
    ord_area.sort_by(|&a, &b| {
        precomputed[b]
            .area
            .partial_cmp(&precomputed[a].area)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                precomputed[b]
                    .height_z
                    .partial_cmp(&precomputed[a].height_z)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.cmp(&b))
    });
    orderings.push(ord_area.clone());

    // 2. Descending Z height (tall parts near center; tie-break descending area)
    let mut ord_height: Vec<usize> = (0..n).collect();
    ord_height.sort_by(|&a, &b| {
        precomputed[b]
            .height_z
            .partial_cmp(&precomputed[a].height_z)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                precomputed[b]
                    .area
                    .partial_cmp(&precomputed[a].area)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.cmp(&b))
    });
    if !orderings.contains(&ord_height) {
        orderings.push(ord_height);
    }

    if n <= 35 {
        // 3. Descending bounding diameter (long slender objects first)
        let mut ord_diam: Vec<usize> = (0..n).collect();
        ord_diam.sort_by(|&a, &b| {
            precomputed[b]
                .diameter
                .partial_cmp(&precomputed[a].diameter)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    precomputed[b]
                        .area
                        .partial_cmp(&precomputed[a].area)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.cmp(&b))
        });
        if !orderings.contains(&ord_diam) {
            orderings.push(ord_diam);
        }

        // 4. Descending perimeter
        let mut ord_perim: Vec<usize> = (0..n).collect();
        ord_perim.sort_by(|&a, &b| {
            precomputed[b]
                .perimeter
                .partial_cmp(&precomputed[a].perimeter)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    precomputed[b]
                        .area
                        .partial_cmp(&precomputed[a].area)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.cmp(&b))
        });
        if !orderings.contains(&ord_perim) {
            orderings.push(ord_perim);
        }
    }

    // 5. Deterministic area-biased perturbations for mid-sized plates
    if (4..=18).contains(&n) {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..4 {
            let mut perm = ord_area.clone();
            let mut keys: Vec<(usize, f32)> = perm
                .iter()
                .map(|&idx| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
                    // Perturb area weight within +/-35%
                    (idx, precomputed[idx].area * (0.65 + 0.70 * u))
                })
                .collect();
            keys.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            perm = keys.into_iter().map(|(i, _)| i).collect();
            if !orderings.contains(&perm) {
                orderings.push(perm);
            }
        }
    }

    let mut best_state: Option<(Vec<PlacedState>, f32)> = None;
    for order in &orderings {
        let states = pack_ordering(&precomputed, order, bed, cfg);
        let score = evaluate_layout_score(&precomputed, &states, bed, cfg);
        let is_better = best_state
            .as_ref()
            .is_none_or(|&(_, best_sc)| score < best_sc - 1.0e-3);
        if is_better {
            best_state = Some((states, score));
        }
    }

    let (mut final_states, mut current_score) = best_state.unwrap_or_else(|| {
        let fallback_order: Vec<usize> = (0..n).collect();
        let states = pack_ordering(&precomputed, &fallback_order, bed, cfg);
        let sc = evaluate_layout_score(&precomputed, &states, bed, cfg);
        (states, sc)
    });

    // 1-pass local compaction: re-insert each part from smallest area to largest against the other N-1 parts
    if (2..=35).contains(&n) {
        for &target_idx in ord_area.iter().rev() {
            let mut others: Vec<PlacedState> = final_states
                .iter()
                .copied()
                .filter(|s| s.item_idx != target_idx)
                .collect();
            if let Some(repacked) =
                place_single_item(&precomputed[target_idx], &precomputed, &others, bed, cfg)
            {
                others.push(repacked);
                let new_score = evaluate_layout_score(&precomputed, &others, bed, cfg);
                if new_score + 1.0e-2 < current_score {
                    final_states = others;
                    current_score = new_score;
                }
            }
        }
    }

    // Final Bounding-Box Centering: translate the entire arrangement so its AABB center lands on (0, 0)
    let mut all_min = Vec2::splat(f32::MAX);
    let mut all_max = Vec2::splat(f32::MIN);
    for st in &final_states {
        let var = &precomputed[st.item_idx].variants[st.rot_steps as usize];
        all_min = all_min.min(st.translation + var.unpadded_min);
        all_max = all_max.max(st.translation + var.unpadded_max);
    }
    let bbox_shift = if all_min.x <= all_max.x {
        -0.5 * (all_min + all_max)
    } else {
        Vec2::ZERO
    };

    // Sort output deterministically in input item order (with placements anchored to centered coordinates)
    final_states.sort_by_key(|s| s.item_idx);
    let mut results = Vec::with_capacity(n);
    for st in final_states {
        let centered_t = st.translation + bbox_shift;
        let var = &precomputed[st.item_idx].variants[st.rot_steps as usize];
        let fits = is_poly_within_bed(&var.unpadded, centered_t, bed, cfg.bed_edge_margin_mm);
        results.push(ArrangePlacement {
            object_id: items[st.item_idx].object_id,
            target_x: centered_t.x,
            target_y: centered_t.y,
            rotation_z_steps: st.rot_steps,
            fits_on_bed: fits,
        });
    }

    results
}

#[derive(Clone, Debug)]
struct ItemRotVariant {
    rot_steps: u8,
    unpadded: Vec<Vec2>,
    unpadded_min: Vec2,
    unpadded_max: Vec2,
    unpadded_center: Vec2,
    padded: Vec<Vec2>,
    neg_padded: Vec<Vec2>,
}

#[derive(Clone, Debug)]
struct PrecomputedItem {
    area: f32,
    perimeter: f32,
    diameter: f32,
    height_z: f32,
    variants: Vec<ItemRotVariant>,
}

impl PrecomputedItem {
    fn build(item: &ArrangeItem, rot_count: usize, pad_disk: &[Vec2]) -> Self {
        let base_hull = if !item.hull_xy.is_empty() {
            let h = convex_hull_2d(&item.hull_xy);
            if h.len() >= 3 {
                h
            } else {
                fallback_box_from_item(item)
            }
        } else {
            fallback_box_from_item(item)
        };

        let area = poly_area(&base_hull);
        let perimeter = poly_perimeter(&base_hull);
        let diameter = poly_diameter(&base_hull);

        let mut variants = Vec::with_capacity(rot_count);
        for step in 0..rot_count {
            let rot_steps = step as u8;
            let unpadded = rotate_poly_90(&base_hull, rot_steps);
            let (unpadded_min, unpadded_max) = poly_aabb(&unpadded);
            let unpadded_center = 0.5 * (unpadded_min + unpadded_max);
            let padded = minkowski_sum_convex(&unpadded, pad_disk);
            let neg_padded: Vec<Vec2> = padded.iter().map(|&v| -v).collect();
            variants.push(ItemRotVariant {
                rot_steps,
                unpadded,
                unpadded_min,
                unpadded_max,
                unpadded_center,
                padded,
                neg_padded,
            });
        }

        Self {
            area,
            perimeter,
            diameter,
            height_z: item.height_z,
            variants,
        }
    }
}

fn fallback_box_from_item(item: &ArrangeItem) -> Vec<Vec2> {
    let hx = item.half_extents_xy.x.max(0.05);
    let hy = item.half_extents_xy.y.max(0.05);
    let c = item.center_offset_xy;
    vec![
        c + Vec2::new(-hx, -hy),
        c + Vec2::new(hx, -hy),
        c + Vec2::new(hx, hy),
        c + Vec2::new(-hx, hy),
    ]
}

#[derive(Clone, Copy, Debug)]
struct PlacedState {
    item_idx: usize,
    rot_steps: u8,
    translation: Vec2,
}

fn pack_ordering(
    precomputed: &[PrecomputedItem],
    order: &[usize],
    bed: &PrintBedConfig,
    cfg: &ArrangementConfig,
) -> Vec<PlacedState> {
    let mut placed: Vec<PlacedState> = Vec::with_capacity(order.len());
    for &idx in order {
        if let Some(st) = place_single_item(&precomputed[idx], precomputed, &placed, bed, cfg) {
            placed.push(st);
        }
    }
    placed
}

fn place_single_item(
    cand_item: &PrecomputedItem,
    all_items: &[PrecomputedItem],
    placed: &[PlacedState],
    bed: &PrintBedConfig,
    cfg: &ArrangementConfig,
) -> Option<PlacedState> {
    let item_idx = precomputed_item_index(cand_item, all_items)?;
    let usable_w = (bed.width_x - 2.0 * cfg.bed_edge_margin_mm).max(1.0);
    let usable_d = (bed.depth_y - 2.0 * cfg.bed_edge_margin_mm).max(1.0);
    let usable_r = (0.5 * bed.width_x - cfg.bed_edge_margin_mm).max(1.0);

    if placed.is_empty() {
        // Align first item's longer XY axis with the bed's longer axis (preferring step 0 on tie)
        let bed_wide_x = bed.width_x >= bed.depth_y;
        let mut best_var = &cand_item.variants[0];
        let mut best_penalty = f32::MAX;
        for var in &cand_item.variants {
            let span = var.unpadded_max - var.unpadded_min;
            let ov = match bed.shape {
                BedShape::Rectangular => (span.x - usable_w).max(0.0) + (span.y - usable_d).max(0.0),
                BedShape::Circular => {
                    let r = var
                        .unpadded
                        .iter()
                        .map(|&v| (v - var.unpadded_center).length())
                        .fold(0.0f32, f32::max);
                    (r - usable_r).max(0.0)
                }
            };
            let align_penalty = match bed.shape {
                BedShape::Rectangular => {
                    let part_wide_x = span.x >= span.y - 1.0e-3;
                    if part_wide_x == bed_wide_x {
                        0.0
                    } else {
                        1.0
                    }
                }
                BedShape::Circular => 0.0,
            };
            let penalty = ov * 10_000.0 + align_penalty;
            if penalty < best_penalty - 1.0e-5 {
                best_penalty = penalty;
                best_var = var;
            }
        }
        return Some(PlacedState {
            item_idx,
            rot_steps: best_var.rot_steps,
            translation: -best_var.unpadded_center,
        });
    }

    let mut cur_min = Vec2::splat(f32::MAX);
    let mut cur_max = Vec2::splat(f32::MIN);
    let mut placed_polys: Vec<&[Vec2]> = Vec::with_capacity(placed.len());
    let mut placed_unpadded: Vec<&[Vec2]> = Vec::with_capacity(placed.len());
    for st in placed {
        let var = &all_items[st.item_idx].variants[st.rot_steps as usize];
        cur_min = cur_min.min(st.translation + var.unpadded_min);
        cur_max = cur_max.max(st.translation + var.unpadded_max);
        placed_polys.push(&var.padded);
        placed_unpadded.push(&var.unpadded);
    }
    let cur_center = 0.5 * (cur_min + cur_max);

    let mut best_choice: Option<(u8, Vec2, f32)> = None;

    for var in &cand_item.variants {
        // 1. Compute exact NFP between each placed object and this rotated candidate
        let mut nfps: Vec<(Vec<Vec2>, Vec2, Vec2)> = Vec::with_capacity(placed.len());
        let mut max_nfp_r = 0.0f32;
        for (p_idx, st) in placed.iter().enumerate() {
            let mut nfp = minkowski_sum_convex(placed_polys[p_idx], &var.neg_padded);
            for pt in &mut nfp {
                *pt += st.translation;
            }
            let (nmin, nmax) = poly_aabb(&nfp);
            for &pt in &nfp {
                max_nfp_r = max_nfp_r.max((pt - cur_center).length());
            }
            nfps.push((nfp, nmin, nmax));
        }

        // 2. Collect exact boundary & intersection candidates
        let target_t_for_center = cur_center - var.unpadded_center;
        let mut candidates: Vec<Vec2> = Vec::with_capacity(nfps.len() * 16);

        for (nfp, _, _) in &nfps {
            candidates.extend_from_slice(nfp);
            if nfp.len() >= 2 {
                for k in 0..nfp.len() {
                    let a = nfp[k];
                    let b = nfp[(k + 1) % nfp.len()];
                    candidates.push(closest_point_on_segment_2d(target_t_for_center, a, b));
                }
            }
        }

        for i in 0..nfps.len() {
            let (ref nfp_i, min_i, max_i) = nfps[i];
            if nfp_i.len() < 2 {
                continue;
            }
            for j in (i + 1)..nfps.len() {
                let (ref nfp_j, min_j, max_j) = nfps[j];
                if nfp_j.len() < 2
                    || max_i.x < min_j.x - 1.0e-3
                    || min_i.x > max_j.x + 1.0e-3
                    || max_i.y < min_j.y - 1.0e-3
                    || min_i.y > max_j.y + 1.0e-3
                {
                    continue;
                }
                for ei in 0..nfp_i.len() {
                    let a0 = nfp_i[ei];
                    let a1 = nfp_i[(ei + 1) % nfp_i.len()];
                    for ej in 0..nfp_j.len() {
                        let b0 = nfp_j[ej];
                        let b1 = nfp_j[(ej + 1) % nfp_j.len()];
                        if let Some(hit) = segment_intersection_2d(a0, a1, b0, b1) {
                            candidates.push(hit);
                        }
                    }
                }
            }
        }

        // Filter candidates inside any NFP; if somehow none pass, add radial fallback samples
        let evaluate_candidate = |cand_t: Vec2, best_choice: &mut Option<(u8, Vec2, f32)>| {
            for (nfp, nmin, nmax) in &nfps {
                if cand_t.x <= nmin.x || cand_t.x >= nmax.x || cand_t.y <= nmin.y || cand_t.y >= nmax.y {
                    continue;
                }
                if point_strictly_inside_convex(cand_t, nfp, 2.0e-3) {
                    return;
                }
            }

            let new_min = cur_min.min(cand_t + var.unpadded_min);
            let new_max = cur_max.max(cand_t + var.unpadded_max);
            let span = new_max - new_min;
            let new_center = 0.5 * (new_min + new_max);
            let radial_dist_sq = (cand_t + var.unpadded_center - cur_center).length_squared();

            let score = match bed.shape {
                BedShape::Rectangular => {
                    let overflow = (span.x - usable_w).max(0.0) + (span.y - usable_d).max(0.0);
                    overflow * 100_000.0
                        + span.x * span.y
                        + (span.x + span.y) * 8.0
                        + radial_dist_sq * 0.25
                }
                BedShape::Circular => {
                    let mut max_r_sq = 0.0f32;
                    for (p_idx, st) in placed.iter().enumerate() {
                        let shift = st.translation - new_center;
                        for &v in placed_unpadded[p_idx] {
                            max_r_sq = max_r_sq.max((v + shift).length_squared());
                        }
                    }
                    let cand_shift = cand_t - new_center;
                    for &v in &var.unpadded {
                        max_r_sq = max_r_sq.max((v + cand_shift).length_squared());
                    }
                    let overflow = (max_r_sq.sqrt() - usable_r).max(0.0);
                    overflow * 100_000.0
                        + max_r_sq * std::f32::consts::PI
                        + radial_dist_sq * 0.25
                }
            };

            if best_choice
                .as_ref()
                .is_none_or(|&(_, _, bsc)| score < bsc)
            {
                *best_choice = Some((var.rot_steps, cand_t, score));
            }
        };

        let before_found = best_choice.is_some();
        for &cand_t in &candidates {
            evaluate_candidate(cand_t, &mut best_choice);
        }
        if !before_found && best_choice.is_none() {
            let safe_r = max_nfp_r + 2.0;
            for k in 0..16 {
                let ang = (k as f32) * (std::f32::consts::TAU / 16.0);
                let pt = cur_center + Vec2::new(ang.cos(), ang.sin()) * safe_r - var.unpadded_center;
                evaluate_candidate(pt, &mut best_choice);
            }
        }
    }

    best_choice.map(|(rot_steps, translation, _)| PlacedState {
        item_idx,
        rot_steps,
        translation,
    })
}

#[inline]
fn precomputed_item_index(target: &PrecomputedItem, slice: &[PrecomputedItem]) -> Option<usize> {
    let base_ptr = slice.as_ptr() as usize;
    let tgt_ptr = (target as *const PrecomputedItem) as usize;
    if tgt_ptr < base_ptr {
        return None;
    }
    let byte_off = tgt_ptr - base_ptr;
    let stride = std::mem::size_of::<PrecomputedItem>();
    if stride == 0 || byte_off % stride != 0 {
        return None;
    }
    let idx = byte_off / stride;
    if idx < slice.len() {
        Some(idx)
    } else {
        None
    }
}

fn evaluate_layout_score(
    precomputed: &[PrecomputedItem],
    states: &[PlacedState],
    bed: &PrintBedConfig,
    cfg: &ArrangementConfig,
) -> f32 {
    if states.is_empty() {
        return 0.0;
    }
    let mut all_min = Vec2::splat(f32::MAX);
    let mut all_max = Vec2::splat(f32::MIN);
    for st in states {
        let var = &precomputed[st.item_idx].variants[st.rot_steps as usize];
        all_min = all_min.min(st.translation + var.unpadded_min);
        all_max = all_max.max(st.translation + var.unpadded_max);
    }
    let span = all_max - all_min;
    let center = 0.5 * (all_min + all_max);

    let mut radial_moment = 0.0f32;
    for st in states {
        let var = &precomputed[st.item_idx].variants[st.rot_steps as usize];
        let c = st.translation + var.unpadded_center - center;
        radial_moment += c.length_squared();
    }

    match bed.shape {
        BedShape::Rectangular => {
            let usable_w = (bed.width_x - 2.0 * cfg.bed_edge_margin_mm).max(1.0);
            let usable_d = (bed.depth_y - 2.0 * cfg.bed_edge_margin_mm).max(1.0);
            let overflow = (span.x - usable_w).max(0.0) + (span.y - usable_d).max(0.0);
            overflow * 100_000.0 + span.x * span.y + (span.x + span.y) * 8.0 + 0.02 * radial_moment
        }
        BedShape::Circular => {
            let usable_r = (0.5 * bed.width_x - cfg.bed_edge_margin_mm).max(1.0);
            let mut max_r_sq = 0.0f32;
            for st in states {
                let var = &precomputed[st.item_idx].variants[st.rot_steps as usize];
                let shift = st.translation - center;
                for &v in &var.unpadded {
                    max_r_sq = max_r_sq.max((v + shift).length_squared());
                }
            }
            let overflow = (max_r_sq.sqrt() - usable_r).max(0.0);
            overflow * 100_000.0 + max_r_sq * std::f32::consts::PI + 0.02 * radial_moment
        }
    }
}

fn is_poly_within_bed(poly: &[Vec2], shift: Vec2, bed: &PrintBedConfig, margin: f32) -> bool {
    let eps = 1.0e-3;
    match bed.shape {
        BedShape::Rectangular => {
            let half_x = (0.5 * bed.width_x - margin).max(1.0) + eps;
            let half_y = (0.5 * bed.depth_y - margin).max(1.0) + eps;
            poly.iter().all(|&v| {
                let p = v + shift;
                p.x >= -half_x && p.x <= half_x && p.y >= -half_y && p.y <= half_y
            })
        }
        BedShape::Circular => {
            let max_r = (0.5 * bed.width_x - margin).max(1.0) + eps;
            let max_r_sq = max_r * max_r;
            poly.iter().all(|&v| (v + shift).length_squared() <= max_r_sq)
        }
    }
}

// ============================================================================
// Exact 2D Convex Polygon & Minkowski Sum Geometry Primitives
// ============================================================================

/// Computes the 2D CCW convex hull of `pts` using Andrew's monotone chain algorithm.
pub fn convex_hull_2d(pts: &[Vec2]) -> Vec<Vec2> {
    let mut sorted: Vec<Vec2> = pts.iter().copied().filter(|p| p.is_finite()).collect();
    if sorted.len() <= 1 {
        return sorted;
    }
    sorted.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.y.partial_cmp(&b.y).unwrap_or(std::cmp::Ordering::Equal))
    });
    sorted.dedup_by(|a, b| (*a - *b).length_squared() < 1.0e-6);
    if sorted.len() <= 2 {
        return sorted;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| -> f32 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    };
    let mut lower: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1.0e-5 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1.0e-5 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Rotates a polygon CCW around `(0, 0)` by `steps * 90°`.
#[inline]
pub fn rotate_poly_90(poly: &[Vec2], steps: u8) -> Vec<Vec2> {
    let s = steps % 4;
    if s == 0 {
        return poly.to_vec();
    }
    poly.iter()
        .map(|&p| match s {
            1 => Vec2::new(-p.y, p.x),
            2 => Vec2::new(-p.x, -p.y),
            _ => Vec2::new(p.y, -p.x),
        })
        .collect()
}

fn circumscribed_regular_polygon(inradius: f32, sides: usize) -> Vec<Vec2> {
    let n = sides.max(4);
    let r = (inradius.max(0.001)) / (std::f32::consts::PI / (n as f32)).cos();
    (0..n)
        .map(|k| {
            let ang = (k as f32) * (std::f32::consts::TAU / (n as f32));
            Vec2::new(r * ang.cos(), r * ang.sin())
        })
        .collect()
}

/// Exact $O(|A| + |B|)$ Minkowski sum $A \oplus B$ for CCW convex polygons.
fn minkowski_sum_convex(a: &[Vec2], b: &[Vec2]) -> Vec<Vec2> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    if a.len() < 3 || b.len() < 3 {
        let mut pts = Vec::with_capacity(a.len() * b.len());
        for &pa in a {
            for &pb in b {
                pts.push(pa + pb);
            }
        }
        return convex_hull_2d(&pts);
    }

    let bottom_left_idx = |poly: &[Vec2]| -> usize {
        poly.iter()
            .enumerate()
            .min_by(|(_, p), (_, q)| {
                p.y.partial_cmp(&q.y)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| p.x.partial_cmp(&q.x).unwrap_or(std::cmp::Ordering::Equal))
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let na = a.len();
    let nb = b.len();
    let ia0 = bottom_left_idx(a);
    let ib0 = bottom_left_idx(b);

    let mut out: Vec<Vec2> = Vec::with_capacity(na + nb);
    let mut sa = 0usize;
    let mut sb = 0usize;

    while sa < na || sb < nb {
        let ia = (ia0 + sa) % na;
        let ib = (ib0 + sb) % nb;
        let cand = a[ia] + b[ib];
        if out
            .last()
            .is_none_or(|&prev| (cand - prev).length_squared() > 1.0e-8)
        {
            out.push(cand);
        }
        if sa == na {
            sb += 1;
        } else if sb == nb {
            sa += 1;
        } else {
            let ea = a[(ia + 1) % na] - a[ia];
            let eb = b[(ib + 1) % nb] - b[ib];
            let cross = ea.x * eb.y - ea.y * eb.x;
            if cross > 1.0e-5 {
                sa += 1;
            } else if cross < -1.0e-5 {
                sb += 1;
            } else {
                sa += 1;
                sb += 1;
            }
        }
    }

    if out.len() >= 2 && (*out.last().unwrap() - out[0]).length_squared() <= 1.0e-8 {
        out.pop();
    }
    if out.len() >= 3 {
        // Guard against near-collinear merged edges
        let mut clean: Vec<Vec2> = Vec::with_capacity(out.len());
        for &p in &out {
            while clean.len() >= 2 {
                let o = clean[clean.len() - 2];
                let q = clean[clean.len() - 1];
                let c = (q.x - o.x) * (p.y - o.y) - (q.y - o.y) * (p.x - o.x);
                if c <= 1.0e-5 {
                    clean.pop();
                } else {
                    break;
                }
            }
            clean.push(p);
        }
        if clean.len() >= 3 {
            return clean;
        }
    }
    convex_hull_2d(&out)
}

#[inline]
fn poly_aabb(poly: &[Vec2]) -> (Vec2, Vec2) {
    let mut min_p = Vec2::splat(f32::MAX);
    let mut max_p = Vec2::splat(f32::MIN);
    for &p in poly {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    if !min_p.is_finite() || min_p.x > max_p.x {
        (Vec2::ZERO, Vec2::ZERO)
    } else {
        (min_p, max_p)
    }
}

fn poly_area(poly: &[Vec2]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a.x * b.y - a.y * b.x;
    }
    0.5 * sum.abs()
}

fn poly_perimeter(poly: &[Vec2]) -> f32 {
    if poly.len() < 2 {
        return 0.0;
    }
    (0..poly.len())
        .map(|i| (poly[(i + 1) % poly.len()] - poly[i]).length())
        .sum()
}

fn poly_diameter(poly: &[Vec2]) -> f32 {
    let mut max_d_sq = 0.0f32;
    for i in 0..poly.len() {
        for j in (i + 1)..poly.len() {
            max_d_sq = max_d_sq.max((poly[j] - poly[i]).length_squared());
        }
    }
    max_d_sq.sqrt()
}

/// Returns `true` iff `p` lies strictly inside CCW convex polygon `poly` by more than `eps` (mm).
#[inline]
fn point_strictly_inside_convex(p: Vec2, poly: &[Vec2], eps: f32) -> bool {
    if poly.len() < 3 {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let edge = b - a;
        let len = edge.length();
        if len <= 1.0e-7 {
            continue;
        }
        let inward = (edge.x * (p.y - a.y) - edge.y * (p.x - a.x)) / len;
        if inward <= eps {
            return false;
        }
    }
    true
}

#[inline]
fn closest_point_on_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1.0e-10 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

#[inline]
fn segment_intersection_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<Vec2> {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() <= 1.0e-7 {
        return None;
    }
    let qp = b0 - a0;
    let t = (qp.x * s.y - qp.y * s.x) / denom;
    let u = (qp.x * r.y - qp.y * r.x) / denom;
    if (-1.0e-5..=1.0 + 1.0e-5).contains(&t) && (-1.0e-5..=1.0 + 1.0e-5).contains(&u) {
        Some(a0 + r * t.clamp(0.0, 1.0))
    } else {
        None
    }
}

#[cfg(test)]
fn point_in_convex_or_boundary(p: Vec2, poly: &[Vec2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let edge = b - a;
        let len = edge.length();
        if len <= 1.0e-7 {
            continue;
        }
        let inward = (edge.x * (p.y - a.y) - edge.y * (p.x - a.x)) / len;
        if inward < -1.0e-4 {
            return false;
        }
    }
    true
}

/// Exact minimum Euclidean distance between two 2D convex polygons (`0.0` if overlapping/touching).
#[cfg(test)]
fn convex_polygons_min_distance(a: &[Vec2], b: &[Vec2]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a.iter().any(|&p| point_in_convex_or_boundary(p, b))
        || b.iter().any(|&p| point_in_convex_or_boundary(p, a))
    {
        return 0.0;
    }
    if a.len() >= 2 && b.len() >= 2 {
        for i in 0..a.len() {
            for j in 0..b.len() {
                if segment_intersection_2d(a[i], a[(i + 1) % a.len()], b[j], b[(j + 1) % b.len()])
                    .is_some()
                {
                    return 0.0;
                }
            }
        }
    }
    let mut min_d = f32::MAX;
    for &pa in a {
        for j in 0..b.len() {
            let cp = closest_point_on_segment_2d(pa, b[j], b[(j + 1) % b.len()]);
            min_d = min_d.min((pa - cp).length());
        }
    }
    for &pb in b {
        for i in 0..a.len() {
            let cp = closest_point_on_segment_2d(pb, a[i], a[(i + 1) % a.len()]);
            min_d = min_d.min((pb - cp).length());
        }
    }
    min_d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_item(id: u64, hx: f32, hy: f32, height_z: f32) -> ArrangeItem {
        ArrangeItem {
            object_id: id,
            half_extents_xy: Vec2::new(hx, hy),
            center_offset_xy: Vec2::ZERO,
            height_z,
            hull_xy: Vec::new(),
        }
    }

    fn placed_hull(item: &ArrangeItem, p: &ArrangePlacement) -> Vec<Vec2> {
        let base = if item.hull_xy.is_empty() {
            fallback_box_from_item(item)
        } else {
            convex_hull_2d(&item.hull_xy)
        };
        let rot = rotate_poly_90(&base, p.rotation_z_steps);
        let shift = Vec2::new(p.target_x, p.target_y);
        rot.into_iter().map(|v| v + shift).collect()
    }

    #[test]
    fn test_auto_arrange_non_overlapping_and_bbox_centered() {
        let items = vec![
            box_item(1, 15.0, 15.0, 20.0),
            box_item(2, 20.0, 20.0, 85.0),
            box_item(3, 12.0, 18.0, 45.0),
        ];

        let bed = PrintBedConfig::default();
        let cfg = ArrangementConfig::default();
        let placements = auto_arrange_plate(&items, &bed, &cfg);

        assert_eq!(placements.len(), 3);
        assert!(placements.iter().all(|p| p.fits_on_bed));

        let mut all_min = Vec2::splat(f32::MAX);
        let mut all_max = Vec2::splat(f32::MIN);
        let hulls: Vec<Vec<Vec2>> = placements
            .iter()
            .map(|p| {
                let it = items.iter().find(|x| x.object_id == p.object_id).unwrap();
                let h = placed_hull(it, p);
                let (hmin, hmax) = poly_aabb(&h);
                all_min = all_min.min(hmin);
                all_max = all_max.max(hmax);
                h
            })
            .collect();

        // Bounding-box center of the final arrangement must be at (0, 0)
        let center = 0.5 * (all_min + all_max);
        assert!(
            center.length() < 1.0e-3,
            "Expected arrangement bbox center at (0,0), got {:?}",
            center
        );

        // Verify true Euclidean clearance >= part_clearance_mm between every pair
        for i in 0..hulls.len() {
            for j in (i + 1)..hulls.len() {
                let d = convex_polygons_min_distance(&hulls[i], &hulls[j]);
                assert!(
                    d >= cfg.part_clearance_mm - 1.0e-2,
                    "Pair ({}, {}) clearance {d:.3} < {:.3}",
                    placements[i].object_id,
                    placements[j].object_id,
                    cfg.part_clearance_mm
                );
            }
        }
    }

    #[test]
    fn test_convex_hull_right_triangles_nest_tighter_than_aabbs() {
        // Two 40x40 mm right triangles: side-by-side AABBs require >= 84 x 40 = 3360 mm^2.
        // Convex-hull nesting with 90° rotations pairs them hypotenuse-to-hypotenuse well below 2500 mm^2.
        let tri = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(40.0, 0.0),
            Vec2::new(0.0, 40.0),
        ];
        let items = vec![
            ArrangeItem {
                object_id: 1,
                half_extents_xy: Vec2::new(20.0, 20.0),
                center_offset_xy: Vec2::new(20.0, 20.0),
                height_z: 15.0,
                hull_xy: tri.clone(),
            },
            ArrangeItem {
                object_id: 2,
                half_extents_xy: Vec2::new(20.0, 20.0),
                center_offset_xy: Vec2::new(20.0, 20.0),
                height_z: 15.0,
                hull_xy: tri,
            },
        ];

        let bed = PrintBedConfig::default();
        let cfg = ArrangementConfig::default();
        let placements = auto_arrange_plate(&items, &bed, &cfg);
        assert_eq!(placements.len(), 2);
        assert!(placements.iter().all(|p| p.fits_on_bed));

        let h0 = placed_hull(&items[0], &placements[0]);
        let h1 = placed_hull(&items[1], &placements[1]);
        let dist = convex_polygons_min_distance(&h0, &h1);
        assert!(
            dist >= cfg.part_clearance_mm - 1.0e-2,
            "Triangles must maintain part clearance {dist:.3} >= {:.3}",
            cfg.part_clearance_mm
        );

        let (min0, max0) = poly_aabb(&h0);
        let (min1, max1) = poly_aabb(&h1);
        let span = max0.max(max1) - min0.min(min1);
        let bbox_area = span.x * span.y;
        assert!(
            bbox_area < 2500.0,
            "Expected hypotenuse-to-hypotenuse nesting bbox area < 2500 mm^2 (vs 3360 for AABBs), got {bbox_area:.1} (span={span:?})"
        );
    }

    #[test]
    fn test_90_deg_rotations_pack_long_bars_and_respect_disable_flag() {
        // Three 90 x 20 mm bars given vertically (20 x 90) on a 110 x 80 mm bed (usable 100 x 70 mm):
        // Cannot fit vertically (90 > 70), but fit horizontally (90 <= 100, 3*20 + 2*2 = 64 <= 70) when rotated 90°!
        let items: Vec<ArrangeItem> = (1..=3)
            .map(|id| ArrangeItem {
                object_id: id,
                half_extents_xy: Vec2::new(10.0, 45.0),
                center_offset_xy: Vec2::ZERO,
                height_z: 10.0,
                hull_xy: Vec::new(),
            })
            .collect();
        let bed = PrintBedConfig {
            shape: BedShape::Rectangular,
            width_x: 110.0,
            depth_y: 80.0,
            ..Default::default()
        };
        let mut cfg = ArrangementConfig {
            part_clearance_mm: 2.0,
            bed_edge_margin_mm: 5.0,
            allow_90_deg_rotations: true,
            ..Default::default()
        };

        let rotated = auto_arrange_plate(&items, &bed, &cfg);
        assert!(
            rotated.iter().all(|p| p.fits_on_bed),
            "All 3 bars should fit when 90-deg rotations are allowed: {:?}",
            rotated
        );
        assert!(
            rotated.iter().all(|p| p.rotation_z_steps % 2 == 1),
            "All 3 bars should rotate 90° or 270° to align with 110 mm X width"
        );

        cfg.allow_90_deg_rotations = false;
        let unrotated = auto_arrange_plate(&items, &bed, &cfg);
        assert!(unrotated.iter().all(|p| p.rotation_z_steps == 0));
        assert!(unrotated.iter().all(|p| !p.fits_on_bed));
    }

    #[test]
    fn test_circular_bed_and_offcenter_origin_convex_nesting() {
        // Off-center hexagonal-ish polygons on a 180 mm circular bed
        let poly = vec![
            Vec2::new(10.0, 5.0),
            Vec2::new(40.0, 5.0),
            Vec2::new(50.0, 25.0),
            Vec2::new(35.0, 40.0),
            Vec2::new(15.0, 35.0),
        ];
        let (pmin, pmax) = poly_aabb(&poly);
        let items: Vec<ArrangeItem> = (1..=4)
            .map(|id| ArrangeItem {
                object_id: id,
                half_extents_xy: 0.5 * (pmax - pmin),
                center_offset_xy: 0.5 * (pmin + pmax),
                height_z: (id as f32) * 12.0,
                hull_xy: poly.clone(),
            })
            .collect();

        let bed = PrintBedConfig {
            shape: BedShape::Circular,
            width_x: 180.0,
            depth_y: 180.0,
            ..Default::default()
        };
        let cfg = ArrangementConfig {
            part_clearance_mm: 4.0,
            bed_edge_margin_mm: 5.0,
            allow_90_deg_rotations: true,
            ..Default::default()
        };

        let placements = auto_arrange_plate(&items, &bed, &cfg);
        assert_eq!(placements.len(), 4);
        assert!(placements.iter().all(|p| p.fits_on_bed));

        let max_r = 0.5 * bed.width_x - cfg.bed_edge_margin_mm + 1.0e-2;
        let mut hulls = Vec::new();
        let mut all_min = Vec2::splat(f32::MAX);
        let mut all_max = Vec2::splat(f32::MIN);
        for p in &placements {
            let it = items.iter().find(|x| x.object_id == p.object_id).unwrap();
            let h = placed_hull(it, p);
            for &v in &h {
                assert!(
                    v.length() <= max_r,
                    "Vertex {v:?} exceeds circular bed radius {max_r}"
                );
                all_min = all_min.min(v);
                all_max = all_max.max(v);
            }
            hulls.push(h);
        }

        let bbox_center = 0.5 * (all_min + all_max);
        assert!(bbox_center.length() < 1.0e-3);

        for i in 0..hulls.len() {
            for j in (i + 1)..hulls.len() {
                let d = convex_polygons_min_distance(&hulls[i], &hulls[j]);
                assert!(d >= cfg.part_clearance_mm - 1.0e-2);
            }
        }
    }
}
