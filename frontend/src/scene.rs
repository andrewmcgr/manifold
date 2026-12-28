use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology};
use bevy::render::render_asset::RenderAssetUsages;
use bevy::render::renderer::RenderDevice;
use bevy::tasks::{Task};
use bevy::window::PrimaryWindow;
use bevy_egui::EguiContexts;
use wgpu::util::DeviceExt;

use crate::arrange::{auto_arrange_plate, project_hull_shadow_xy, ArrangeItem};
use crate::bridge::ffi::{self, RenderVertex};
use crate::config::{
    BedShape, ClearanceProfileMode, ObjectFilamentMode, PointNormalHint, PrintSequenceMode,
    SlicerConfig, SurfaceFaceHint, SurfaceHintMode,
};
use crate::field_vis::SliceAxis;
use crate::hull::{
    build_surface_patches, ray_intersect_triangle, rotation_to_place_face_on_bed,
    SimplifiedConvexHull, SurfacePatch, MAX_SIMPLIFIED_HULL_FACES,
};
use crate::io::{compute_vertex_bounds, scale_vertices_in_frame, LoadedBatchReport, LoadedObjectData};

/// Active user editing tool mode selectable from the top/side toolbar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolMode {
    #[default]
    Select,
    MoveOnBed,
    Rotate,
    PlaceOnFace,
    /// Select STEP B-Rep faces or contiguous planar mesh patches to suggest $\nabla \tau \parallel \pm \hat{\mathbf{n}}_{\text{face}}$ (isosurfaces conformal/tangent to the face).
    SurfaceHintOrthogonal,
    /// Select STEP B-Rep faces or contiguous planar mesh patches to suggest $\nabla \tau \perp \hat{\mathbf{n}}_{\text{face}}$ (isosurfaces orthogonal to the face).
    SurfaceHintTangent,
    /// Select STEP B-Rep faces or contiguous planar mesh patches to erode $N$ layers of the core
    /// and slice $N$ conformal SDF skin layers parallel to $\phi_{\text{sdf}} = 0$.
    SurfaceHintConformalSkin,
    /// Place & orient 3D point normal hints in space (on the active 2D slice plane or object surface).
    PointHint,
}

impl ToolMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Select => "Select / Orbit",
            Self::MoveOnBed => "Move on Bed (XY)",
            Self::Rotate => "Rotate / Orient",
            Self::PlaceOnFace => "Place on Face (Hull)",
            Self::SurfaceHintOrthogonal => "Hint: Face ⊥ Normal (Conformal)",
            Self::SurfaceHintTangent => "Hint: Face ∥ Normal (⊥ Layers)",
            Self::SurfaceHintConformalSkin => "Hint: Conformal Skin (SDF Layers)",
            Self::PointHint => "Hint: 3D Point Normal",
        }
    }
}

/// Marker component linking a Bevy 3D mesh `Entity` back to its backend `object_id`.
#[derive(Component, Clone, Copy, Debug)]
pub struct CadObjectEntity {
    pub object_id: u64,
}

/// Interactive 3D orbit camera controller for the build-plate viewport.
#[derive(Component)]
pub struct OrbitCamera {
    pub focus: Vec3,
    pub radius: f32,
    pub yaw: f32,
    pub pitch: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            focus: Vec3::new(0.0, 0.0, 25.0),
            radius: 340.0,
            yaw: -std::f32::consts::FRAC_PI_4,
            pitch: 0.52,
        }
    }
}

/// Metadata for a single build plate in the workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildPlateInfo {
    pub name: String,
}

/// Complete state of a single loaded object on the build plate.
pub struct SceneObject {
    pub object_id: u64,
    pub name: String,
    pub source_file: String,
    pub has_brep: bool,
    /// Hierarchical STEP assembly path from root assembly to leaf component/body.
    pub assembly_path: Vec<String>,
    /// Original 3D CAD assembly coordinates `(X, Y, Z)` for Orca-style 3D Assembly View.
    pub assembly_translation: Vec3,
    /// Saved build-plate translation while viewing in 3D Assembly View.
    pub saved_plate_translation: Vec3,
    /// Saved build-plate rotation while viewing in 3D Assembly View.
    pub saved_plate_rotation: Quat,
    /// STEP material / appearance name extracted from XCAF or STEP product metadata (if present).
    pub step_material_name: String,
    /// STEP material density ($\text{g/cm}^3$) extracted from XCAF material metadata (`0.0` if unspecified).
    pub step_material_density_g_cm3: f32,
    pub printable: bool,
    pub plate_index: usize,
    pub entity: Entity,
    pub mesh_handle: Handle<Mesh>,
    pub material_handle: Handle<StandardMaterial>,
    pub base_vertices: Vec<RenderVertex>,
    pub scale_factors: Vec3,
    pub scale_rotation: Quat,
    pub cached_rotation: Quat,
    pub lock_scale_axes: bool,
    pub vertices: Vec<RenderVertex>,
    pub indices: Vec<u32>,
    pub local_min: Vec3,
    pub local_max: Vec3,
    pub hull: SimplifiedConvexHull,
    pub surface_patches: Vec<SurfacePatch>,
    pub triangle_to_patch: Vec<u32>,
    pub triangle_filament_slots: Vec<u8>,
    pub vertex_filament_slots: Vec<u8>,
    pub triangle_colors_rgba: Vec<u32>,
    pub vertex_colors_rgba: Vec<[u8; 4]>,
    pub filament_mode: ObjectFilamentMode,
    pub custom_color_srgba: Option<[f32; 4]>,
    pub vertex_buffer: Option<wgpu::Buffer>,
    pub index_buffer: Option<wgpu::Buffer>,
    pub visible: bool,
}

impl SceneObject {
    /// Computes the exact world-space AABB `(world_min, world_max)` for the object
    /// under `transform`.
    pub fn compute_world_aabb(&self, transform: &Transform) -> (Vec3, Vec3) {
        if self.vertices.is_empty() {
            return (transform.translation, transform.translation);
        }
        if transform.rotation.angle_between(Quat::IDENTITY) < 1.0e-6
            && (transform.scale - Vec3::ONE).abs().max_element() < 1.0e-6
        {
            return (
                self.local_min + transform.translation,
                self.local_max + transform.translation,
            );
        }

        let mut min_pt = Vec3::splat(f32::INFINITY);
        let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
        for v in &self.vertices {
            let wp = transform.transform_point(Vec3::new(v.x, v.y, v.z));
            min_pt = min_pt.min(wp);
            max_pt = max_pt.max(wp);
        }

        if min_pt.x.is_infinite() {
            (transform.translation, transform.translation)
        } else {
            (min_pt, max_pt)
        }
    }

    /// Computes the unscaled (`100%`) world-space AABB `(min_pt, max_pt)` of `self.base_vertices`
    /// under `rotation`.
    pub fn compute_base_world_aabb(&self, rotation: Quat) -> (Vec3, Vec3) {
        let src = if self.base_vertices.is_empty() {
            &self.vertices
        } else {
            &self.base_vertices
        };
        if src.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let rot = if rotation.is_finite() && rotation.length_squared() > 1.0e-8 {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let mut min_pt = Vec3::splat(f32::INFINITY);
        let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
        for bv in src {
            let pw = rot * Vec3::new(bv.x, bv.y, bv.z);
            min_pt = min_pt.min(pw);
            max_pt = max_pt.max(pw);
        }
        (min_pt, max_pt)
    }

    /// Scales this object's mesh from `self.base_vertices` by `new_scale` along the axes of
    /// `new_scale_rotation`, updating the C++ backend, Bevy `Mesh` & frustum `Aabb`, `wgpu`
    /// vertex buffer, convex hull, surface patches, and any 3D point normal hints.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_scale_in_frame(
        &mut self,
        commands: &mut Commands,
        render_device: Option<&RenderDevice>,
        meshes: &mut Assets<Mesh>,
        config: &mut SlicerConfig,
        vis_state: &mut crate::field_vis::FieldVisualizationState,
        new_scale: Vec3,
        new_scale_rotation: Quat,
    ) -> bool {
        let clamped_scale = Vec3::new(
            if new_scale.x.is_finite() { new_scale.x } else { 1.0 },
            if new_scale.y.is_finite() { new_scale.y } else { 1.0 },
            if new_scale.z.is_finite() { new_scale.z } else { 1.0 },
        )
        .clamp(Vec3::splat(0.001), Vec3::splat(1000.0));
        let norm_rot = if new_scale_rotation.is_finite() && new_scale_rotation.length_squared() > 1.0e-8
        {
            new_scale_rotation.normalize()
        } else {
            Quat::IDENTITY
        };

        let is_uniform = (clamped_scale.x - clamped_scale.y).abs() < 1.0e-6
            && (clamped_scale.y - clamped_scale.z).abs() < 1.0e-6;
        let rot_unchanged = is_uniform || self.scale_rotation.angle_between(norm_rot) < 1.0e-5;
        if (clamped_scale - self.scale_factors).abs().max_element() < 1.0e-6 && rot_unchanged {
            return false;
        }

        if self.base_vertices.is_empty() {
            self.base_vertices = self.vertices.clone();
        }
        if self.base_vertices.is_empty() {
            return false;
        }

        let old_scale = self.scale_factors.max(Vec3::splat(0.001));
        let old_rot = self.scale_rotation;
        let (old_bmin, old_bmax) = self.compute_base_world_aabb(old_rot);
        let old_pivot = Vec3::new(
            0.5 * (old_bmin.x + old_bmax.x),
            0.5 * (old_bmin.y + old_bmax.y),
            old_bmin.z,
        );
        let (new_bmin, new_bmax) = self.compute_base_world_aabb(norm_rot);
        let new_pivot = Vec3::new(
            0.5 * (new_bmin.x + new_bmax.x),
            0.5 * (new_bmin.y + new_bmax.y),
            new_bmin.z,
        );

        let _ = ffi::set_object_scale(
            self.object_id,
            clamped_scale.to_array(),
            norm_rot.to_array(),
        );

        self.vertices = scale_vertices_in_frame(&self.base_vertices, clamped_scale, norm_rot);
        self.scale_factors = clamped_scale;
        self.scale_rotation = norm_rot;
        let (lmin, lmax) = compute_vertex_bounds(&self.vertices);
        self.local_min = lmin;
        self.local_max = lmax;
        self.hull = SimplifiedConvexHull::from_vertices(&self.vertices, MAX_SIMPLIFIED_HULL_FACES);
        let (patches, tri_to_patch) =
            build_surface_patches(&self.vertices, &self.indices, &self.triangle_to_patch);
        self.surface_patches = patches;
        self.triangle_to_patch = tri_to_patch;

        if let Some(mesh) = meshes.get_mut(&self.mesh_handle) {
            let mut positions = Vec::with_capacity(self.vertices.len());
            let mut normals = Vec::with_capacity(self.vertices.len());
            for v in &self.vertices {
                positions.push([v.x, v.y, v.z]);
                normals.push([v.nx, v.ny, v.nz]);
            }
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        }

        commands
            .entity(self.entity)
            .insert(bevy::render::primitives::Aabb::from_min_max(
                self.local_min,
                self.local_max,
            ));

        if let Some(device) = render_device {
            let wgpu_device = device.wgpu_device();
            let vertex_bytes: &[u8] = bytemuck::cast_slice(&self.vertices);
            self.vertex_buffer = Some(wgpu_device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("occt_tessellated_vertex_buffer"),
                    contents: vertex_bytes,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        // Transform any 3D point normal hints attached to this object so they stay locked to the mesh
        let old_rot_inv = old_rot.inverse();
        let new_rot_inv = norm_rot.inverse();
        for ph in config
            .eikonal
            .point_hints
            .iter_mut()
            .filter(|h| h.object_id == self.object_id)
        {
            let p_local_old = Vec3::from_array(ph.local_position);
            let pw_old = old_rot * p_local_old;
            let pw_base = old_pivot + (pw_old - old_pivot) / old_scale;
            let p_base_local = old_rot_inv * pw_base;

            let pw_new_base = norm_rot * p_base_local;
            let pw_new = new_pivot + (pw_new_base - new_pivot) * clamped_scale;
            let p_local_new = new_rot_inv * pw_new;
            ph.local_position = p_local_new.to_array();

            let d_local_old = Vec3::from_array(ph.local_direction);
            let dw_old = old_rot * d_local_old;
            let dw_base = dw_old * old_scale;
            let d_base_local = old_rot_inv * dw_base;
            let dw_new_base = norm_rot * d_base_local;
            let dw_new = Vec3::new(
                dw_new_base.x / clamped_scale.x,
                dw_new_base.y / clamped_scale.y,
                dw_new_base.z / clamped_scale.z,
            );
            let d_local_new = (new_rot_inv * dw_new).normalize_or_zero();
            if d_local_new.length_squared() > 0.5 {
                ph.local_direction = d_local_new.to_array();
            }
        }

        vis_state.plate_unmixed_toolpaths.remove(&self.object_id);
        vis_state.plate_mixed_toolpaths.remove(&self.object_id);
        if vis_state.last_object_id == Some(self.object_id) {
            vis_state.available_fields.clear();
            vis_state.cached_stats = None;
            vis_state.cached_selected_layers = None;
            vis_state.cached_toolpaths = None;
            vis_state.cached_planned_gcode = None;
            vis_state.last_solved_field_rotation = None;
            vis_state.dirty_surface_colors = true;
            vis_state.mark_all_dirty();
        }

        true
    }

    /// Returns the sanitized Klipper `EXCLUDE_OBJECT_DEFINE NAME=...` identifier for this object.
    pub fn exclude_object_name(&self) -> String {
        crate::gcode::sanitize_exclude_object_name(&self.name, self.object_id)
    }

    /// Returns an explicit single-colour sRGBA override for this object when `custom_color_srgba`
    /// is set or when `filament_mode` is `SingleTool(t)` or `FilamentSlot(s)`.
    pub fn resolved_cad_tint_srgba(&self, config: &SlicerConfig) -> Option<[f32; 4]> {
        match self.filament_mode {
            ObjectFilamentMode::SingleTool(t) => config
                .tools
                .get(t)
                .or_else(|| config.tools.first())
                .map(|tool| tool.filament_color_srgba),
            ObjectFilamentMode::FilamentSlot(s) => Some(config.color_srgba_for_filament_slot(s)),
            _ => self.custom_color_srgba,
        }
    }

    /// Computes this object's closed 2D `exclude_object` convex-hull footprint polygon
    /// `[[x0,y0],[x1,y1],...,[x0,y0]]` and `[center_x, center_y]` in scene build-plate coordinates.
    pub fn compute_exclude_object_polygon_scene_xy(
        &self,
        transform: &Transform,
    ) -> (Vec<[f32; 2]>, [f32; 2]) {
        let mut min_pt = Vec3::splat(f32::INFINITY);
        let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
        let mut pts: Vec<[f32; 2]> = Vec::new();

        for face in &self.hull.faces {
            for &p in &face.polygon {
                let wp = transform.transform_point(p);
                min_pt = min_pt.min(wp);
                max_pt = max_pt.max(wp);
                pts.push([wp.x, wp.y]);
            }
        }

        let step = (self.vertices.len() / 1024).max(1);
        for v in self.vertices.iter().step_by(step) {
            let wp = transform.transform_point(Vec3::new(v.x, v.y, v.z));
            min_pt = min_pt.min(wp);
            max_pt = max_pt.max(wp);
            pts.push([wp.x, wp.y]);
        }

        if min_pt.x.is_infinite() {
            let c = [transform.translation.x, transform.translation.y];
            let poly = crate::gcode::build_exclude_object_hull_polygon_2d(Vec::new(), c, c);
            return (poly, c);
        }

        let bbox_min_xy = [min_pt.x, min_pt.y];
        let bbox_max_xy = [max_pt.x, max_pt.y];
        let center_xy = [
            0.5 * (bbox_min_xy[0] + bbox_max_xy[0]),
            0.5 * (bbox_min_xy[1] + bbox_max_xy[1]),
        ];
        let poly =
            crate::gcode::build_exclude_object_hull_polygon_2d(pts, bbox_min_xy, bbox_max_xy);
        (poly, center_xy)
    }

    /// Returns the object's closed 2D `exclude_object` polygon and center in scene coordinates,
    /// reusing the cached `PlannedGcodeResult::exclude_object_polygon_bed` when up-to-date for
    /// this object and falling back to [`Self::compute_exclude_object_polygon_scene_xy`].
    pub fn exclude_object_polygon_and_center_scene_xy(
        &self,
        transform: &Transform,
        config: &SlicerConfig,
        vis_state: &crate::field_vis::FieldVisualizationState,
    ) -> (Vec<[f32; 2]>, [f32; 2]) {
        let (mesh_poly, mesh_center) = self.compute_exclude_object_polygon_scene_xy(transform);
        if vis_state.last_object_id == Some(self.object_id) && !vis_state.dirty_planned_gcode {
            if let Some(ref planned) = vis_state.cached_planned_gcode {
                if planned.exclude_object_polygon_bed.len() >= 4 {
                    let gcode_offset = config.scene_to_gcode_offset();
                    let planned_scene_center = [
                        planned.exclude_object_center_bed[0] - gcode_offset.x,
                        planned.exclude_object_center_bed[1] - gcode_offset.y,
                    ];
                    let dx = planned_scene_center[0] - mesh_center[0];
                    let dy = planned_scene_center[1] - mesh_center[1];
                    if dx * dx + dy * dy <= 4.0 {
                        let poly_scene = planned
                            .exclude_object_polygon_bed
                            .iter()
                            .map(|&[x, y]| [x - gcode_offset.x, y - gcode_offset.y])
                            .collect();
                        return (poly_scene, planned_scene_center);
                    }
                }
            }
        }
        (mesh_poly, mesh_center)
    }

    /// Raycasts a world-space ray against this object's triangle mesh.
    pub fn raycast_mesh(&self, transform: &Transform, ray: Ray3d) -> Option<f32> {
        self.raycast_surface_patch(transform, ray)
            .map(|(_, _, _, world_dist)| world_dist)
    }

    /// Raycasts a world-space ray against this object's triangle mesh, returning
    /// `(patch_id, local_hit_point, local_hit_normal, world_distance)`.
    pub fn raycast_surface_patch(
        &self,
        transform: &Transform,
        ray: Ray3d,
    ) -> Option<(u32, Vec3, Vec3, f32)> {
        let (aabb_min, aabb_max) = self.compute_world_aabb(transform);
        if !ray_intersects_aabb(ray, aabb_min, aabb_max) {
            return None;
        }

        // Transform the ray into the object's local coordinate space for fast testing
        let inv_mat = transform.compute_matrix().inverse();
        let local_origin = inv_mat.transform_point3(ray.origin);
        let local_dir = inv_mat.transform_vector3(*ray.direction).normalize_or_zero();
        if local_dir.length_squared() < 1e-6 {
            return None;
        }

        let mut best_hit: Option<(usize, f32, Vec3)> = None;
        for (tri_idx, tri) in self.indices.chunks_exact(3).enumerate() {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= self.vertices.len() || i1 >= self.vertices.len() || i2 >= self.vertices.len() {
                continue;
            }
            let v0 = &self.vertices[i0];
            let v1 = &self.vertices[i1];
            let v2 = &self.vertices[i2];
            let p0 = Vec3::new(v0.x, v0.y, v0.z);
            let p1 = Vec3::new(v1.x, v1.y, v1.z);
            let p2 = Vec3::new(v2.x, v2.y, v2.z);
            if let Some(t) = ray_intersect_triangle(local_origin, local_dir, p0, p1, p2) {
                if best_hit.map_or(true, |(_, best_t, _)| t < best_t) {
                    let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                    best_hit = Some((tri_idx, t, n));
                }
            }
        }

        best_hit.map(|(tri_idx, t, tri_normal)| {
            let patch_id = self
                .triangle_to_patch
                .get(tri_idx)
                .copied()
                .unwrap_or(0);
            let patch_normal = self
                .surface_patches
                .get(patch_id as usize)
                .map(|p| p.normal)
                .unwrap_or(tri_normal);
            let local_hit = local_origin + local_dir * t;
            let world_hit = transform.transform_point(local_hit);
            let world_dist = ray.origin.distance(world_hit);
            (patch_id, local_hit, patch_normal, world_dist)
        })
    }
}

/// Adjusts `transform.translation.z` so that the rotated object's lowest point ($z_{\min}$)
/// rests flush on the print bed at $z = 0.0$.
pub fn snap_object_to_bed(obj: &SceneObject, transform: &mut Transform) {
    let (world_min, _) = obj.compute_world_aabb(transform);
    transform.translation.z -= world_min.z;
}

/// Central resource managing all build plates, objects on each plate, active editing tool,
/// selection, hover state, and background I/O tasks.
#[derive(Resource)]
pub struct BuildPlateState {
    pub plates: Vec<BuildPlateInfo>,
    pub active_plate_index: usize,
    pub objects: Vec<SceneObject>,
    pub selected_object_id: Option<u64>,
    pub tool_mode: ToolMode,
    pub hovered_hull_face: Option<usize>,
    pub hovered_surface_patch: Option<u32>,
    pub hovered_point_preview: Option<(Vec3, Vec3)>,
    pub selected_surface_hint_patch: Option<u32>,
    pub selected_point_hint_id: Option<u32>,
    pub ui_hovered_surface_hint_patch: Option<u32>,
    pub ui_hovered_point_hint_id: Option<u32>,
    pub is_dragging_point_hint_dir: bool,
    pub is_dragging_object: bool,
    pub hovered_purge_tower: bool,
    pub is_dragging_purge_tower: bool,
    pub drag_offset_xy: Vec2,
    pub clone_copies_count: u32,
    /// Whether to display `exclude_object` name labels on the build plate in the 3D viewport.
    pub show_object_labels: bool,
    /// Whether Orca-style 3D CAD Assembly View is active (showing all components in their original 3D STEP coordinates).
    pub assembly_view_active: bool,
    /// Radial 3D explode offset (mm) applied around the assembly centroid while in Assembly View.
    pub assembly_explode_mm: f32,
    /// Whether unselected (`!printable`) components render as translucent ghosts in Assembly View.
    pub assembly_ghost_unselected: bool,
    /// Whether unselected (`!printable`) components are hidden when viewing/arranging the build plate.
    pub hide_non_printable_on_plate: bool,
    /// Whether the Assembly Tree panel groups components by Material/Colour (`true`) or CAD Hierarchy (`false`).
    pub assembly_group_by_material: bool,
    /// Remembered `.3mf` file name when a Manifold `.3mf` project was loaded (used as the default on Save 3MF).
    pub project_3mf_filename: Option<String>,
    pub status_message: String,
    pub import_notices: Vec<String>,
    pub import_errors: Vec<String>,
    pub render_pipeline: Option<wgpu::RenderPipeline>,
    pub pending_load_task: Option<Task<Option<LoadedBatchReport>>>,
    pub pending_save_task: Option<Task<Option<Result<String, String>>>>,
}

impl Default for BuildPlateState {
    fn default() -> Self {
        Self {
            plates: vec![BuildPlateInfo {
                name: "Plate 1".to_string(),
            }],
            active_plate_index: 0,
            objects: Vec::new(),
            selected_object_id: None,
            tool_mode: ToolMode::default(),
            hovered_hull_face: None,
            hovered_surface_patch: None,
            hovered_point_preview: None,
            selected_surface_hint_patch: None,
            selected_point_hint_id: None,
            ui_hovered_surface_hint_patch: None,
            ui_hovered_point_hint_id: None,
            is_dragging_point_hint_dir: false,
            is_dragging_object: false,
            hovered_purge_tower: false,
            is_dragging_purge_tower: false,
            drag_offset_xy: Vec2::ZERO,
            clone_copies_count: 1,
            show_object_labels: true,
            assembly_view_active: false,
            assembly_explode_mm: 0.0,
            assembly_ghost_unselected: true,
            hide_non_printable_on_plate: true,
            assembly_group_by_material: false,
            project_3mf_filename: None,
            status_message: String::new(),
            import_notices: Vec::new(),
            import_errors: Vec::new(),
            render_pipeline: None,
            pending_load_task: None,
            pending_save_task: None,
        }
    }
}

impl BuildPlateState {
    pub fn selected_object(&self) -> Option<&SceneObject> {
        let id = self.selected_object_id?;
        self.objects.iter().find(|o| o.object_id == id)
    }

    /// Returns `true` when the workspace contains a multi-part STEP assembly or STEP material/hierarchy metadata.
    pub fn has_step_assembly(&self) -> bool {
        (self.objects.len() > 1 && self.objects.iter().any(|o| o.has_brep))
            || self
                .objects
                .iter()
                .any(|o| o.assembly_path.len() > 1 || !o.step_material_name.is_empty())
    }

    pub fn active_plate_name(&self) -> &str {
        self.plates
            .get(self.active_plate_index)
            .map(|p| p.name.as_str())
            .unwrap_or("Plate 1")
    }

    pub fn plate_object_count(&self, plate_idx: usize) -> usize {
        self.objects
            .iter()
            .filter(|o| o.plate_index == plate_idx)
            .count()
    }

    pub fn active_plate_object_count(&self) -> usize {
        self.plate_object_count(self.active_plate_index)
    }

    pub fn active_plate_printable_object_ids(&self) -> Vec<u64> {
        self.objects
            .iter()
            .filter(|o| o.plate_index == self.active_plate_index && o.printable)
            .map(|o| o.object_id)
            .collect()
    }

    pub fn plate_names(&self) -> Vec<String> {
        self.plates.iter().map(|p| p.name.clone()).collect()
    }

    /// Applies 3D CAD assembly transforms (including optional radial `assembly_explode_mm` offset)
    /// and shows all visible assembly components while `assembly_view_active` is `true`.
    pub fn apply_assembly_view_transforms(
        &mut self,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) {
        if !self.assembly_view_active || self.objects.is_empty() {
            return;
        }
        let mut sum_center = Vec3::ZERO;
        let mut count = 0usize;
        for obj in &self.objects {
            let c = obj.assembly_translation + 0.5 * (obj.local_min + obj.local_max);
            if c.is_finite() {
                sum_center += c;
                count += 1;
            }
        }
        let centroid = if count > 0 {
            sum_center / (count as f32)
        } else {
            Vec3::ZERO
        };
        let explode = self.assembly_explode_mm.max(0.0);

        for obj in &self.objects {
            if let Ok((mut tf, mut vis)) = transform_query.get_mut(obj.entity) {
                let part_center = obj.assembly_translation + 0.5 * (obj.local_min + obj.local_max);
                let radial_dir = (part_center - centroid).normalize_or_zero();
                tf.translation = obj.assembly_translation + radial_dir * explode;
                tf.rotation = Quat::IDENTITY;
                *vis = if obj.visible {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
            }
        }
    }

    /// Toggles between **3D CAD Assembly View** (original 3D STEP coordinates) and
    /// **Build Plate View** (arranged on the bed at $z = 0$).
    pub fn set_assembly_view_active(
        &mut self,
        active: bool,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) {
        if self.assembly_view_active == active {
            if active {
                self.apply_assembly_view_transforms(transform_query);
            }
            return;
        }
        if active {
            for obj in &mut self.objects {
                if let Ok((tf, _)) = transform_query.get(obj.entity) {
                    obj.saved_plate_translation = tf.translation;
                    obj.saved_plate_rotation = tf.rotation;
                }
            }
            self.assembly_view_active = true;
            self.apply_assembly_view_transforms(transform_query);
            self.status_message =
                "Switched to 3D STEP Assembly View — select components/sub-assemblies or materials to arrange."
                    .to_string();
        } else {
            self.assembly_view_active = false;
            for obj in &self.objects {
                if let Ok((mut tf, _)) = transform_query.get_mut(obj.entity) {
                    tf.translation = obj.saved_plate_translation;
                    tf.rotation = obj.saved_plate_rotation;
                }
            }
            self.sync_plate_visibility(transform_query);
            self.status_message = format!("Returned to Build Plate View ({}).", self.active_plate_name());
        }
    }

    /// Synchronizes Bevy entity visibility so only objects on `active_plate_index` (with `obj.visible == true`)
    /// are visible in the 3D viewport, and ensures `selected_object_id` belongs to the active plate.
    pub fn sync_plate_visibility(
        &mut self,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) {
        if self.plates.is_empty() {
            self.plates.push(BuildPlateInfo {
                name: "Plate 1".to_string(),
            });
        }
        if self.active_plate_index >= self.plates.len() {
            self.active_plate_index = self.plates.len() - 1;
        }

        if self.assembly_view_active {
            self.apply_assembly_view_transforms(transform_query);
            return;
        }

        let active_idx = self.active_plate_index;
        let hide_non_printable = self.hide_non_printable_on_plate
            && self
                .objects
                .iter()
                .any(|o| o.plate_index == active_idx && o.printable);

        for obj in &self.objects {
            if let Ok((_, mut vis)) = transform_query.get_mut(obj.entity) {
                let show_on_plate = obj.visible
                    && obj.plate_index == active_idx
                    && (!hide_non_printable || obj.printable);
                *vis = if show_on_plate {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
            }
        }

        let selected_on_active = self.selected_object_id.map_or(false, |sel_id| {
            self.objects
                .iter()
                .any(|o| o.object_id == sel_id && o.plate_index == active_idx)
        });
        if !selected_on_active {
            self.selected_object_id = self
                .objects
                .iter()
                .find(|o| o.plate_index == active_idx && o.printable)
                .or_else(|| self.objects.iter().find(|o| o.plate_index == active_idx))
                .map(|o| o.object_id);
        }

        self.hovered_hull_face = None;
        self.hovered_surface_patch = None;
        self.hovered_point_preview = None;
    }

    /// Switches to `new_plate_index` and updates entity visibility and object selection.
    pub fn switch_active_plate(
        &mut self,
        new_plate_index: usize,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) {
        if new_plate_index < self.plates.len() {
            self.active_plate_index = new_plate_index;
            self.sync_plate_visibility(transform_query);
        }
    }

    /// Appends a new empty build plate and switches to it.
    pub fn add_plate(
        &mut self,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) -> usize {
        let next_num = self.plates.len() + 1;
        let name = format!("Plate {next_num}");
        self.plates.push(BuildPlateInfo { name: name.clone() });
        let new_idx = self.plates.len() - 1;
        self.active_plate_index = new_idx;
        self.sync_plate_visibility(transform_query);
        self.status_message = format!("Added {name}.");
        new_idx
    }

    /// Removes the build plate at `plate_idx` (and any objects on it) when `self.plates.len() > 1`.
    pub fn remove_plate(
        &mut self,
        commands: &mut Commands,
        plate_idx: usize,
        transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    ) {
        if self.plates.len() <= 1 || plate_idx >= self.plates.len() {
            return;
        }
        let removed_plate_name = self.plates.remove(plate_idx).name;
        let mut removed_objs = 0usize;
        let mut i = 0;
        while i < self.objects.len() {
            if self.objects[i].plate_index == plate_idx {
                let removed = self.objects.remove(i);
                commands.entity(removed.entity).despawn_recursive();
                let _ = ffi::remove_cad_object(removed.object_id);
                removed_objs += 1;
            } else {
                if self.objects[i].plate_index > plate_idx {
                    self.objects[i].plate_index -= 1;
                }
                i += 1;
            }
        }
        if self.active_plate_index >= self.plates.len() {
            self.active_plate_index = self.plates.len() - 1;
        } else if self.active_plate_index > plate_idx {
            self.active_plate_index -= 1;
        }
        self.sync_plate_visibility(transform_query);
        self.status_message = format!(
            "Removed '{}' ({} object(s) removed).",
            removed_plate_name, removed_objs
        );
    }

    pub fn total_vertices(&self) -> usize {
        self.objects.iter().map(|o| o.vertices.len()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.objects.iter().map(|o| o.indices.len() / 3).sum()
    }
}

/// Spawns newly loaded `LoadedObjectData` items into the Bevy 3D scene and uploads
/// their `RenderVertex` and `u32` buffers to `wgpu`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_loaded_objects(
    commands: &mut Commands,
    render_device: Option<&RenderDevice>,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    plate: &mut BuildPlateState,
    loaded_objects: Vec<LoadedObjectData>,
) {
    let mut selected_on_active: Option<u64> = None;

    for data in loaded_objects {
        while plate.plates.len() <= data.plate_index {
            let next_num = plate.plates.len() + 1;
            plate.plates.push(BuildPlateInfo {
                name: format!("Plate {next_num}"),
            });
        }

        let mut vertex_buffer = None;
        let mut index_buffer = None;

        if let Some(device) = render_device {
            let wgpu_device = device.wgpu_device();
            let vertex_bytes: &[u8] = bytemuck::cast_slice(&data.vertices);
            let index_bytes: &[u8] = bytemuck::cast_slice(&data.indices);

            vertex_buffer = Some(wgpu_device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("occt_tessellated_vertex_buffer"),
                    contents: vertex_bytes,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                },
            ));

            index_buffer = Some(wgpu_device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("occt_tessellated_index_buffer"),
                    contents: index_bytes,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        let mut positions = Vec::with_capacity(data.vertices.len());
        let mut normals = Vec::with_capacity(data.vertices.len());
        let colors: Vec<[f32; 4]> = if data.vertex_colors_rgba.len() == data.vertices.len() {
            data.vertex_colors_rgba
                .iter()
                .map(|&rgba| {
                    let srgba = crate::color_optics::rgba8_to_srgba(rgba);
                    let lin = crate::color_optics::srgb_to_linear_rgb([srgba[0], srgba[1], srgba[2]]);
                    [lin[0] as f32, lin[1] as f32, lin[2] as f32, 1.0]
                })
                .collect()
        } else {
            vec![[1.0f32, 1.0, 1.0, 1.0]; data.vertices.len()]
        };
        for v in &data.vertices {
            positions.push([v.x, v.y, v.z]);
            normals.push([v.nx, v.ny, v.nz]);
        }

        let bevy_mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
        .with_inserted_indices(Indices::U32(data.indices.clone()));

        let mesh_handle = meshes.add(bevy_mesh);

        let has_filament_colors =
            !data.vertex_filament_slots.is_empty() || !data.vertex_colors_rgba.is_empty();
        let mat_handle = materials.add(StandardMaterial {
            base_color: if has_filament_colors {
                Color::srgb(1.0, 1.0, 1.0)
            } else {
                Color::srgb(0.24, 0.62, 0.92)
            },
            metallic: if has_filament_colors { 0.02 } else { 0.22 },
            perceptual_roughness: if has_filament_colors { 0.38 } else { 0.45 },
            reflectance: if has_filament_colors { 0.44 } else { 0.50 },
            clearcoat: if has_filament_colors { 0.24 } else { 0.0 },
            clearcoat_perceptual_roughness: 0.22,
            ior: 1.48,
            double_sided: true,
            cull_mode: None,
            ..default()
        });

        let mut initial_transform = Transform {
            translation: data.initial_translation,
            rotation: data.initial_rotation,
            scale: Vec3::ONE,
        };

        let is_on_active_plate = data.plate_index == plate.active_plate_index;
        let initial_visibility = if is_on_active_plate {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };

        let entity = commands
            .spawn((
                PbrBundle {
                    mesh: mesh_handle.clone(),
                    material: mat_handle.clone(),
                    transform: initial_transform,
                    visibility: initial_visibility,
                    ..default()
                },
                CadObjectEntity {
                    object_id: data.object_id,
                },
            ))
            .id();

        let base_vertices = if data.base_vertices.is_empty() {
            data.vertices.clone()
        } else {
            data.base_vertices
        };
        let scale_factors = if data.scale_factors.is_finite()
            && data.scale_factors.min_element() > 0.0
        {
            data.scale_factors
        } else {
            Vec3::ONE
        };
        let scale_rotation =
            if data.scale_rotation.is_finite() && data.scale_rotation.length_squared() > 1.0e-8 {
                data.scale_rotation.normalize()
            } else {
                Quat::IDENTITY
            };

        let mut scene_obj = SceneObject {
            object_id: data.object_id,
            name: data.name,
            source_file: data.source_file,
            has_brep: data.has_brep,
            assembly_path: data.assembly_path,
            assembly_translation: data.assembly_translation,
            saved_plate_translation: initial_transform.translation,
            saved_plate_rotation: initial_transform.rotation,
            step_material_name: data.step_material_name,
            step_material_density_g_cm3: data.step_material_density_g_cm3,
            printable: data.printable,
            plate_index: data.plate_index,
            entity,
            mesh_handle,
            material_handle: mat_handle,
            base_vertices,
            scale_factors,
            scale_rotation,
            cached_rotation: initial_transform.rotation,
            lock_scale_axes: data.lock_scale_axes,
            vertices: data.vertices,
            indices: data.indices,
            local_min: data.local_min,
            local_max: data.local_max,
            hull: data.hull,
            surface_patches: data.surface_patches,
            triangle_to_patch: data.triangle_to_patch,
            triangle_filament_slots: data.triangle_filament_slots,
            vertex_filament_slots: data.vertex_filament_slots,
            triangle_colors_rgba: data.triangle_colors_rgba,
            vertex_colors_rgba: data.vertex_colors_rgba,
            filament_mode: data.filament_mode,
            custom_color_srgba: data.custom_color_srgba,
            vertex_buffer,
            index_buffer,
            visible: true,
        };

        snap_object_to_bed(&scene_obj, &mut initial_transform);
        scene_obj.saved_plate_translation = initial_transform.translation;
        scene_obj.saved_plate_rotation = initial_transform.rotation;
        commands.entity(entity).insert(initial_transform);

        if is_on_active_plate {
            selected_on_active = Some(scene_obj.object_id);
        }
        plate.objects.push(scene_obj);
    }

    if let Some(sel_id) = selected_on_active {
        plate.selected_object_id = Some(sel_id);
    } else if plate.selected_object_id.is_none() {
        plate.selected_object_id = plate
            .objects
            .iter()
            .find(|o| o.plate_index == plate.active_plate_index)
            .map(|o| o.object_id);
    }
}

/// Removes a single object by `object_id` from both the Bevy 3D viewport and the
/// C++ backend without disturbing any other objects (including sibling parts from
/// a decomposed STEP assembly).
pub fn remove_object_from_plate(
    commands: &mut Commands,
    plate: &mut BuildPlateState,
    object_id: u64,
) {
    if let Some(pos) = plate.objects.iter().position(|o| o.object_id == object_id) {
        let removed = plate.objects.remove(pos);
        commands.entity(removed.entity).despawn_recursive();
        let _ = ffi::remove_cad_object(object_id);

        if plate.selected_object_id == Some(object_id) {
            let active_idx = plate.active_plate_index;
            plate.selected_object_id = plate
                .objects
                .iter()
                .rev()
                .find(|o| o.plate_index == active_idx)
                .map(|o| o.object_id);
        }
        plate.hovered_hull_face = None;
        plate.hovered_surface_patch = None;
        plate.hovered_point_preview = None;
        plate.status_message = format!("Removed object '{}' (ID {object_id}).", removed.name);
    }
}

fn strip_clone_number_suffix(name: &str) -> &str {
    if let Some(open_idx) = name.rfind(" (") {
        if name.ends_with(')') {
            let inside = &name[open_idx + 2..name.len() - 1];
            if !inside.is_empty() && inside.chars().all(|c| c.is_ascii_digit()) {
                return &name[..open_idx];
            }
        }
    }
    name
}

/// Clones an already-imported object `copies` times in both the C++ backend and the
/// Bevy 3D viewport, placing each clone at a non-overlapping XY position on the build plate
/// and copying any per-object orientation hints.
#[allow(clippy::too_many_arguments)]
pub fn clone_object_on_plate(
    commands: &mut Commands,
    render_device: Option<&RenderDevice>,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    plate: &mut BuildPlateState,
    config: &mut SlicerConfig,
    transform_query: &Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
    source_object_id: u64,
    copies: usize,
) {
    let copies = copies.clamp(1, 64);
    let Some(src_idx) = plate
        .objects
        .iter()
        .position(|o| o.object_id == source_object_id)
    else {
        return;
    };

    let target_plate_index = plate.objects[src_idx].plate_index;
    let src_tf = transform_query
        .get(plate.objects[src_idx].entity)
        .map(|(t, _)| *t)
        .unwrap_or(Transform::IDENTITY);
    let (src_min, src_max) = plate.objects[src_idx].compute_world_aabb(&src_tf);
    let half_extents_xy = 0.5 * Vec2::new(src_max.x - src_min.x, src_max.y - src_min.y);
    let src_center_xy = 0.5 * Vec2::new(src_min.x + src_max.x, src_min.y + src_max.y);
    let center_offset_xy = src_center_xy - src_tf.translation.xy();

    let half_clearance = 0.5 * config.arrangement.part_clearance_mm.max(0.0);
    let dtheta = config.arrangement.spiral_angle_step_rad.max(0.05);
    let b_coeff = config.arrangement.spiral_radial_pitch_mm.max(1.0) / std::f32::consts::TAU;

    let mut placed_boxes: Vec<(Vec2, Vec2)> = Vec::with_capacity(plate.objects.len() + copies);
    for obj in &plate.objects {
        if obj.plate_index != target_plate_index {
            continue;
        }
        let tf = transform_query
            .get(obj.entity)
            .map(|(t, _)| *t)
            .unwrap_or(Transform::IDENTITY);
        let (w_min, w_max) = obj.compute_world_aabb(&tf);
        placed_boxes.push((
            w_min.xy() - Vec2::splat(half_clearance),
            w_max.xy() + Vec2::splat(half_clearance),
        ));
    }

    let base_name = strip_clone_number_suffix(&plate.objects[src_idx].name).to_string();
    let src_source_file = plate.objects[src_idx].source_file.clone();
    let src_has_brep = plate.objects[src_idx].has_brep;
    let src_assembly_path = plate.objects[src_idx].assembly_path.clone();
    let src_assembly_translation = plate.objects[src_idx].assembly_translation;
    let src_step_material_name = plate.objects[src_idx].step_material_name.clone();
    let src_step_material_density = plate.objects[src_idx].step_material_density_g_cm3;
    let src_printable = plate.objects[src_idx].printable;
    let src_base_vertices = plate.objects[src_idx].base_vertices.clone();
    let src_scale_factors = plate.objects[src_idx].scale_factors;
    let src_scale_rotation = plate.objects[src_idx].scale_rotation;
    let src_lock_scale_axes = plate.objects[src_idx].lock_scale_axes;
    let src_vertices = plate.objects[src_idx].vertices.clone();
    let src_indices = plate.objects[src_idx].indices.clone();
    let src_local_min = plate.objects[src_idx].local_min;
    let src_local_max = plate.objects[src_idx].local_max;
    let src_hull = plate.objects[src_idx].hull.clone();
    let src_patches = plate.objects[src_idx].surface_patches.clone();
    let src_tri_to_patch = plate.objects[src_idx].triangle_to_patch.clone();
    let src_tri_filament_slots = plate.objects[src_idx].triangle_filament_slots.clone();
    let src_vert_filament_slots = plate.objects[src_idx].vertex_filament_slots.clone();
    let src_tri_colors_rgba = plate.objects[src_idx].triangle_colors_rgba.clone();
    let src_vert_colors_rgba = plate.objects[src_idx].vertex_colors_rgba.clone();
    let src_filament_mode = plate.objects[src_idx].filament_mode;
    let src_custom_color_srgba = plate.objects[src_idx].custom_color_srgba;

    let src_surface_hints: Vec<SurfaceFaceHint> = config
        .eikonal
        .surface_hints
        .iter()
        .filter(|h| h.object_id == source_object_id)
        .cloned()
        .collect();
    let src_point_hints: Vec<PointNormalHint> = config
        .eikonal
        .point_hints
        .iter()
        .filter(|h| h.object_id == source_object_id)
        .cloned()
        .collect();

    let mut next_point_hint_id = config
        .eikonal
        .point_hints
        .iter()
        .map(|h| h.id)
        .max()
        .unwrap_or(0)
        + 1;

    let mut new_loaded_objects = Vec::with_capacity(copies);
    let mut theta = dtheta;
    let padded_half = half_extents_xy + Vec2::splat(half_clearance);

    for _ in 0..copies {
        let mut suffix_num = 2usize;
        let clone_name = loop {
            let candidate = format!("{base_name} ({suffix_num})");
            let used_on_plate = plate.objects.iter().any(|o| o.name == candidate);
            let used_in_batch = new_loaded_objects
                .iter()
                .any(|o: &LoadedObjectData| o.name == candidate);
            if !used_on_plate && !used_in_batch {
                break candidate;
            }
            suffix_num += 1;
        };

        let new_id = ffi::clone_cad_object(source_object_id, &clone_name);
        if new_id == 0 {
            continue;
        }

        // Find the next non-overlapping XY position along an Archimedean spiral around src_center_xy
        let chosen_center = loop {
            let r = b_coeff * theta;
            let candidate_center = src_center_xy + Vec2::new(r * theta.cos(), r * theta.sin());
            let cand_min = candidate_center - padded_half;
            let cand_max = candidate_center + padded_half;

            let overlaps = placed_boxes.iter().any(|&(other_min, other_max)| {
                cand_min.x < other_max.x
                    && cand_max.x > other_min.x
                    && cand_min.y < other_max.y
                    && cand_max.y > other_min.y
            });

            theta += dtheta;
            if r > 20.0 {
                let adaptive_dtheta =
                    (config.arrangement.spiral_radial_pitch_mm * 0.35 / r).clamp(0.02, dtheta);
                theta += adaptive_dtheta - dtheta;
            }

            if !overlaps {
                placed_boxes.push((cand_min, cand_max));
                break candidate_center;
            }
        };

        for sh in &src_surface_hints {
            let mut cloned_sh = sh.clone();
            cloned_sh.object_id = new_id;
            config.eikonal.surface_hints.push(cloned_sh);
        }
        for ph in &src_point_hints {
            let mut cloned_ph = ph.clone();
            cloned_ph.id = next_point_hint_id;
            next_point_hint_id += 1;
            cloned_ph.object_id = new_id;
            config.eikonal.point_hints.push(cloned_ph);
        }

        let target_translation_xy = chosen_center - center_offset_xy;
        let mut clone_asm_path = src_assembly_path.clone();
        if let Some(last_seg) = clone_asm_path.last_mut() {
            *last_seg = clone_name.clone();
        } else {
            clone_asm_path.push(clone_name.clone());
        }
        new_loaded_objects.push(LoadedObjectData {
            object_id: new_id,
            name: clone_name,
            source_file: src_source_file.clone(),
            has_brep: src_has_brep,
            assembly_path: clone_asm_path,
            assembly_translation: src_assembly_translation,
            step_material_name: src_step_material_name.clone(),
            step_material_density_g_cm3: src_step_material_density,
            printable: src_printable,
            plate_index: target_plate_index,
            initial_translation: Vec3::new(target_translation_xy.x, target_translation_xy.y, 0.0),
            initial_rotation: src_tf.rotation,
            base_vertices: src_base_vertices.clone(),
            scale_factors: src_scale_factors,
            scale_rotation: src_scale_rotation,
            lock_scale_axes: src_lock_scale_axes,
            vertices: src_vertices.clone(),
            indices: src_indices.clone(),
            local_min: src_local_min,
            local_max: src_local_max,
            hull: src_hull.clone(),
            surface_patches: src_patches.clone(),
            triangle_to_patch: src_tri_to_patch.clone(),
            triangle_filament_slots: src_tri_filament_slots.clone(),
            vertex_filament_slots: src_vert_filament_slots.clone(),
            triangle_colors_rgba: src_tri_colors_rgba.clone(),
            vertex_colors_rgba: src_vert_colors_rgba.clone(),
            filament_mode: src_filament_mode,
            custom_color_srgba: src_custom_color_srgba,
        });
    }

    let spawned_count = new_loaded_objects.len();
    if spawned_count > 0 {
        spawn_loaded_objects(
            commands,
            render_device,
            meshes,
            materials,
            plate,
            new_loaded_objects,
        );
        plate.status_message = format!(
            "Added {spawned_count} clone(s) of '{base_name}'; {} object(s) on {}.",
            plate.plate_object_count(target_plate_index),
            plate.active_plate_name()
        );
    }
}

/// Runs the descending-Z-height Archimedean spiral auto-arrangement across all
/// printable objects currently on the active build plate (exiting 3D Assembly View if active).
pub fn run_auto_arrange_on_plate(
    plate: &mut BuildPlateState,
    config: &SlicerConfig,
    transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
) {
    if plate.assembly_view_active {
        plate.set_assembly_view_active(false, transform_query);
    }
    let active_idx = plate.active_plate_index;
    let has_any_printable_on_plate = plate
        .objects
        .iter()
        .any(|o| o.plate_index == active_idx && o.printable);

    let mut items = Vec::with_capacity(plate.objects.len());
    for obj in &plate.objects {
        if obj.plate_index != active_idx {
            continue;
        }
        if has_any_printable_on_plate && !obj.printable {
            continue;
        }
        let transform = transform_query
            .get(obj.entity)
            .map(|(t, _)| *t)
            .unwrap_or(Transform::IDENTITY);
        let (w_min, w_max) = obj.compute_world_aabb(&transform);
        let half_extents_xy = 0.5 * Vec2::new(w_max.x - w_min.x, w_max.y - w_min.y);
        let center_xy = 0.5 * Vec2::new(w_min.x + w_max.x, w_min.y + w_max.y);
        let center_offset_xy = center_xy - transform.translation.xy();
        let height_z = (w_max.z - w_min.z).max(0.1);
        let hull_xy = project_hull_shadow_xy(&obj.hull, &transform);

        items.push(ArrangeItem {
            object_id: obj.object_id,
            half_extents_xy,
            center_offset_xy,
            height_z,
            hull_xy,
        });
    }

    if items.is_empty() {
        plate.status_message = format!(
            "No printable objects on {} to arrange.",
            plate.active_plate_name()
        );
        return;
    }

    let placements = auto_arrange_plate(&items, &config.bed, &config.arrangement);
    let mut out_of_bounds_count = 0;

    for placement in &placements {
        if !placement.fits_on_bed {
            out_of_bounds_count += 1;
        }
        if let Some(obj) = plate
            .objects
            .iter_mut()
            .find(|o| o.object_id == placement.object_id)
        {
            if let Ok((mut transform, _)) = transform_query.get_mut(obj.entity) {
                if placement.rotation_z_steps % 4 != 0 {
                    let yaw =
                        (placement.rotation_z_steps as f32) * std::f32::consts::FRAC_PI_2;
                    transform.rotation =
                        (Quat::from_rotation_z(yaw) * transform.rotation).normalize();
                }
                transform.translation.x = placement.target_x;
                transform.translation.y = placement.target_y;
                snap_object_to_bed(obj, &mut transform);
                obj.saved_plate_translation = transform.translation;
                obj.saved_plate_rotation = transform.rotation;
            }
        }
    }

    plate.sync_plate_visibility(transform_query);

    if out_of_bounds_count == 0 {
        plate.status_message = format!(
            "Auto-arranged {} printable object(s) on {} using convex-hull nesting (centered on bed).",
            placements.len(),
            plate.active_plate_name()
        );
    } else {
        plate.status_message = format!(
            "Auto-arranged {} printable object(s) on {} using convex-hull nesting; warning: {} object(s) exceed current bed dimensions.",
            placements.len(),
            plate.active_plate_name(),
            out_of_bounds_count
        );
    }
    if placements.len() > 1 && config.gcode.print_sequence_mode == PrintSequenceMode::Sequential {
        if let Some(tool) = config.active_tool() {
            let min_height_z = items
                .iter()
                .map(|it| it.height_z)
                .fold(f32::MAX, f32::min);
            let allowed_z =
                tool.max_allowed_obstacle_z_at_radius(config.arrangement.part_clearance_mm);
            if allowed_z < min_height_z {
                plate.status_message.push_str(&format!(
                    " Note: {:.1} mm clearance only clears {:.1} mm shroud height for Sequential mode; use Adaptive Chunked / By-Layer or increase Part Clearance.",
                    config.arrangement.part_clearance_mm, allowed_z
                ));
            }
        }
    }
}

/// Assigns all currently selected (`printable == true`) assembly components to a newly created
/// build plate, switches to that plate, exits Assembly View, and auto-arranges the subset.
pub fn arrange_selected_subset_to_new_plate(
    plate: &mut BuildPlateState,
    config: &SlicerConfig,
    transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
) {
    let selected_count = plate.objects.iter().filter(|o| o.printable).count();
    if selected_count == 0 {
        plate.status_message =
            "Select at least one component (checked as Printable) before arranging to a new plate."
                .to_string();
        return;
    }
    if plate.assembly_view_active {
        plate.set_assembly_view_active(false, transform_query);
    }
    let new_plate_idx = plate.add_plate(transform_query);
    for obj in &mut plate.objects {
        if obj.printable {
            obj.plate_index = new_plate_idx;
            obj.visible = true;
        }
    }
    run_auto_arrange_on_plate(plate, config, transform_query);
}

/// Splits all printable assembly components across build plates grouped by their STEP material /
/// colour slot assignment, auto-arranging each plate.
pub fn split_assembly_to_plates_by_material(
    plate: &mut BuildPlateState,
    config: &SlicerConfig,
    transform_query: &mut Query<(&mut Transform, &mut Visibility), With<CadObjectEntity>>,
) {
    if plate.assembly_view_active {
        plate.set_assembly_view_active(false, transform_query);
    }

    let mut material_groups: Vec<String> = Vec::new();
    let mut object_group_indices: Vec<(u64, usize)> = Vec::new();
    for obj in &plate.objects {
        if !obj.printable {
            continue;
        }
        let group_label = if !obj.step_material_name.is_empty() {
            obj.step_material_name.clone()
        } else if let Some(&slot) = obj.triangle_filament_slots.first() {
            config
                .filament_slots
                .get(slot as usize)
                .map(|s| s.name.clone())
                .unwrap_or_else(|| format!("Slot {}", slot + 1))
        } else {
            "Default Material".to_string()
        };
        let grp_idx = material_groups
            .iter()
            .position(|g| g == &group_label)
            .unwrap_or_else(|| {
                material_groups.push(group_label);
                material_groups.len() - 1
            });
        object_group_indices.push((obj.object_id, grp_idx));
    }

    if material_groups.is_empty() {
        plate.status_message = "No printable components to split by material.".to_string();
        return;
    }

    while plate.plates.len() < material_groups.len() {
        let next_num = plate.plates.len() + 1;
        plate.plates.push(BuildPlateInfo {
            name: format!("Plate {next_num}"),
        });
    }
    for (idx, grp_name) in material_groups.iter().enumerate() {
        if let Some(p) = plate.plates.get_mut(idx) {
            p.name = format!("Plate {} ({})", idx + 1, grp_name);
        }
    }
    for (obj_id, grp_idx) in object_group_indices {
        if let Some(obj) = plate.objects.iter_mut().find(|o| o.object_id == obj_id) {
            obj.plate_index = grp_idx;
            obj.visible = true;
        }
    }

    for p_idx in 0..material_groups.len() {
        plate.active_plate_index = p_idx;
        run_auto_arrange_on_plate(plate, config, transform_query);
    }
    plate.active_plate_index = 0;
    plate.sync_plate_visibility(transform_query);
    plate.status_message = format!(
        "Split printable assembly components into {} material plate(s) and arranged each plate.",
        material_groups.len()
    );
}

/// Updates object material highlights so the selected object is visually distinct,
/// while preserving translucency (with backface culling) when any visualization is active.
pub fn update_selection_materials_system(
    plate: Res<BuildPlateState>,
    config: Res<SlicerConfig>,
    vis_state: Res<crate::field_vis::FieldVisualizationState>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !plate.is_changed() && !vis_state.is_changed() && !config.is_changed() {
        return;
    }

    for obj in &plate.objects {
        let is_selected = plate.selected_object_id == Some(obj.object_id);
        let hq_pbr = vis_state.toolpath_quality_mode
            == crate::field_vis::ToolpathQualityMode::HighQualityPbr;
        let explicit_tint = obj.resolved_cad_tint_srgba(&config);

        let any_vis_active = (is_selected
            && (vis_state.show_isosurface
                || vis_state.show_slice_plane
                || vis_state.show_selected_layers
                || vis_state.show_toolpaths))
            || (vis_state.show_toolpaths && obj.printable);

        let (
            target_base,
            target_metallic,
            target_rough,
            target_refl,
            target_cc,
            target_diff_trans,
            target_alpha_mode,
            target_depth_bias,
            target_cull,
            target_double_sided,
        ) = if is_selected || any_vis_active {
            let alpha = if any_vis_active {
                vis_state.solid_opacity.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let use_vertex_colormap = (is_selected
                && vis_state.surface_color_mode
                    != crate::field_vis::ObjectSurfaceColorMode::DefaultCad)
                || !obj.vertex_filament_slots.is_empty()
                || !obj.vertex_colors_rgba.is_empty();

            if alpha < 0.02 {
                (
                    Color::srgba(0.55, 0.60, 0.68, 0.0),
                    0.0,
                    0.85,
                    0.06,
                    0.0,
                    0.0,
                    AlphaMode::Mask(1.0),
                    0.0,
                    Some(wgpu::Face::Back),
                    false,
                )
            } else if alpha < 0.99 {
                let (bc, rough, refl, cc) = if use_vertex_colormap {
                    (Color::srgba(1.0, 1.0, 1.0, alpha), 0.58, 0.16, 0.12)
                } else {
                    (Color::srgba(0.52, 0.56, 0.64, alpha), 0.90, 0.06, 0.0)
                };
                // Hardware & sort depth_bias = 16.0 keeps the translucent CAD ghost envelope strictly
                // sorted after and free of Z-fighting with toolpaths (12..14.8) & isosurfaces (10).
                (
                    bc,
                    0.0,
                    rough,
                    refl,
                    cc,
                    0.0,
                    AlphaMode::Blend,
                    16.0,
                    Some(wgpu::Face::Back),
                    false,
                )
            } else if !obj.printable && plate.assembly_view_active && plate.assembly_ghost_unselected {
                (
                    Color::srgba(0.45, 0.56, 0.68, 0.34),
                    0.0,
                    0.82,
                    0.08,
                    0.0,
                    0.0,
                    AlphaMode::Blend,
                    16.0,
                    Some(wgpu::Face::Back),
                    false,
                )
            } else if !obj.printable {
                (
                    Color::srgba(0.45, 0.48, 0.52, 1.0),
                    0.08,
                    0.65,
                    0.25,
                    0.0,
                    0.0,
                    AlphaMode::Opaque,
                    0.0,
                    None,
                    true,
                )
            } else if use_vertex_colormap {
                (
                    Color::srgba(1.0, 1.0, 1.0, 1.0),
                    0.02,
                    if hq_pbr { 0.34 } else { 0.42 },
                    0.44,
                    if hq_pbr { 0.28 } else { 0.18 },
                    if hq_pbr { 0.16 } else { 0.0 },
                    AlphaMode::Opaque,
                    0.0,
                    None,
                    true,
                )
            } else if let Some([tr, tg, tb, _]) = explicit_tint {
                (
                    Color::srgba(tr.clamp(0.0, 1.0), tg.clamp(0.0, 1.0), tb.clamp(0.0, 1.0), 1.0),
                    0.06,
                    0.38,
                    0.46,
                    0.18,
                    0.0,
                    AlphaMode::Opaque,
                    0.0,
                    None,
                    true,
                )
            } else {
                (
                    Color::srgba(0.32, 0.76, 0.98, 1.0),
                    0.22,
                    0.45,
                    0.50,
                    0.0,
                    0.0,
                    AlphaMode::Opaque,
                    0.0,
                    None,
                    true,
                )
            }
        } else if !obj.printable && plate.assembly_view_active && plate.assembly_ghost_unselected {
            (
                Color::srgba(0.38, 0.42, 0.48, 0.18),
                0.0,
                0.88,
                0.06,
                0.0,
                0.0,
                AlphaMode::Blend,
                16.0,
                Some(wgpu::Face::Back),
                false,
            )
        } else if !obj.printable {
            (
                Color::srgba(0.38, 0.40, 0.44, 1.0),
                0.08,
                0.68,
                0.22,
                0.0,
                0.0,
                AlphaMode::Opaque,
                0.0,
                None,
                true,
            )
        } else if !obj.vertex_filament_slots.is_empty() || !obj.vertex_colors_rgba.is_empty() {
            (
                Color::srgba(1.0, 1.0, 1.0, 1.0),
                0.02,
                if hq_pbr { 0.36 } else { 0.44 },
                0.42,
                if hq_pbr { 0.24 } else { 0.15 },
                if hq_pbr { 0.14 } else { 0.0 },
                AlphaMode::Opaque,
                0.0,
                None,
                true,
            )
        } else if let Some([tr, tg, tb, _]) = explicit_tint {
            (
                Color::srgba(
                    (tr * 0.85).clamp(0.0, 1.0),
                    (tg * 0.85).clamp(0.0, 1.0),
                    (tb * 0.85).clamp(0.0, 1.0),
                    1.0,
                ),
                0.06,
                0.42,
                0.42,
                0.14,
                0.0,
                AlphaMode::Opaque,
                0.0,
                None,
                true,
            )
        } else {
            (
                Color::srgba(0.22, 0.52, 0.78, 1.0),
                0.22,
                0.45,
                0.50,
                0.0,
                0.0,
                AlphaMode::Opaque,
                0.0,
                None,
                true,
            )
        };

        // Avoid calling `materials.get_mut` when properties match so egui's `ResMut` derefs do not
        // rebuild GPU material bind groups every frame.
        let needs_write = materials.get(&obj.material_handle).is_some_and(|cur| {
            cur.base_color != target_base
                || (cur.perceptual_roughness - target_rough).abs() > 1.0e-4
                || (cur.clearcoat - target_cc).abs() > 1.0e-4
                || (cur.diffuse_transmission - target_diff_trans).abs() > 1.0e-4
                || cur.alpha_mode != target_alpha_mode
                || (cur.depth_bias - target_depth_bias).abs() > 1.0e-4
                || cur.cull_mode != target_cull
        });

        if needs_write {
            if let Some(mat) = materials.get_mut(&obj.material_handle) {
                mat.base_color = target_base;
                mat.metallic = target_metallic;
                mat.perceptual_roughness = target_rough;
                mat.reflectance = target_refl;
                mat.clearcoat = target_cc;
                mat.clearcoat_perceptual_roughness = 0.22;
                mat.diffuse_transmission = target_diff_trans;
                mat.alpha_mode = target_alpha_mode;
                mat.depth_bias = target_depth_bias;
                mat.cull_mode = target_cull;
                mat.double_sided = target_double_sided;
            }
        }
    }
}

/// Handles viewport mouse interactions:
/// - Raycast object selection
/// - Dragging selected object on the XY bed (`ToolMode::MoveOnBed`)
/// - Interactive object rotation (`ToolMode::Rotate`)
/// - Hovering and clicking a $\le 27$-face convex hull facet (`ToolMode::PlaceOnFace`)
/// - Hovering and toggling surface-face hints (`ToolMode::SurfaceHintOrthogonal`, `ToolMode::SurfaceHintTangent`)
/// - Placing and interactively aiming 3D point normal hints (`ToolMode::PointHint`)
/// - Camera orbit / pan / zoom when not dragging an object or gizmo
#[allow(clippy::too_many_arguments)]
pub fn viewport_interaction_system(
    mut contexts: EguiContexts,
    windows: Query<&Window, With<PrimaryWindow>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut mouse_motion: EventReader<MouseMotion>,
    mut mouse_wheel: EventReader<MouseWheel>,
    mut plate: ResMut<BuildPlateState>,
    mut config: ResMut<SlicerConfig>,
    mut vis_state: ResMut<crate::field_vis::FieldVisualizationState>,
    surface_ui: Res<crate::surface_ui::SurfaceUiState>,
    mut camera_query: Query<(&Camera, &GlobalTransform, &mut OrbitCamera, &mut Transform), Without<CadObjectEntity>>,
    mut object_transforms: Query<&mut Transform, With<CadObjectEntity>>,
) {
    let Some(ctx) = contexts.try_ctx_mut() else {
        return;
    };
    if ctx.wants_pointer_input() || ctx.is_pointer_over_area() || surface_ui.is_interacting() {
        mouse_motion.clear();
        mouse_wheel.clear();
        if plate.hovered_hull_face.is_some() {
            plate.hovered_hull_face = None;
        }
        if plate.hovered_surface_patch.is_some() {
            plate.hovered_surface_patch = None;
        }
        if plate.hovered_point_preview.is_some() {
            plate.hovered_point_preview = None;
        }
        if plate.hovered_purge_tower {
            plate.hovered_purge_tower = false;
        }
        if mouse_buttons.just_released(MouseButton::Left) {
            plate.is_dragging_object = false;
            plate.is_dragging_point_hint_dir = false;
            if plate.is_dragging_purge_tower {
                plate.is_dragging_purge_tower = false;
                vis_state.dirty_planned_gcode = true;
                vis_state.dirty_toolpaths_mesh = true;
            }
        }
        return;
    }

    let Ok(window) = windows.get_single() else {
        return;
    };
    let Ok((camera, cam_global, mut orbit, mut cam_transform)) = camera_query.get_single_mut() else {
        return;
    };

    let cursor_ray = window
        .cursor_position()
        .and_then(|pos| camera.viewport_to_world(cam_global, pos));

    // Compute current Prime / Purge Tower footprint `([cx, cy], [tw, td])` on the active plate
    let tower_active = config.gcode.purge_mode.uses_purge_tower() && vis_state.show_purge_tower;
    let current_tower_footprint = if tower_active {
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        for obj in plate
            .objects
            .iter()
            .filter(|o| o.printable && o.plate_index == plate.active_plate_index)
        {
            if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                let (bmin, bmax) = obj.compute_world_aabb(obj_tf);
                min_x = min_x.min(bmin.x);
                max_x = max_x.max(bmax.x);
                min_y = min_y.min(bmin.y);
                max_y = max_y.max(bmax.y);
            }
        }
        let aabb_opt = if min_x <= max_x && min_y <= max_y {
            Some(([min_x, min_y], [max_x, max_y]))
        } else {
            None
        };
        let est_strips = (config.tools.len().saturating_sub(1).max(1) * 3).clamp(3, 12);
        Some(config.resolve_purge_tower_footprint_scene(aabb_opt, est_strips))
    } else {
        None
    };

    // 1. Update hover states for `PlaceOnFace`, `SurfaceHint*`, `PointHint`, and the Prime / Purge Tower
    if plate.hovered_hull_face.is_some() {
        plate.hovered_hull_face = None;
    }
    if plate.hovered_surface_patch.is_some() {
        plate.hovered_surface_patch = None;
    }
    if plate.hovered_point_preview.is_some() {
        plate.hovered_point_preview = None;
    }
    if plate.hovered_purge_tower {
        plate.hovered_purge_tower = false;
    }

    if let (Some(ray), Some(([tcx, tcy], [tw, td]))) = (cursor_ray, current_tower_footprint) {
        if matches!(plate.tool_mode, ToolMode::Select | ToolMode::MoveOnBed) {
            let pad = if config.gcode.purge_tower_brim { 1.5 } else { 0.8 };
            let box_min = Vec3::new(tcx - 0.5 * tw - pad, tcy - 0.5 * td - pad, -0.2);
            let box_max = Vec3::new(tcx + 0.5 * tw + pad, tcy + 0.5 * td + pad, 2.5);
            let mut tower_hit_dist = if ray_intersects_aabb(ray, box_min, box_max) {
                Some(ray.origin.distance(Vec3::new(tcx, tcy, 0.8)))
            } else {
                None
            };
            if tower_hit_dist.is_none() {
                if let Some(plane_pt) = intersect_ray_z_plane(ray, 0.0) {
                    if (plane_pt.x - tcx).abs() <= 0.5 * tw + pad
                        && (plane_pt.y - tcy).abs() <= 0.5 * td + pad
                    {
                        tower_hit_dist = Some(ray.origin.distance(plane_pt));
                    }
                }
            }
            if let Some(t_dist) = tower_hit_dist {
                // Only hover the purge tower if no visible object mesh is closer along the ray
                let active_idx = plate.active_plate_index;
                let mut closer_obj = false;
                for obj in &plate.objects {
                    if !obj.visible || obj.plate_index != active_idx {
                        continue;
                    }
                    if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                        if let Some(od) = obj.raycast_mesh(obj_tf, ray) {
                            if od < t_dist {
                                closer_obj = true;
                                break;
                            }
                        }
                    }
                }
                if !closer_obj {
                    plate.hovered_purge_tower = true;
                }
            }
        }
    }

    if let (Some(ray), Some(sel_id)) = (cursor_ray, plate.selected_object_id) {
        let active_idx = plate.active_plate_index;
        if let Some(obj) = plate
            .objects
            .iter()
            .find(|o| o.object_id == sel_id && o.plate_index == active_idx)
        {
            if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                match plate.tool_mode {
                    ToolMode::PlaceOnFace => {
                        if let Some((face_idx, _)) = obj.hull.raycast(obj_tf, ray) {
                            plate.hovered_hull_face = Some(face_idx);
                        }
                    }
                    ToolMode::SurfaceHintOrthogonal
                    | ToolMode::SurfaceHintTangent
                    | ToolMode::SurfaceHintConformalSkin => {
                        if let Some((patch_id, _, _, _)) = obj.raycast_surface_patch(obj_tf, ray) {
                            plate.hovered_surface_patch = Some(patch_id);
                        }
                    }
                    ToolMode::PointHint => {
                        if !plate.is_dragging_point_hint_dir {
                            if let Some((local_pt, local_dir)) =
                                compute_point_hint_placement(obj, obj_tf, &vis_state, ray)
                            {
                                let world_pt = obj_tf.transform_point(local_pt);
                                let world_dir =
                                    (obj_tf.rotation * local_dir).normalize_or_zero();
                                plate.hovered_point_preview = Some((world_pt, world_dir));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // 2. Handle Left Mouse Button press
    if mouse_buttons.just_pressed(MouseButton::Left) {
        match plate.tool_mode {
            ToolMode::PlaceOnFace => {
                if let (Some(face_idx), Some(sel_id)) =
                    (plate.hovered_hull_face, plate.selected_object_id)
                {
                    if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id) {
                        if let Some(face) = obj.hull.faces.get(face_idx) {
                            let face_normal = face.normal;
                            let face_area = face.area;
                            let obj_name = obj.name.clone();
                            if let Ok(mut obj_tf) = object_transforms.get_mut(obj.entity) {
                                obj_tf.rotation =
                                    rotation_to_place_face_on_bed(obj_tf.rotation, face_normal);
                                snap_object_to_bed(obj, &mut obj_tf);
                                plate.status_message = format!(
                                    "Placed '{}' on hull face #{} (area {:.1} mm²).",
                                    obj_name,
                                    face_idx + 1,
                                    face_area
                                );
                                mouse_motion.clear();
                                return;
                            }
                        }
                    }
                }
            }
            ToolMode::SurfaceHintOrthogonal
            | ToolMode::SurfaceHintTangent
            | ToolMode::SurfaceHintConformalSkin => {
                if let (Some(patch_id), Some(sel_id)) =
                    (plate.hovered_surface_patch, plate.selected_object_id)
                {
                    let target_mode = match plate.tool_mode {
                        ToolMode::SurfaceHintOrthogonal => {
                            SurfaceHintMode::NormalOrthogonalToSurface
                        }
                        ToolMode::SurfaceHintTangent => SurfaceHintMode::NormalTangentToSurface,
                        ToolMode::SurfaceHintConformalSkin => {
                            SurfaceHintMode::ConformalSurfaceSkin
                        }
                        _ => SurfaceHintMode::NormalOrthogonalToSurface,
                    };
                    let depth_mm = config.eikonal.default_surface_hint_depth_mm;
                    let weight = config.eikonal.default_hint_weight;
                    let default_skin_layers = config.slicing.conformal_skin_layers.clamp(1, 12);

                    if let Some(existing_pos) = config
                        .eikonal
                        .surface_hints
                        .iter()
                        .position(|h| h.object_id == sel_id && h.patch_id == patch_id)
                    {
                        if config.eikonal.surface_hints[existing_pos].mode == target_mode {
                            config.eikonal.surface_hints.remove(existing_pos);
                            if plate.selected_surface_hint_patch == Some(patch_id) {
                                plate.selected_surface_hint_patch = None;
                            }
                            plate.status_message = format!(
                                "Removed surface orientation hint on patch #{patch_id}."
                            );
                        } else {
                            config.eikonal.surface_hints[existing_pos].mode = target_mode;
                            if target_mode == SurfaceHintMode::ConformalSurfaceSkin
                                && config.eikonal.surface_hints[existing_pos].skin_layer_count == 0
                            {
                                config.eikonal.surface_hints[existing_pos].skin_layer_count =
                                    default_skin_layers;
                            }
                            plate.selected_surface_hint_patch = Some(patch_id);
                            plate.status_message = format!(
                                "Switched patch #{patch_id} hint to '{}'.",
                                target_mode.label()
                            );
                        }
                    } else {
                        config.eikonal.surface_hints.push(SurfaceFaceHint {
                            object_id: sel_id,
                            patch_id,
                            mode: target_mode,
                            influence_depth_mm: depth_mm,
                            weight,
                            skin_layer_count: default_skin_layers,
                        });
                        plate.selected_surface_hint_patch = Some(patch_id);
                        plate.status_message = format!(
                            "Added '{}' hint on patch #{patch_id} (depth {:.1} mm).",
                            target_mode.label(),
                            depth_mm
                        );
                    }
                    crate::ui::sync_object_hints_to_backend(&config, &plate, sel_id);
                    vis_state.dirty_selected_layers = true;
                    vis_state.dirty_toolpaths = true;
                    mouse_motion.clear();
                    return;
                }
            }
            ToolMode::PointHint => {
                if let (Some(ray), Some(sel_id)) = (cursor_ray, plate.selected_object_id) {
                    if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id) {
                        if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                            // 2a. First check if the user clicked near an existing 3D point hint's base sphere
                            // (or arrow tip if that point hint is currently selected and its arrow is visible)
                            const ARROW_LEN_MM: f32 = 16.0;
                            let mut hit_existing_id: Option<u32> = None;
                            let mut best_ray_dist = 4.5_f32;
                            for h in config
                                .eikonal
                                .point_hints
                                .iter()
                                .filter(|h| h.object_id == sel_id)
                            {
                                let w_base = obj_tf.transform_point(Vec3::from(h.local_position));
                                let d_base = ray_point_distance(ray, w_base);
                                let d = if plate.selected_point_hint_id == Some(h.id) {
                                    let w_dir = (obj_tf.rotation * Vec3::from(h.local_direction))
                                        .normalize_or_zero();
                                    let w_tip = w_base + w_dir * ARROW_LEN_MM;
                                    d_base.min(ray_point_distance(ray, w_tip))
                                } else {
                                    d_base
                                };
                                if d < best_ray_dist {
                                    best_ray_dist = d;
                                    hit_existing_id = Some(h.id);
                                }
                            }

                            if let Some(hid) = hit_existing_id {
                                plate.selected_point_hint_id = Some(hid);
                                plate.is_dragging_point_hint_dir = true;
                                plate.status_message = format!(
                                    "Selected 3D point hint #{hid} — drag in viewport to aim normal direction."
                                );
                                mouse_motion.clear();
                                return;
                            }

                            // 2b. Otherwise, place a new 3D point hint on the active 2D slice plane or object surface
                            if let Some((local_pt, local_dir)) =
                                compute_point_hint_placement(obj, obj_tf, &vis_state, ray)
                            {
                                let next_id = config
                                    .eikonal
                                    .point_hints
                                    .iter()
                                    .map(|h| h.id)
                                    .max()
                                    .unwrap_or(0)
                                    + 1;
                                let radius = config.eikonal.default_point_hint_radius_mm;
                                let weight = config.eikonal.default_hint_weight;
                                config.eikonal.point_hints.push(PointNormalHint {
                                    id: next_id,
                                    object_id: sel_id,
                                    local_position: local_pt.to_array(),
                                    local_direction: local_dir.to_array(),
                                    influence_radius_mm: radius,
                                    weight,
                                });
                                plate.selected_point_hint_id = Some(next_id);
                                plate.is_dragging_point_hint_dir = true;
                                plate.status_message = format!(
                                    "Placed 3D point hint #{next_id} at ({:.1}, {:.1}, {:.1}) — drag to aim normal vector.",
                                    local_pt.x, local_pt.y, local_pt.z
                                );
                                mouse_motion.clear();
                                return;
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        // Check if the user clicked on the Prime / Purge Tower to drag it on the build plate
        if plate.hovered_purge_tower {
            if let (Some(ray), Some(([tcx, tcy], _))) = (cursor_ray, current_tower_footprint) {
                if let Some(plane_pt) = intersect_ray_z_plane(ray, 0.0) {
                    plate.is_dragging_purge_tower = true;
                    plate.drag_offset_xy = Vec2::new(tcx, tcy) - plane_pt.xy();
                    config.gcode.purge_tower_auto_position = false;
                    config.gcode.purge_tower_position_xy = [tcx, tcy];
                    plate.status_message = format!(
                        "Dragging Prime / Purge Tower ({tcx:.1}, {tcy:.1} mm) — release to update toolpaths."
                    );
                    mouse_motion.clear();
                    return;
                }
            }
        }

        // Raycast against all visible objects on the active plate (or all visible assembly parts in Assembly View)
        if let Some(ray) = cursor_ray {
            let active_idx = plate.active_plate_index;
            let in_assembly_view = plate.assembly_view_active;
            let hide_non_printable = !in_assembly_view
                && plate.hide_non_printable_on_plate
                && plate
                    .objects
                    .iter()
                    .any(|o| o.plate_index == active_idx && o.printable);
            let mut closest_hit: Option<(u64, f32)> = None;
            for obj in &plate.objects {
                if !obj.visible {
                    continue;
                }
                if !in_assembly_view {
                    if obj.plate_index != active_idx || (hide_non_printable && !obj.printable) {
                        continue;
                    }
                }
                if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                    if let Some(dist) = obj.raycast_mesh(obj_tf, ray) {
                        if closest_hit.map_or(true, |(_, best_d)| dist < best_d) {
                            closest_hit = Some((obj.object_id, dist));
                        }
                    }
                }
            }

            if let Some((hit_id, _)) = closest_hit {
                let was_already_selected = plate.selected_object_id == Some(hit_id);
                plate.selected_object_id = Some(hit_id);
                if in_assembly_view {
                    if was_already_selected {
                        if let Some(obj) = plate.objects.iter_mut().find(|o| o.object_id == hit_id) {
                            obj.printable = !obj.printable;
                            let state_label = if obj.printable {
                                "Included for printing"
                            } else {
                                "Excluded (reference ghost)"
                            };
                            plate.status_message =
                                format!("Assembly View: '{}' -> {state_label}.", obj.name);
                        }
                    } else if let Some(obj) = plate.objects.iter().find(|o| o.object_id == hit_id) {
                        let mat_suffix = if obj.step_material_name.is_empty() {
                            String::new()
                        } else {
                            format!(" [{}]", obj.step_material_name)
                        };
                        plate.status_message = format!(
                            "Selected '{}'{} in Assembly View (click again to toggle Printable).",
                            obj.name, mat_suffix
                        );
                    }
                } else if plate.tool_mode == ToolMode::MoveOnBed {
                    if let Some(plane_pt) = intersect_ray_z_plane(ray, 0.0) {
                        if let Some(obj) = plate.objects.iter().find(|o| o.object_id == hit_id) {
                            if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                                plate.is_dragging_object = true;
                                plate.drag_offset_xy = obj_tf.translation.xy() - plane_pt.xy();
                            }
                        }
                    }
                } else if plate.tool_mode == ToolMode::Rotate {
                    plate.is_dragging_object = true;
                }
            }
        }
    }

    if mouse_buttons.just_released(MouseButton::Left) {
        plate.is_dragging_object = false;
        plate.is_dragging_point_hint_dir = false;
        if plate.is_dragging_purge_tower {
            plate.is_dragging_purge_tower = false;
            vis_state.dirty_planned_gcode = true;
            vis_state.dirty_toolpaths_mesh = true;
            plate.status_message = format!(
                "Placed Prime / Purge Tower at ({:.1}, {:.1} mm).",
                config.gcode.purge_tower_position_xy[0], config.gcode.purge_tower_position_xy[1]
            );
        }
    }

    let mut delta_drag = Vec2::ZERO;
    for ev in mouse_motion.read() {
        delta_drag += ev.delta;
    }

    let mut scroll = 0.0_f32;
    for ev in mouse_wheel.read() {
        scroll += ev.y;
    }

    // 3a-0. Active dragging of the Prime / Purge Tower across the build plate (`z = 0.0`)
    if plate.is_dragging_purge_tower && mouse_buttons.pressed(MouseButton::Left) {
        if let Some(ray) = cursor_ray {
            if let Some(plane_pt) = intersect_ray_z_plane(ray, 0.0) {
                let (_, [tw, td]) =
                    current_tower_footprint.unwrap_or(([0.0, 0.0], [24.0, 12.0]));
                let edge_margin = config.arrangement.bed_edge_margin_mm.max(4.0);
                let half_bed_x =
                    (0.5 * config.bed.width_x - edge_margin - 0.5 * tw).max(0.0);
                let half_bed_y =
                    (0.5 * config.bed.depth_y - edge_margin - 0.5 * td).max(0.0);
                let target_xy = plane_pt.xy() + plate.drag_offset_xy;
                let nx = target_xy.x.clamp(-half_bed_x, half_bed_x);
                let ny = target_xy.y.clamp(-half_bed_y, half_bed_y);
                let old_xy = config.gcode.purge_tower_position_xy;
                config.gcode.purge_tower_auto_position = false;
                config.gcode.purge_tower_position_xy = [nx, ny];
                plate.status_message =
                    format!("Prime / Purge Tower Position: X = {nx:.1} mm, Y = {ny:.1} mm");

                // Also translate any already-planned PurgeTower segments live in 3D while dragging!
                let dx = nx - old_xy[0];
                let dy = ny - old_xy[1];
                if (dx.abs() > 1.0e-3 || dy.abs() > 1.0e-3)
                    && vis_state.cached_planned_gcode.is_some()
                {
                    let delta_v = Vec3::new(dx, dy, 0.0);
                    if let Some(ref mut planned) = vis_state.cached_planned_gcode {
                        for layer in &mut planned.layers {
                            for seg in &mut layer.segments {
                                if seg.kind == crate::gcode::PlannedMoveKind::PurgeTower {
                                    seg.p0_local += delta_v;
                                    seg.p1_local += delta_v;
                                    seg.p0_bed += delta_v;
                                    seg.p1_bed += delta_v;
                                }
                            }
                        }
                    }
                    vis_state.dirty_toolpaths_mesh = true;
                }
            }
        }
        return;
    }

    // 3a. Interactive aiming of the selected 3D point hint's normal direction vector
    if plate.is_dragging_point_hint_dir && mouse_buttons.pressed(MouseButton::Left) {
        if delta_drag != Vec2::ZERO {
            if let (Some(sel_id), Some(hid)) =
                (plate.selected_object_id, plate.selected_point_hint_id)
            {
                if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id) {
                    if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                        if let Some(hint) = config
                            .eikonal
                            .point_hints
                            .iter_mut()
                            .find(|h| h.object_id == sel_id && h.id == hid)
                        {
                            // First try aiming the 3D arrow directly toward the cursor ray's projection
                            // on the camera-parallel plane passing through the hint's world position
                            let w_base = obj_tf.transform_point(Vec3::from(hint.local_position));
                            let cam_fwd = *cam_transform.forward();
                            let mut updated = false;
                            if let Some(ray) = cursor_ray {
                                if let Some(plane_hit) =
                                    intersect_ray_plane(ray, w_base, cam_fwd)
                                {
                                    let offset = plane_hit - w_base;
                                    if offset.length() > 1.5 {
                                        let new_world_dir = offset.normalize();
                                        let new_local_dir = (obj_tf.rotation.inverse()
                                            * new_world_dir)
                                            .normalize_or_zero();
                                        if new_local_dir.length_squared() > 0.5 {
                                            hint.local_direction = new_local_dir.to_array();
                                            updated = true;
                                        }
                                    }
                                }
                            }
                            if !updated {
                                let right = *cam_transform.right();
                                let up = *cam_transform.up();
                                let w_dir = (obj_tf.rotation * Vec3::from(hint.local_direction))
                                    .normalize_or_zero();
                                let rot_yaw = Quat::from_axis_angle(up, delta_drag.x * 0.012);
                                let rot_pitch = Quat::from_axis_angle(right, -delta_drag.y * 0.012);
                                let new_world_dir = (rot_yaw * rot_pitch * w_dir).normalize_or_zero();
                                let new_local_dir =
                                    (obj_tf.rotation.inverse() * new_world_dir).normalize_or_zero();
                                if new_local_dir.length_squared() > 0.5 {
                                    hint.local_direction = new_local_dir.to_array();
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // 3b. Active object manipulation when dragging in MoveOnBed or Rotate mode
    if plate.is_dragging_object && mouse_buttons.pressed(MouseButton::Left) {
        if let Some(sel_id) = plate.selected_object_id {
            match plate.tool_mode {
                ToolMode::MoveOnBed => {
                    if let Some(ray) = cursor_ray {
                        if let Some(plane_pt) = intersect_ray_z_plane(ray, 0.0) {
                            let target_xy = plane_pt.xy() + plate.drag_offset_xy;
                            if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id)
                            {
                                if let Ok(mut obj_tf) = object_transforms.get_mut(obj.entity) {
                                    obj_tf.translation.x = target_xy.x;
                                    obj_tf.translation.y = target_xy.y;
                                    snap_object_to_bed(obj, &mut obj_tf);
                                }
                            }
                        }
                    }
                    return;
                }
                ToolMode::Rotate => {
                    if delta_drag != Vec2::ZERO {
                        if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id) {
                            if let Ok(mut obj_tf) = object_transforms.get_mut(obj.entity) {
                                let yaw_rot = Quat::from_rotation_z(-delta_drag.x * 0.01);
                                let pitch_rot = Quat::from_rotation_x(delta_drag.y * 0.01);
                                obj_tf.rotation = (yaw_rot * obj_tf.rotation * pitch_rot).normalize();
                                snap_object_to_bed(obj, &mut obj_tf);
                            }
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    // 4. Camera orbit / pan / zoom
    if delta_drag == Vec2::ZERO && scroll == 0.0 {
        return;
    }

    if mouse_buttons.pressed(MouseButton::Left) {
        orbit.yaw -= delta_drag.x * 0.008;
        orbit.pitch = (orbit.pitch + delta_drag.y * 0.008).clamp(-1.50, 1.50);
    } else if mouse_buttons.pressed(MouseButton::Right)
        || mouse_buttons.pressed(MouseButton::Middle)
    {
        let right = cam_transform.right();
        let up = cam_transform.up();
        let pan_scale = orbit.radius * 0.0015;
        orbit.focus += (-right * delta_drag.x + up * delta_drag.y) * pan_scale;
    }

    if scroll != 0.0 {
        let zoom_factor = (1.0 - scroll * 0.1).clamp(0.5, 2.0);
        orbit.radius = (orbit.radius * zoom_factor).clamp(5.0, 50_000.0);
    }

    let eye = compute_orbit_eye(&orbit);
    *cam_transform = Transform::from_translation(eye).looking_at(orbit.focus, Vec3::Z);
}

/// Computes the local-space `(position, initial_normal)` for placing a 3D point hint:
/// 1. If the 2D cross-section slice plane is active and the cursor ray intersects it inside
///    the object's local bounding box, places the point directly on the 2D slice plane.
/// 2. Otherwise, raycasts the object's surface mesh and places the point slightly inside
///    the surface (`1.5 mm` inward along `-normal`).
fn compute_point_hint_placement(
    obj: &SceneObject,
    obj_tf: &Transform,
    vis_state: &crate::field_vis::FieldVisualizationState,
    ray: Ray3d,
) -> Option<(Vec3, Vec3)> {
    let inv_mat = obj_tf.compute_matrix().inverse();
    let local_origin = inv_mat.transform_point3(ray.origin);
    let local_dir = inv_mat.transform_vector3(*ray.direction).normalize_or_zero();
    if local_dir.length_squared() < 1e-6 {
        return None;
    }

    // Priority 1: Active 2D Cross-Section Slice Plane
    if vis_state.show_slice_plane {
        let t = vis_state.slice_normalized_pos.clamp(0.0, 1.0);
        let (plane_normal, plane_coord) = match vis_state.slice_axis {
            SliceAxis::X => (Vec3::X, obj.local_min.x + t * (obj.local_max.x - obj.local_min.x)),
            SliceAxis::Y => (Vec3::Y, obj.local_min.y + t * (obj.local_max.y - obj.local_min.y)),
            SliceAxis::Z => (Vec3::Z, obj.local_min.z + t * (obj.local_max.z - obj.local_min.z)),
        };
        let denom = local_dir.dot(plane_normal);
        if denom.abs() > 1e-5 {
            let dist = (plane_coord - local_origin.dot(plane_normal)) / denom;
            if dist > 0.0 {
                let hit = local_origin + local_dir * dist;
                let margin = 2.0_f32;
                if hit.x >= obj.local_min.x - margin
                    && hit.x <= obj.local_max.x + margin
                    && hit.y >= obj.local_min.y - margin
                    && hit.y <= obj.local_max.y + margin
                    && hit.z >= obj.local_min.z - margin
                    && hit.z <= obj.local_max.z + margin
                {
                    let up_local = (obj_tf.rotation.inverse() * Vec3::Z).normalize_or_zero();
                    let default_dir = if up_local.length_squared() > 0.5 {
                        up_local
                    } else {
                        Vec3::Z
                    };
                    return Some((hit, default_dir));
                }
            }
        }
    }

    // Priority 2: Object surface mesh hit (inset slightly into the interior)
    if let Some((_, local_hit, local_normal, _)) = obj.raycast_surface_patch(obj_tf, ray) {
        let inset_pt = local_hit - local_normal * 1.5;
        let up_local = (obj_tf.rotation.inverse() * Vec3::Z).normalize_or_zero();
        let dir = if local_normal.dot(up_local) >= -0.1 {
            local_normal
        } else {
            -local_normal
        };
        return Some((inset_pt, dir.normalize_or_zero()));
    }

    None
}

pub fn compute_orbit_eye(orbit: &OrbitCamera) -> Vec3 {
    let cos_pitch = orbit.pitch.cos();
    let offset = Vec3::new(
        orbit.radius * cos_pitch * orbit.yaw.cos(),
        orbit.radius * cos_pitch * orbit.yaw.sin(),
        orbit.radius * orbit.pitch.sin(),
    );
    orbit.focus + offset
}

/// Draws the configured print bed grid, build volume box, selection bounding box,
/// $\le 27$-face simplified convex hull overlay (`PlaceOnFace`), selectable B-Rep / planar
/// mesh surface patches (`SurfaceHint*`), and 3D point normal hint gizmos (`PointHint`).
pub fn draw_viewport_gizmos_system(
    mut gizmos: Gizmos,
    config: Res<SlicerConfig>,
    plate: Res<BuildPlateState>,
    vis_state: Res<crate::field_vis::FieldVisualizationState>,
    object_transforms: Query<&Transform, With<CadObjectEntity>>,
) {
    let bed = &config.bed;
    let grid_color = Color::srgba(0.35, 0.38, 0.44, 0.45);
    let border_color = Color::srgba(0.55, 0.62, 0.72, 0.85);
    let volume_color = Color::srgba(0.38, 0.44, 0.54, 0.25);

    match bed.shape {
        BedShape::Rectangular => {
            let hx = 0.5 * bed.width_x;
            let hy = 0.5 * bed.depth_y;
            let step = bed.grid_spacing.max(5.0);

            let mut x = -hx;
            while x <= hx + 1e-3 {
                gizmos.line(Vec3::new(x, -hy, 0.0), Vec3::new(x, hy, 0.0), grid_color);
                x += step;
            }
            let mut y = -hy;
            while y <= hy + 1e-3 {
                gizmos.line(Vec3::new(-hx, y, 0.0), Vec3::new(hx, y, 0.0), grid_color);
                y += step;
            }

            // Outer bed rectangle
            gizmos.linestrip(
                [
                    Vec3::new(-hx, -hy, 0.0),
                    Vec3::new(hx, -hy, 0.0),
                    Vec3::new(hx, hy, 0.0),
                    Vec3::new(-hx, hy, 0.0),
                    Vec3::new(-hx, -hy, 0.0),
                ],
                border_color,
            );

            if bed.show_volume_box {
                let hz = bed.height_z;
                gizmos.linestrip(
                    [
                        Vec3::new(-hx, -hy, hz),
                        Vec3::new(hx, -hy, hz),
                        Vec3::new(hx, hy, hz),
                        Vec3::new(-hx, hy, hz),
                        Vec3::new(-hx, -hy, hz),
                    ],
                    volume_color,
                );
                for &(cx, cy) in &[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
                    gizmos.line(
                        Vec3::new(cx, cy, 0.0),
                        Vec3::new(cx, cy, hz),
                        volume_color,
                    );
                }
            }
        }
        BedShape::Circular => {
            let radius = 0.5 * bed.width_x;
            let segments = 64;
            let mut ring_pts = Vec::with_capacity(segments + 1);
            for i in 0..=segments {
                let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
                ring_pts.push(Vec3::new(radius * angle.cos(), radius * angle.sin(), 0.0));
            }
            gizmos.linestrip(ring_pts.clone(), border_color);

            if bed.show_volume_box {
                for pt in &mut ring_pts {
                    pt.z = bed.height_z;
                }
                gizmos.linestrip(ring_pts, volume_color);
            }

            let step = bed.grid_spacing.max(5.0);
            let mut x = -radius;
            while x <= radius {
                let y_span = (radius * radius - x * x).max(0.0).sqrt();
                gizmos.line(
                    Vec3::new(x, -y_span, 0.0),
                    Vec3::new(x, y_span, 0.0),
                    grid_color,
                );
                gizmos.line(
                    Vec3::new(-y_span, x, 0.0),
                    Vec3::new(y_span, x, 0.0),
                    grid_color,
                );
                x += step;
            }
        }
    }

    // Coordinate origin axes placed at the printer's G-code origin:
    // - Front-left corner `(-width_x/2, -depth_y/2, 0)` for rectangular beds with corner origin
    // - Bed center `(0, 0, 0)` for circular beds or when `gcode_origin_at_bed_center` is enabled
    let origin_pos = config.gcode_origin_scene_pos();
    gizmos.line(
        origin_pos,
        origin_pos + Vec3::new(25.0, 0.0, 0.0),
        Color::srgb(0.95, 0.25, 0.25),
    );
    gizmos.line(
        origin_pos,
        origin_pos + Vec3::new(0.0, 25.0, 0.0),
        Color::srgb(0.25, 0.90, 0.35),
    );
    gizmos.line(
        origin_pos,
        origin_pos + Vec3::new(0.0, 0.0, 25.0),
        Color::srgb(0.30, 0.55, 0.98),
    );

    // When the printer's G-code origin is at the front-left corner, draw a subtle reticle at the
    // bed center `(0, 0, 0)` so the default object location / auto-arrangement origin remains clear.
    if origin_pos.length_squared() > 1.0e-3 {
        let center_mark_color = Color::srgba(0.62, 0.70, 0.82, 0.65);
        gizmos.line(
            Vec3::new(-7.0, 0.0, 0.0),
            Vec3::new(7.0, 0.0, 0.0),
            center_mark_color,
        );
        gizmos.line(
            Vec3::new(0.0, -7.0, 0.0),
            Vec3::new(0.0, 7.0, 0.0),
            center_mark_color,
        );
    }

    // Resolve the selected object's world Transform for toolpath/layer scrub tracking
    let selected_obj_tf = plate
        .selected_object_id
        .and_then(|sel_id| plate.objects.iter().find(|o| o.object_id == sel_id))
        .and_then(|obj| object_transforms.get(obj.entity).ok().copied())
        .unwrap_or(Transform::IDENTITY);

    let scrub_pose = vis_state.compute_active_scrub_pose(&config, selected_obj_tf);

    // Highlight the active scrubbed move segment & nozzle discharge point when scrubbing within a layer
    // or when the 3D Nozzle / Clearance / Gravity gizmo is active
    if let Some(pose) = scrub_pose {
        if vis_state.layer_move_scrub_limit.is_some()
            || config.machine.show_nozzle_clearance_gizmo
        {
            let highlight_col = Color::srgb(1.0, 0.96, 0.28);
            gizmos.line(pose.seg_start_bed, pose.tip_bed, highlight_col);
            let ring_r = (0.5 * pose.width_mm).clamp(0.25, 0.80);
            let mut tip_ring = Vec::with_capacity(17);
            for k in 0..=16 {
                let theta = (k as f32 / 16.0) * std::f32::consts::TAU;
                let local_p = Vec3::new(ring_r * theta.cos(), ring_r * theta.sin(), 0.05);
                tip_ring.push(pose.frame_bed.nozzle_local_to_bed(pose.tip_bed, local_p));
            }
            gizmos.linestrip(tip_ring, highlight_col);
        }
    }

    // Optional 3D visualization of the queried Nozzle Local Frame, active tool XZ clearance
    // profile, and Gravity direction vector in bed coordinates (tracks active layer & within-layer scrub)
    if config.machine.show_nozzle_clearance_gizmo {
        let (tip_bed, frame, gravity, tool_opt) = if let Some(pose) = scrub_pose {
            let tool = config
                .tools
                .get(pose.tool_id)
                .or_else(|| config.active_tool());
            (pose.tip_bed, pose.frame_bed, pose.gravity_bed, tool)
        } else {
            let fallback_tip = if let Some(sel_id) = plate.selected_object_id {
                if let Some(obj) = plate.objects.iter().find(|o| o.object_id == sel_id) {
                    if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                        let (min_p, max_p) = obj.compute_world_aabb(obj_tf);
                        Vec3::new(
                            0.5 * (min_p.x + max_p.x),
                            0.5 * (min_p.y + max_p.y),
                            max_p.z + 2.0,
                        )
                    } else {
                        Vec3::new(0.0, 0.0, 35.0)
                    }
                } else {
                    Vec3::new(0.0, 0.0, 35.0)
                }
            } else {
                Vec3::new(0.0, 0.0, 35.0)
            };
            (
                fallback_tip,
                config.query_nozzle_frame(fallback_tip, Vec3::X),
                config.query_gravity_bed(fallback_tip),
                config.active_tool(),
            )
        };

        // Draw Nozzle Local Orthonormal Basis (X_travel = Red, Y_lateral = Green, Z_nozzle = Cyan)
        gizmos.arrow(
            tip_bed,
            tip_bed + frame.travel_axis * 24.0,
            Color::srgb(1.0, 0.30, 0.25),
        );
        gizmos.arrow(
            tip_bed,
            tip_bed + frame.lateral_axis * 24.0,
            Color::srgb(0.25, 0.95, 0.40),
        );
        gizmos.arrow(
            tip_bed,
            tip_bed + frame.nozzle_axis * 32.0,
            Color::srgb(0.20, 0.85, 1.0),
        );

        // Draw Gravity Vector in Bed Coordinates (Magenta arrow)
        gizmos.arrow(
            tip_bed,
            tip_bed + gravity * 28.0,
            Color::srgb(0.98, 0.32, 0.88),
        );

        // Draw the active tool's clearance profile in the nozzle's local frame
        if let Some(tool) = tool_opt {
            let profile_color = Color::srgba(1.0, 0.72, 0.18, 0.85);
            match tool.clearance_mode {
                ClearanceProfileMode::PiecewiseXZ => {
                    let ring_segments = 24usize;
                    for pt in &tool.clearance_profile_xz {
                        let mut ring = Vec::with_capacity(ring_segments + 1);
                        for k in 0..=ring_segments {
                            let theta = (k as f32 / ring_segments as f32) * std::f32::consts::TAU;
                            let local_p = Vec3::new(
                                pt.x_radius_mm * theta.cos(),
                                pt.x_radius_mm * theta.sin(),
                                pt.z_height_mm,
                            );
                            ring.push(frame.nozzle_local_to_bed(tip_bed, local_p));
                        }
                        gizmos.linestrip(ring, profile_color);
                    }
                    for dir_2d in [
                        Vec2::new(1.0, 0.0),
                        Vec2::new(-1.0, 0.0),
                        Vec2::new(0.0, 1.0),
                        Vec2::new(0.0, -1.0),
                    ] {
                        let meridian: Vec<Vec3> = tool
                            .clearance_profile_xz
                            .iter()
                            .map(|pt| {
                                frame.nozzle_local_to_bed(
                                    tip_bed,
                                    Vec3::new(
                                        dir_2d.x * pt.x_radius_mm,
                                        dir_2d.y * pt.x_radius_mm,
                                        pt.z_height_mm,
                                    ),
                                )
                            })
                            .collect();
                        if meridian.len() >= 2 {
                            gizmos.linestrip(meridian, profile_color);
                        }
                    }
                }
                ClearanceProfileMode::ParametricCone => {
                    let ring_segments = 24usize;
                    let h = tool.cone_height_mm.max(2.0);
                    let z_levels = [0.0_f32, 0.5 * h, h];
                    for &z in &z_levels {
                        if let Some((r, _)) = tool.clearance_half_widths_xy_at_z(z) {
                            let mut ring = Vec::with_capacity(ring_segments + 1);
                            for k in 0..=ring_segments {
                                let theta =
                                    (k as f32 / ring_segments as f32) * std::f32::consts::TAU;
                                let local_p = Vec3::new(r * theta.cos(), r * theta.sin(), z);
                                ring.push(frame.nozzle_local_to_bed(tip_bed, local_p));
                            }
                            gizmos.linestrip(ring, profile_color);
                        }
                    }
                    if let (Some((r0, _)), Some((r1, _))) = (
                        tool.clearance_half_widths_xy_at_z(0.0),
                        tool.clearance_half_widths_xy_at_z(h),
                    ) {
                        for dir_2d in [
                            Vec2::new(1.0, 0.0),
                            Vec2::new(-1.0, 0.0),
                            Vec2::new(0.0, 1.0),
                            Vec2::new(0.0, -1.0),
                        ] {
                            let p0 = frame.nozzle_local_to_bed(
                                tip_bed,
                                Vec3::new(dir_2d.x * r0, dir_2d.y * r0, 0.0),
                            );
                            let p1 = frame.nozzle_local_to_bed(
                                tip_bed,
                                Vec3::new(dir_2d.x * r1, dir_2d.y * r1, h),
                            );
                            gizmos.line(p0, p1, profile_color);
                        }
                    }
                }
                ClearanceProfileMode::RectilinearCone => {
                    let h = tool.rect_height_mm.max(2.0);
                    let z_levels = [0.0_f32, 0.5 * h, h];
                    for &z in &z_levels {
                        if let Some((wx, wy)) = tool.clearance_half_widths_xy_at_z(z) {
                            let corners = [
                                Vec3::new(wx, wy, z),
                                Vec3::new(-wx, wy, z),
                                Vec3::new(-wx, -wy, z),
                                Vec3::new(wx, -wy, z),
                                Vec3::new(wx, wy, z),
                            ];
                            let rect_strip: Vec<Vec3> = corners
                                .iter()
                                .map(|&c| frame.nozzle_local_to_bed(tip_bed, c))
                                .collect();
                            gizmos.linestrip(rect_strip, profile_color);
                        }
                    }
                    if let (Some((wx0, wy0)), Some((wx1, wy1))) = (
                        tool.clearance_half_widths_xy_at_z(0.0),
                        tool.clearance_half_widths_xy_at_z(h),
                    ) {
                        // 4 corner pyramid edges + 4 principal axis face-center lines
                        for (sx, sy) in [
                            (1.0_f32, 1.0_f32),
                            (-1.0, 1.0),
                            (-1.0, -1.0),
                            (1.0, -1.0),
                            (1.0, 0.0),
                            (-1.0, 0.0),
                            (0.0, 1.0),
                            (0.0, -1.0),
                        ] {
                            let p0 = frame.nozzle_local_to_bed(
                                tip_bed,
                                Vec3::new(sx * wx0, sy * wy0, 0.0),
                            );
                            let p1 = frame.nozzle_local_to_bed(
                                tip_bed,
                                Vec3::new(sx * wx1, sy * wy1, h),
                            );
                            gizmos.line(p0, p1, profile_color);
                        }
                    }
                }
            }
        }
    }

    // Draw each visible object's 2D `exclude_object` convex-hull footprint polygon on the build plate
    for obj in plate
        .objects
        .iter()
        .filter(|o| o.visible && o.plate_index == plate.active_plate_index)
    {
        let Ok(obj_tf) = object_transforms.get(obj.entity) else {
            continue;
        };
        let (poly_xy, _) = obj.exclude_object_polygon_and_center_scene_xy(obj_tf, &config, &vis_state);
        if poly_xy.len() >= 2 {
            let is_sel = plate.selected_object_id == Some(obj.object_id);
            let outline_color = if is_sel {
                Color::srgba(0.98, 0.78, 0.22, 0.95)
            } else {
                Color::srgba(0.32, 0.82, 0.96, 0.78)
            };
            gizmos.linestrip(
                poly_xy.iter().map(|&[x, y]| Vec3::new(x, y, 0.02)),
                outline_color,
            );
        }
    }

    // Draw pre-slicing & live Purge Tower footprint preview on the build plate when a tower mode is active
    if config.gcode.purge_mode.uses_purge_tower() && vis_state.show_purge_tower {
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        for obj in plate
            .objects
            .iter()
            .filter(|o| o.printable && o.plate_index == plate.active_plate_index)
        {
            if let Ok(obj_tf) = object_transforms.get(obj.entity) {
                let (bmin, bmax) = obj.compute_world_aabb(obj_tf);
                min_x = min_x.min(bmin.x);
                max_x = max_x.max(bmax.x);
                min_y = min_y.min(bmin.y);
                max_y = max_y.max(bmax.y);
            }
        }
        let aabb_opt = if min_x <= max_x && min_y <= max_y {
            Some(([min_x, min_y], [max_x, max_y]))
        } else {
            None
        };
        let est_strips = (config.tools.len().saturating_sub(1).max(1) * 3).clamp(3, 12);
        let ([cx, cy], [tw, td]) = config.resolve_purge_tower_footprint_scene(aabb_opt, est_strips);
        let x0 = cx - 0.5 * tw;
        let x1 = cx + 0.5 * tw;
        let y0 = cy - 0.5 * td;
        let y1 = cy + 0.5 * td;
        let z_bed = 0.04;
        let is_active_tower = plate.hovered_purge_tower || plate.is_dragging_purge_tower;
        let tower_col = if is_active_tower {
            Color::srgb(1.0, 0.88, 0.22)
        } else {
            Color::srgba(0.96, 0.44, 0.64, 0.92)
        };
        let tower_dim = if is_active_tower {
            Color::srgba(1.0, 0.88, 0.22, 0.65)
        } else {
            Color::srgba(0.96, 0.44, 0.64, 0.42)
        };

        // Base footprint rectangle
        gizmos.linestrip(
            [
                Vec3::new(x0, y0, z_bed),
                Vec3::new(x1, y0, z_bed),
                Vec3::new(x1, y1, z_bed),
                Vec3::new(x0, y1, z_bed),
                Vec3::new(x0, y0, z_bed),
            ],
            tower_col,
        );
        // Center drag handle crosshair
        let handle_r = (0.18 * td.min(tw)).clamp(2.0, 5.0);
        gizmos.line(
            Vec3::new(cx - handle_r, cy, z_bed + 0.02),
            Vec3::new(cx + handle_r, cy, z_bed + 0.02),
            tower_col,
        );
        gizmos.line(
            Vec3::new(cx, cy - handle_r, z_bed + 0.02),
            Vec3::new(cx, cy + handle_r, z_bed + 0.02),
            tower_col,
        );
        // Optional anchor brim outline
        if config.gcode.purge_tower_brim {
            let b_pad = 0.65;
            gizmos.linestrip(
                [
                    Vec3::new(x0 - b_pad, y0 - b_pad, z_bed),
                    Vec3::new(x1 + b_pad, y0 - b_pad, z_bed),
                    Vec3::new(x1 + b_pad, y1 + b_pad, z_bed),
                    Vec3::new(x0 - b_pad, y1 + b_pad, z_bed),
                    Vec3::new(x0 - b_pad, y0 - b_pad, z_bed),
                ],
                tower_dim,
            );
        }
        // Horizontal strip dividers & center reticle so user can see horizontal growth direction
        let n_div = 4usize;
        for k in 1..n_div {
            let tx = x0 + (k as f32 / n_div as f32) * (x1 - x0);
            gizmos.line(
                Vec3::new(tx, y0, z_bed),
                Vec3::new(tx, y1, z_bed),
                tower_dim,
            );
        }
        // Subtle 3D wireframe box preview before toolpaths are shown
        let z_top = 1.60;
        draw_aabb_wireframe(
            &mut gizmos,
            Vec3::new(x0, y0, z_bed),
            Vec3::new(x1, y1, z_top),
            tower_dim,
        );
    }

    // Selected object gizmos & overlays
    let Some(sel_id) = plate.selected_object_id else {
        return;
    };
    let Some(obj) = plate
        .objects
        .iter()
        .find(|o| o.object_id == sel_id && o.plate_index == plate.active_plate_index)
    else {
        return;
    };
    let Ok(obj_tf) = object_transforms.get(obj.entity) else {
        return;
    };

    if plate.tool_mode == ToolMode::PlaceOnFace {
        // Render all <= 27 simplified convex hull faces, highlighting the hovered face
        for face in &obj.hull.faces {
            if face.polygon.len() < 3 {
                continue;
            }
            let is_hovered = plate.hovered_hull_face == Some(face.face_index);
            let edge_color = if is_hovered {
                Color::srgb(1.0, 0.82, 0.15)
            } else {
                Color::srgba(0.20, 0.92, 0.78, 0.70)
            };

            let mut world_loop: Vec<Vec3> = face
                .polygon
                .iter()
                .map(|&p| obj_tf.transform_point(p))
                .collect();
            world_loop.push(world_loop[0]);
            gizmos.linestrip(world_loop, edge_color);

            if is_hovered {
                let world_centroid = obj_tf.transform_point(face.centroid);
                let world_normal = (obj_tf.rotation * face.normal).normalize_or_zero();
                gizmos.arrow(
                    world_centroid,
                    world_centroid + world_normal * 18.0,
                    Color::srgb(1.0, 0.45, 0.10),
                );
            }
        }
    } else {
        // Draw world-space AABB selection wireframe around the active object
        let (min_p, max_p) = obj.compute_world_aabb(obj_tf);
        let sel_color = Color::srgba(0.98, 0.78, 0.22, 0.75);
        draw_aabb_wireframe(&mut gizmos, min_p, max_p, sel_color);
    }

    // --- Render Active & Hovered Surface-Face Orientation Hints ---
    for sh in config
        .eikonal
        .surface_hints
        .iter()
        .filter(|h| h.object_id == sel_id)
    {
        if let Some(patch) = obj.surface_patches.get(sh.patch_id as usize) {
            let is_selected = plate.selected_surface_hint_patch == Some(sh.patch_id);
            let is_ui_hovered = plate.ui_hovered_surface_hint_patch == Some(sh.patch_id);
            let is_vp_hovered = matches!(
                plate.tool_mode,
                ToolMode::SurfaceHintOrthogonal
                    | ToolMode::SurfaceHintTangent
                    | ToolMode::SurfaceHintConformalSkin
            ) && plate.hovered_surface_patch == Some(sh.patch_id);
            let show_arrows = is_selected || is_ui_hovered || is_vp_hovered;

            let color = if is_ui_hovered {
                Color::srgb(1.0, 0.92, 0.20)
            } else if is_selected {
                match sh.mode {
                    SurfaceHintMode::NormalOrthogonalToSurface => Color::srgb(0.15, 0.95, 0.98),
                    SurfaceHintMode::NormalTangentToSurface => Color::srgb(1.0, 0.42, 0.85),
                    SurfaceHintMode::ConformalSurfaceSkin => Color::srgb(0.15, 0.98, 0.55),
                }
            } else {
                match sh.mode {
                    SurfaceHintMode::NormalOrthogonalToSurface => {
                        Color::srgba(0.15, 0.95, 0.98, 0.55)
                    }
                    SurfaceHintMode::NormalTangentToSurface => Color::srgba(1.0, 0.42, 0.85, 0.55),
                    SurfaceHintMode::ConformalSurfaceSkin => Color::srgba(0.15, 0.98, 0.55, 0.60),
                }
            };

            draw_surface_patch_gizmo(
                &mut gizmos,
                patch,
                obj_tf,
                color,
                if show_arrows { Some(sh.mode) } else { None },
            );
            if is_ui_hovered {
                let w_center = obj_tf.transform_point(patch.centroid);
                gizmos.sphere(w_center, Quat::IDENTITY, 1.8, color);
            }
        }
    }

    if matches!(
        plate.tool_mode,
        ToolMode::SurfaceHintOrthogonal
            | ToolMode::SurfaceHintTangent
            | ToolMode::SurfaceHintConformalSkin
    ) {
        if let Some(hovered_pid) = plate.hovered_surface_patch {
            if let Some(patch) = obj.surface_patches.get(hovered_pid as usize) {
                let preview_mode = match plate.tool_mode {
                    ToolMode::SurfaceHintOrthogonal => SurfaceHintMode::NormalOrthogonalToSurface,
                    ToolMode::SurfaceHintTangent => SurfaceHintMode::NormalTangentToSurface,
                    ToolMode::SurfaceHintConformalSkin => SurfaceHintMode::ConformalSurfaceSkin,
                    _ => SurfaceHintMode::NormalOrthogonalToSurface,
                };
                draw_surface_patch_gizmo(
                    &mut gizmos,
                    patch,
                    obj_tf,
                    Color::srgb(1.0, 0.88, 0.18),
                    Some(preview_mode),
                );
            }
        }
    }

    // --- Render Active & Preview 3D Point Normal Hints ---
    const ARROW_LEN_MM: f32 = 16.0;
    for ph in config
        .eikonal
        .point_hints
        .iter()
        .filter(|h| h.object_id == sel_id)
    {
        let is_selected = plate.selected_point_hint_id == Some(ph.id);
        let is_ui_hovered = plate.ui_hovered_point_hint_id == Some(ph.id);
        let show_arrow = is_selected || is_ui_hovered;

        let w_base = obj_tf.transform_point(Vec3::from(ph.local_position));
        if !show_arrow {
            // Suppress arrow and tip handle for non-selected/non-hovered point hints to prevent clutter
            gizmos.sphere(
                w_base,
                Quat::IDENTITY,
                1.3,
                Color::srgba(0.25, 0.98, 0.55, 0.65),
            );
            continue;
        }

        let w_dir = (obj_tf.rotation * Vec3::from(ph.local_direction)).normalize_or_zero();
        let w_tip = w_base + w_dir * ARROW_LEN_MM;

        let arrow_color = if is_ui_hovered {
            Color::srgb(1.0, 0.95, 0.25)
        } else {
            Color::srgb(1.0, 0.86, 0.15)
        };
        let base_radius = if is_ui_hovered { 2.0 } else { 1.6 };
        gizmos.sphere(w_base, Quat::IDENTITY, base_radius, arrow_color);
        gizmos.arrow(w_base, w_tip, arrow_color);
        gizmos.sphere(w_tip, Quat::IDENTITY, 1.3, Color::srgb(1.0, 0.48, 0.15));

        // Draw influence radius wireframe circle around the selected or hovered point hint
        let ring_color = if is_ui_hovered {
            Color::srgba(1.0, 0.95, 0.25, 0.70)
        } else {
            Color::srgba(0.25, 0.98, 0.55, 0.45)
        };
        let r = ph.influence_radius_mm.max(1.0);
        let up_ref = if w_dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let t1 = w_dir.cross(up_ref).normalize_or_zero();
        let t2 = w_dir.cross(t1).normalize_or_zero();
        let segs = 24usize;
        let mut ring = Vec::with_capacity(segs + 1);
        for k in 0..=segs {
            let a = (k as f32 / segs as f32) * std::f32::consts::TAU;
            ring.push(w_base + r * (a.cos() * t1 + a.sin() * t2));
        }
        gizmos.linestrip(ring, ring_color);
    }

    if plate.tool_mode == ToolMode::PointHint {
        if let Some((w_pos, w_dir)) = plate.hovered_point_preview {
            let preview_color = Color::srgba(1.0, 0.90, 0.25, 0.75);
            gizmos.sphere(w_pos, Quat::IDENTITY, 1.4, preview_color);
            gizmos.arrow(w_pos, w_pos + w_dir * ARROW_LEN_MM, preview_color);
        }
    }
}

fn draw_surface_patch_gizmo(
    gizmos: &mut Gizmos,
    patch: &SurfacePatch,
    obj_tf: &Transform,
    color: Color,
    mode: Option<SurfaceHintMode>,
) {
    for &[a, b] in &patch.boundary_edges {
        gizmos.line(obj_tf.transform_point(a), obj_tf.transform_point(b), color);
    }

    let w_center = obj_tf.transform_point(patch.centroid);
    let w_normal = (obj_tf.rotation * patch.normal).normalize_or_zero();
    match mode {
        Some(SurfaceHintMode::NormalOrthogonalToSurface) => {
            // Arrow along surface normal (\nabla \tau \parallel \pm n_face -> conformal layers)
            gizmos.arrow(w_center, w_center + w_normal * 14.0, color);
        }
        Some(SurfaceHintMode::NormalTangentToSurface) => {
            // Tangent cross-vectors on the surface (\nabla \tau \perp n_face -> layers meet face at 90°)
            let up = if w_normal.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let t1 = w_normal.cross(up).normalize_or_zero();
            let t2 = w_normal.cross(t1).normalize_or_zero();
            gizmos.arrow(w_center - t1 * 8.0, w_center + t1 * 8.0, color);
            gizmos.arrow(w_center - t2 * 8.0, w_center + t2 * 8.0, color);
        }
        Some(SurfaceHintMode::ConformalSurfaceSkin) => {
            // Stacked parallel offset bars + inward normal arrow indicating N conformal SDF skin layers
            let up = if w_normal.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            let t1 = w_normal.cross(up).normalize_or_zero();
            let t2 = w_normal.cross(t1).normalize_or_zero();
            for step in 0..3 {
                let offset = w_normal * (step as f32 * 2.2);
                gizmos.line(w_center + offset - t1 * 7.0, w_center + offset + t1 * 7.0, color);
                gizmos.line(w_center + offset - t2 * 7.0, w_center + offset + t2 * 7.0, color);
            }
            gizmos.arrow(w_center + w_normal * 6.6, w_center + w_normal * 14.0, color);
        }
        None => {}
    }
}

fn draw_aabb_wireframe(gizmos: &mut Gizmos, min: Vec3, max: Vec3, color: Color) {
    let b0 = Vec3::new(min.x, min.y, min.z);
    let b1 = Vec3::new(max.x, min.y, min.z);
    let b2 = Vec3::new(max.x, max.y, min.z);
    let b3 = Vec3::new(min.x, max.y, min.z);

    let t0 = Vec3::new(min.x, min.y, max.z);
    let t1 = Vec3::new(max.x, min.y, max.z);
    let t2 = Vec3::new(max.x, max.y, max.z);
    let t3 = Vec3::new(min.x, max.y, max.z);

    gizmos.linestrip([b0, b1, b2, b3, b0], color);
    gizmos.linestrip([t0, t1, t2, t3, t0], color);
    gizmos.line(b0, t0, color);
    gizmos.line(b1, t1, color);
    gizmos.line(b2, t2, color);
    gizmos.line(b3, t3, color);
}

fn intersect_ray_z_plane(ray: Ray3d, z_plane: f32) -> Option<Vec3> {
    let dir_z = ray.direction.z;
    if dir_z.abs() < 1e-6 {
        return None;
    }
    let t = (z_plane - ray.origin.z) / dir_z;
    if t > 0.0 {
        Some(ray.origin + *ray.direction * t)
    } else {
        None
    }
}

fn intersect_ray_plane(ray: Ray3d, plane_origin: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denom = ray.direction.dot(plane_normal);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (plane_origin - ray.origin).dot(plane_normal) / denom;
    if t > 0.0 {
        Some(ray.origin + *ray.direction * t)
    } else {
        None
    }
}

fn ray_point_distance(ray: Ray3d, pt: Vec3) -> f32 {
    let v = pt - ray.origin;
    let proj = v.dot(*ray.direction).max(0.0);
    let closest = ray.origin + *ray.direction * proj;
    closest.distance(pt)
}

fn ray_intersects_aabb(ray: Ray3d, min: Vec3, max: Vec3) -> bool {
    let inv_dir = Vec3::new(
        1.0 / ray.direction.x,
        1.0 / ray.direction.y,
        1.0 / ray.direction.z,
    );
    let t1 = (min - ray.origin) * inv_dir;
    let t2 = (max - ray.origin) * inv_dir;
    let tmin = t1.min(t2).max_element();
    let tmax = t1.max(t2).min_element();
    tmax >= tmin.max(0.0)
}
