use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Orthonormal right-handed basis defining the nozzle's local coordinate frame in bed coordinates:
/// - `nozzle_axis` ($\hat{\mathbf{z}}_{\text{nozzle}}$): points opposite to the nozzle discharge direction
///   (i.e. from the nozzle tip up along the nozzle body).
/// - `travel_axis` ($\hat{\mathbf{x}}_{\text{nozzle}}$): points in the direction of toolhead travel,
///   orthogonalized against `nozzle_axis`.
/// - `lateral_axis` ($\hat{\mathbf{y}}_{\text{nozzle}}$): completes the right-handed basis via
///   `nozzle_axis.cross(travel_axis)` so that `travel_axis × lateral_axis = nozzle_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NozzleFrame {
    pub nozzle_axis: Vec3,
    pub travel_axis: Vec3,
    pub lateral_axis: Vec3,
}

impl Default for NozzleFrame {
    fn default() -> Self {
        Self::from_nozzle_and_travel(Vec3::Z, Vec3::X)
    }
}

impl NozzleFrame {
    /// Constructs a right-handed orthonormal basis from a desired `nozzle_axis` (pointing
    /// opposite to the nozzle discharge direction) and a `travel_direction` in bed coordinates.
    pub fn from_nozzle_and_travel(nozzle_axis: Vec3, travel_direction: Vec3) -> Self {
        let z_nozzle = nozzle_axis.try_normalize().unwrap_or(Vec3::Z);

        // Project travel_direction onto the plane orthogonal to z_nozzle
        let projected_travel = travel_direction - z_nozzle * travel_direction.dot(z_nozzle);
        let x_travel = if let Some(unit_t) = projected_travel.try_normalize() {
            unit_t
        } else {
            // Deterministic fallback when travel_direction is zero or collinear with z_nozzle
            let ref_axis = if z_nozzle.x.abs() < 0.9 {
                Vec3::X
            } else {
                Vec3::Y
            };
            (ref_axis - z_nozzle * ref_axis.dot(z_nozzle)).normalize()
        };

        // Right-hand rule: X_travel × Y_lateral = Z_nozzle  =>  Y_lateral = Z_nozzle × X_travel
        let y_lateral = z_nozzle.cross(x_travel).normalize();

        Self {
            nozzle_axis: z_nozzle,
            travel_axis: x_travel,
            lateral_axis: y_lateral,
        }
    }

    /// Transforms a bed-space point into the nozzle's local coordinate frame
    /// `(x_along_travel, y_lateral, z_above_nozzle_tip)` centered at `nozzle_tip_bed`.
    pub fn bed_to_nozzle_local(&self, nozzle_tip_bed: Vec3, point_bed: Vec3) -> Vec3 {
        let rel = point_bed - nozzle_tip_bed;
        Vec3::new(
            rel.dot(self.travel_axis),
            rel.dot(self.lateral_axis),
            rel.dot(self.nozzle_axis),
        )
    }

    /// Transforms a point from the nozzle's local frame `(x_travel, y_lateral, z_nozzle)`
    /// back into bed coordinates given the nozzle tip position `nozzle_tip_bed`.
    pub fn nozzle_local_to_bed(&self, nozzle_tip_bed: Vec3, local_pt: Vec3) -> Vec3 {
        nozzle_tip_bed
            + self.travel_axis * local_pt.x
            + self.lateral_axis * local_pt.y
            + self.nozzle_axis * local_pt.z
    }
}

/// A single `(X, Z)` vertex in a tool's revolved clearance profile, expressed in the
/// nozzle's local frame:
/// - `x_radius_mm`: radial distance from the nozzle centerline ($\ge 0$ mm).
/// - `z_height_mm`: axial distance above the nozzle tip along `nozzle_axis` ($\ge 0$ mm).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClearancePointXZ {
    pub x_radius_mm: f32,
    pub z_height_mm: f32,
}

impl ClearancePointXZ {
    pub const fn new(x_radius_mm: f32, z_height_mm: f32) -> Self {
        Self {
            x_radius_mm,
            z_height_mm,
        }
    }
}

/// Single calibrated `(flow_mm3s, pa_s)` knot on a multi-point Pressure Advance curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaFlowPoint {
    pub flow_mm3s: f32,
    pub pa_s: f32,
}

impl PaFlowPoint {
    pub const fn new(flow_mm3s: f32, pa_s: f32) -> Self {
        Self { flow_mm3s, pa_s }
    }
}

/// Filters finite points, clamps ranges, sorts ascending by `flow_mm3s`, and collapses
/// near-duplicate flow knots (`< 0.05 mm³/s` apart, keeping the later value).
pub fn sanitize_pa_flow_table(table: &mut Vec<PaFlowPoint>) {
    table.retain(|p| p.flow_mm3s.is_finite() && p.pa_s.is_finite());
    for p in table.iter_mut() {
        p.flow_mm3s = p.flow_mm3s.clamp(0.2, 120.0);
        p.pa_s = p.pa_s.clamp(0.0, 0.5);
    }
    table.sort_by(|a, b| a.flow_mm3s.total_cmp(&b.flow_mm3s));
    let mut deduped: Vec<PaFlowPoint> = Vec::with_capacity(table.len());
    for p in table.drain(..) {
        if let Some(last) = deduped.last_mut() {
            if (p.flow_mm3s - last.flow_mm3s).abs() < 0.05 {
                *last = p;
                continue;
            }
        }
        deduped.push(p);
    }
    *table = deduped;
}

/// Geometry representation mode for a tool's collision clearance envelope in the local nozzle frame
/// $(\hat{\mathbf{x}}_{\text{nozzle}}, \hat{\mathbf{y}}_{\text{nozzle}}, \hat{\mathbf{z}}_{\text{nozzle}})$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ClearanceProfileMode {
    /// Multi-point piecewise-linear `(X_radius, Z_height)` profile revolved around `nozzle_axis`.
    #[default]
    PiecewiseXZ,
    /// Single straight-sided parametric circular cone defined by tip radius, cone half-angle from
    /// `nozzle_axis`, and axial height.
    ParametricCone,
    /// 4-sided rectangular / pyramidal rectilinear cone in the local nozzle frame with independent
    /// X (`travel_axis`) and Y (`lateral_axis`) tip half-widths and cone half-angles around `nozzle_axis`.
    RectilinearCone,
}

impl ClearanceProfileMode {
    pub const ALL: [Self; 3] = [
        Self::PiecewiseXZ,
        Self::ParametricCone,
        Self::RectilinearCone,
    ];

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::PiecewiseXZ => 0,
            Self::ParametricCone => 1,
            Self::RectilinearCone => 2,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ParametricCone,
            2 => Self::RectilinearCone,
            _ => Self::PiecewiseXZ,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::PiecewiseXZ => "Piecewise XZ",
            Self::ParametricCone => "Circular Cone",
            Self::RectilinearCone => "Rectilinear Cone (XY)",
        }
    }
}

/// Properties, rotational axis capabilities, and local-frame clearance envelope for one machine extrusion tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolConfig {
    pub id: u32,
    pub name: String,
    /// Orifice diameter of the nozzle in millimeters (mm).
    pub nozzle_diameter_mm: f32,
    /// Target extrusion temperature in degrees Celsius (°C).
    pub temperature_celsius: f32,
    /// Material type assigned to this tool (e.g. `"PLA"`, `"PETG"`, `"ABS"`, `"ASA"`, `"TPU"`).
    pub filament_type: String,
    /// Assigned filament preset name for this tool (e.g. `"Generic PLA"`, `"Generic PETG"`).
    pub filament_preset_name: String,
    /// Actual filament colour in standard `#RRGGBB` / `#RRGGBBAA` hex encoding (e.g. `"#0086D6"`).
    pub filament_color_hex: String,
    /// Actual filament colour in sRGBA `[r, g, b, a]` (`0.0..=1.0`).
    pub filament_color_srgba: [f32; 4],
    /// Optional explicit Kubelka-Munk filament Transmission Distance (`TD` in mm, HueForge convention).
    /// When `None`, Manifold2 estimates a researched material- & colour-aware default TD via
    /// [`crate::color_optics::estimate_default_td_mm`].
    pub transmission_distance_mm: Option<f32>,
    /// Density of the filament loaded in this tool (`g/cm³`).
    pub filament_density_g_cm3: f32,
    /// Extrusion flow multiplier for the filament loaded in this tool (`1.0` = 100%).
    pub extrusion_multiplier: f32,
    /// Steady-state part cooling fan duty cycle (`0..=100%`) for the filament loaded in this tool.
    pub fan_speed_percent: f32,
    /// Minimum dynamic part cooling fan duty cycle (`0..=100%`) for this tool's filament.
    pub min_fan_speed_percent: f32,
    /// Maximum dynamic part cooling fan duty cycle (`0..=100%`) for this tool's filament.
    pub max_fan_speed_percent: f32,
    /// Bridge cooling fan duty cycle (`0..=100%`) for this tool's filament.
    pub bridge_fan_speed_percent: f32,
    /// Wave Overhang cooling fan duty cycle (`0..=100%`) for this tool's filament.
    pub wave_overhang_fan_speed_percent: f32,
    /// Low-flow Pressure Advance time constant `pa_low_flow_s` (s) for this tool's filament.
    pub pa_low_flow_s: f32,
    /// High-flow Pressure Advance time constant `pa_high_flow_s` (s) for this tool's filament.
    pub pa_high_flow_s: f32,
    /// When `true` (and `pa_flow_table.len() >= 2`), evaluate PA via piecewise-linear interpolation
    /// over `pa_flow_table` instead of the 2-point power-law fit.
    #[serde(default)]
    pub use_pa_flow_table: bool,
    /// Optional multi-point `(flow_mm3s, pa_s)` calibration table for this tool's filament.
    #[serde(default)]
    pub pa_flow_table: Vec<PaFlowPoint>,
    /// Low-flow viscoelastic die swell ratio (`>= 1.0`) for this tool's filament.
    pub swell_low: f32,
    /// High-flow viscoelastic die swell ratio (`>= 1.0`) for this tool's filament.
    pub swell_high: f32,
    /// Whether this tool has rotational axes capable of orienting the nozzle away from the bed normal.
    pub has_rotational_axes: bool,
    /// Maximum allowable angle (in degrees) between the tool axis (`nozzle_axis`) and the bed normal (`+Z_bed`).
    pub max_angle_from_bed_normal_deg: f32,
    /// Clearance envelope geometry mode (`PiecewiseXZ`, `ParametricCone`, or `RectilinearCone`).
    pub clearance_mode: ClearanceProfileMode,
    /// Piecewise-linear clearance profile in the nozzle frame `(radius_x_mm, height_z_mm)`,
    /// ordered by ascending `z_height_mm` from the nozzle tip (`z = 0`).
    pub clearance_profile_xz: Vec<ClearancePointXZ>,
    /// Parametric circular cone tip flat radius at `z = 0` in the local nozzle frame (mm).
    pub cone_tip_radius_mm: f32,
    /// Parametric circular cone half-angle measured from `nozzle_axis` ($\hat{\mathbf{z}}_{\text{nozzle}}$) in degrees.
    pub cone_half_angle_deg: f32,
    /// Parametric circular cone axial height along `nozzle_axis` (mm).
    pub cone_height_mm: f32,
    /// Rectilinear pyramid cone tip half-width along `travel_axis` ($\hat{\mathbf{x}}_{\text{nozzle}}$) at `z = 0` (mm).
    pub rect_tip_half_width_x_mm: f32,
    /// Rectilinear pyramid cone tip half-width along `lateral_axis` ($\hat{\mathbf{y}}_{\text{nozzle}}$) at `z = 0` (mm).
    pub rect_tip_half_width_y_mm: f32,
    /// Rectilinear pyramid cone half-angle in the local $XZ$ plane measured from `nozzle_axis` (deg).
    pub rect_half_angle_x_deg: f32,
    /// Rectilinear pyramid cone half-angle in the local $YZ$ plane measured from `nozzle_axis` (deg).
    pub rect_half_angle_y_deg: f32,
    /// Rectilinear pyramid cone axial height along `nozzle_axis` (mm).
    pub rect_height_mm: f32,
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self::standard_tool(0, "T0 - 0.4mm Standard", 0.40, 215.0)
    }
}

impl ToolConfig {
    /// Applies standard material defaults (temperature, density, cooling fan schedule, and PA)
    /// for a known filament type name (`"PLA"`, `"PLA+"`, `"PETG"`, `"ABS"`, `"ASA"`, `"TPU"`, `"PVA"`, `"BVOH"`, `"PA"`, `"PA-CF"`, `"PC"`).
    pub fn apply_filament_type_defaults(&mut self, filament_type: &str) {
        let trimmed = filament_type.trim();
        if !trimmed.is_empty() {
            self.filament_type = trimmed.to_string();
        }
        let upper = self.filament_type.to_ascii_uppercase();
        if upper.contains("PETG") {
            self.filament_preset_name = "Generic PETG".to_string();
            self.temperature_celsius = 240.0;
            self.filament_density_g_cm3 = 1.27;
            self.fan_speed_percent = 40.0;
            self.min_fan_speed_percent = 20.0;
            self.max_fan_speed_percent = 80.0;
            self.bridge_fan_speed_percent = 80.0;
            self.wave_overhang_fan_speed_percent = 70.0;
            self.pa_low_flow_s = 0.055;
            self.pa_high_flow_s = 0.032;
        } else if upper.contains("ASA") {
            self.filament_preset_name = "Generic ASA".to_string();
            self.temperature_celsius = 260.0;
            self.filament_density_g_cm3 = 1.07;
            self.fan_speed_percent = 20.0;
            self.min_fan_speed_percent = 10.0;
            self.max_fan_speed_percent = 50.0;
            self.bridge_fan_speed_percent = 50.0;
            self.wave_overhang_fan_speed_percent = 45.0;
            self.pa_low_flow_s = 0.038;
            self.pa_high_flow_s = 0.022;
        } else if upper.contains("ABS") {
            self.filament_preset_name = "Generic ABS".to_string();
            self.temperature_celsius = 255.0;
            self.filament_density_g_cm3 = 1.04;
            self.fan_speed_percent = 20.0;
            self.min_fan_speed_percent = 10.0;
            self.max_fan_speed_percent = 50.0;
            self.bridge_fan_speed_percent = 50.0;
            self.wave_overhang_fan_speed_percent = 45.0;
            self.pa_low_flow_s = 0.038;
            self.pa_high_flow_s = 0.022;
        } else if upper.contains("TPU") || upper.contains("FLEX") || upper.contains("TPE") {
            self.filament_preset_name = "TPU 95A".to_string();
            self.temperature_celsius = 225.0;
            self.filament_density_g_cm3 = 1.21;
            self.fan_speed_percent = 50.0;
            self.min_fan_speed_percent = 25.0;
            self.max_fan_speed_percent = 70.0;
            self.bridge_fan_speed_percent = 75.0;
            self.wave_overhang_fan_speed_percent = 65.0;
            self.pa_low_flow_s = 0.120;
            self.pa_high_flow_s = 0.085;
        } else if upper.contains("PVA") || upper.contains("BVOH") {
            self.filament_preset_name = format!("Soluble {}", self.filament_type);
            self.temperature_celsius = 205.0;
            self.filament_density_g_cm3 = 1.23;
            self.fan_speed_percent = 80.0;
            self.min_fan_speed_percent = 30.0;
            self.max_fan_speed_percent = 100.0;
            self.bridge_fan_speed_percent = 100.0;
            self.wave_overhang_fan_speed_percent = 90.0;
            self.pa_low_flow_s = 0.050;
            self.pa_high_flow_s = 0.030;
        } else if upper.contains("PA") || upper.contains("NYLON") {
            self.filament_preset_name = format!("Generic {}", self.filament_type);
            self.temperature_celsius = 275.0;
            self.filament_density_g_cm3 = 1.14;
            self.fan_speed_percent = 15.0;
            self.min_fan_speed_percent = 0.0;
            self.max_fan_speed_percent = 35.0;
            self.bridge_fan_speed_percent = 45.0;
            self.wave_overhang_fan_speed_percent = 40.0;
            self.pa_low_flow_s = 0.040;
            self.pa_high_flow_s = 0.024;
        } else if upper.contains("PC") {
            self.filament_preset_name = "Generic PC".to_string();
            self.temperature_celsius = 280.0;
            self.filament_density_g_cm3 = 1.20;
            self.fan_speed_percent = 15.0;
            self.min_fan_speed_percent = 0.0;
            self.max_fan_speed_percent = 40.0;
            self.bridge_fan_speed_percent = 50.0;
            self.wave_overhang_fan_speed_percent = 45.0;
            self.pa_low_flow_s = 0.038;
            self.pa_high_flow_s = 0.022;
        } else if upper.contains("PLA+") {
            self.filament_preset_name = "High-Flow PLA+".to_string();
            self.temperature_celsius = 225.0;
            self.filament_density_g_cm3 = 1.24;
            self.fan_speed_percent = 100.0;
            self.min_fan_speed_percent = 20.0;
            self.max_fan_speed_percent = 100.0;
            self.bridge_fan_speed_percent = 100.0;
            self.wave_overhang_fan_speed_percent = 100.0;
            self.pa_low_flow_s = 0.036;
            self.pa_high_flow_s = 0.020;
        } else {
            self.filament_preset_name = "Generic PLA".to_string();
            self.temperature_celsius = 215.0;
            self.filament_density_g_cm3 = 1.24;
            self.fan_speed_percent = 100.0;
            self.min_fan_speed_percent = 20.0;
            self.max_fan_speed_percent = 100.0;
            self.bridge_fan_speed_percent = 100.0;
            self.wave_overhang_fan_speed_percent = 100.0;
            self.pa_low_flow_s = 0.042;
            self.pa_high_flow_s = 0.024;
        }
    }

    /// Returns `true` if this tool has explicitly configured filament settings that differ from
    /// the factory default `GcodeProcessConfig::default()`.
    pub fn has_custom_filament_config(&self) -> bool {
        let def = GcodeProcessConfig::default();
        !self.filament_type.eq_ignore_ascii_case(&def.filament_type)
            || !(self.filament_preset_name.is_empty()
                || self.filament_preset_name == "Generic PLA")
            || (self.filament_density_g_cm3 - def.filament_density_g_cm3).abs() > 1.0e-4
            || (self.extrusion_multiplier - def.extrusion_multiplier).abs() > 1.0e-4
            || (self.fan_speed_percent - def.fan_speed_percent).abs() > 1.0e-4
            || (self.min_fan_speed_percent - def.min_fan_speed_percent).abs() > 1.0e-4
            || (self.max_fan_speed_percent - def.max_fan_speed_percent).abs() > 1.0e-4
            || (self.bridge_fan_speed_percent - def.bridge_fan_speed_percent).abs() > 1.0e-4
            || (self.wave_overhang_fan_speed_percent - def.wave_overhang_fan_speed_percent).abs()
                > 1.0e-4
            || (self.pa_low_flow_s - def.pa_low_flow_s).abs() > 1.0e-5
            || (self.pa_high_flow_s - def.pa_high_flow_s).abs() > 1.0e-5
            || self.use_pa_flow_table
            || !self.pa_flow_table.is_empty()
            || (self.swell_low - def.swell_low).abs() > 1.0e-4
            || (self.swell_high - def.swell_high).abs() > 1.0e-4
    }

    /// Returns a copy of `base_gcfg` overlaid with this tool's assigned filament material properties
    /// (filament type, density, flow multiplier, cooling fan schedule, PA, and die swell).
    pub fn effective_gcode_config(&self, base_gcfg: &GcodeProcessConfig) -> GcodeProcessConfig {
        let mut cfg = base_gcfg.clone();
        if !self.filament_type.trim().is_empty() {
            cfg.filament_type = self.filament_type.clone();
        }
        if self.filament_density_g_cm3.is_finite() && self.filament_density_g_cm3 > 0.1 {
            cfg.filament_density_g_cm3 = self.filament_density_g_cm3;
        }
        if self.extrusion_multiplier.is_finite() && self.extrusion_multiplier > 0.1 {
            cfg.extrusion_multiplier = self.extrusion_multiplier;
        }
        cfg.fan_speed_percent = self.fan_speed_percent.clamp(0.0, 100.0);
        cfg.min_fan_speed_percent = self.min_fan_speed_percent.clamp(0.0, 100.0);
        cfg.max_fan_speed_percent = self
            .max_fan_speed_percent
            .clamp(cfg.min_fan_speed_percent, 100.0);
        cfg.bridge_fan_speed_percent = self.bridge_fan_speed_percent.clamp(0.0, 100.0);
        cfg.wave_overhang_fan_speed_percent =
            self.wave_overhang_fan_speed_percent.clamp(0.0, 100.0);
        if self.pa_low_flow_s.is_finite() && self.pa_low_flow_s >= 0.0 {
            cfg.pa_low_flow_s = self.pa_low_flow_s;
        }
        if self.pa_high_flow_s.is_finite() && self.pa_high_flow_s >= 0.0 {
            cfg.pa_high_flow_s = self.pa_high_flow_s;
        }
        cfg.use_pa_flow_table = self.use_pa_flow_table;
        if !self.pa_flow_table.is_empty() {
            cfg.pa_flow_table = self.pa_flow_table.clone();
        }
        if self.swell_low.is_finite() && self.swell_low >= 1.0 {
            cfg.swell_low = self.swell_low;
        }
        if self.swell_high.is_finite() && self.swell_high >= 1.0 {
            cfg.swell_high = self.swell_high;
        }
        cfg
    }

    /// Creates a standard extrusion tool with a default multi-segment XZ clearance profile
    /// modeling the nozzle tip flat, brass cone, heater block, and toolhead shroud.
    pub fn standard_tool(
        id: u32,
        name: impl Into<String>,
        nozzle_diameter_mm: f32,
        temperature_celsius: f32,
    ) -> Self {
        let tip_outer_r = (nozzle_diameter_mm * 1.25).max(0.4);
        let (default_hex, default_srgba) = match id {
            0 => ("#2298FA", [0.133, 0.596, 0.980, 1.0]),
            1 => ("#F87028", [0.973, 0.439, 0.157, 1.0]),
            _ => DEFAULT_FILAMENT_SLOT_PALETTE[(id as usize) % DEFAULT_FILAMENT_SLOT_PALETTE.len()],
        };
        Self {
            id,
            name: name.into(),
            nozzle_diameter_mm,
            temperature_celsius,
            filament_type: "PLA".to_string(),
            filament_preset_name: "Generic PLA".to_string(),
            filament_color_hex: default_hex.to_string(),
            filament_color_srgba: default_srgba,
            transmission_distance_mm: None,
            filament_density_g_cm3: 1.24,
            extrusion_multiplier: 1.0,
            fan_speed_percent: 100.0,
            min_fan_speed_percent: 20.0,
            max_fan_speed_percent: 100.0,
            bridge_fan_speed_percent: 100.0,
            wave_overhang_fan_speed_percent: 100.0,
            pa_low_flow_s: 0.042,
            pa_high_flow_s: 0.024,
            use_pa_flow_table: false,
            pa_flow_table: Vec::new(),
            swell_low: 1.03,
            swell_high: 1.10,
            has_rotational_axes: true,
            max_angle_from_bed_normal_deg: 45.0,
            clearance_mode: ClearanceProfileMode::PiecewiseXZ,
            clearance_profile_xz: vec![
                ClearancePointXZ::new(tip_outer_r, 0.0),
                ClearancePointXZ::new(2.5, 2.0),
                ClearancePointXZ::new(9.0, 6.0),
                ClearancePointXZ::new(22.0, 18.0),
                ClearancePointXZ::new(28.0, 45.0),
            ],
            cone_tip_radius_mm: tip_outer_r,
            cone_half_angle_deg: 35.0,
            cone_height_mm: 45.0,
            rect_tip_half_width_x_mm: tip_outer_r,
            rect_tip_half_width_y_mm: tip_outer_r,
            rect_half_angle_x_deg: 35.0,
            rect_half_angle_y_deg: 25.0,
            rect_height_mm: 45.0,
        }
    }

    /// Evaluates the local-frame `(half_width_x_mm, half_width_y_mm)` clearance at height `z_mm`
    /// above the nozzle tip along `nozzle_axis`.
    pub fn clearance_half_widths_xy_at_z(&self, z_mm: f32) -> Option<(f32, f32)> {
        if z_mm < 0.0 {
            return None;
        }
        match self.clearance_mode {
            ClearanceProfileMode::PiecewiseXZ => {
                let r = self.piecewise_radius_at_z(z_mm)?;
                Some((r, r))
            }
            ClearanceProfileMode::ParametricCone => {
                let z_clamped = z_mm.min(self.cone_height_mm.max(1.0));
                let r0 = self
                    .cone_tip_radius_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let tan_theta = self
                    .cone_half_angle_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan();
                let r = r0 + z_clamped * tan_theta;
                Some((r, r))
            }
            ClearanceProfileMode::RectilinearCone => {
                let z_clamped = z_mm.min(self.rect_height_mm.max(1.0));
                let wx0 = self
                    .rect_tip_half_width_x_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let wy0 = self
                    .rect_tip_half_width_y_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let tan_x = self
                    .rect_half_angle_x_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan();
                let tan_y = self
                    .rect_half_angle_y_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan();
                Some((wx0 + z_clamped * tan_x, wy0 + z_clamped * tan_y))
            }
        }
    }

    fn piecewise_radius_at_z(&self, z_mm: f32) -> Option<f32> {
        if self.clearance_profile_xz.is_empty() || z_mm < 0.0 {
            return None;
        }
        let first = self.clearance_profile_xz[0];
        if z_mm <= first.z_height_mm {
            return Some(first.x_radius_mm);
        }
        for pair in self.clearance_profile_xz.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if z_mm >= a.z_height_mm && z_mm <= b.z_height_mm {
                let dz = b.z_height_mm - a.z_height_mm;
                if dz.abs() < 1.0e-6 {
                    return Some(a.x_radius_mm.max(b.x_radius_mm));
                }
                let t = (z_mm - a.z_height_mm) / dz;
                return Some(a.x_radius_mm + t * (b.x_radius_mm - a.x_radius_mm));
            }
        }
        self.clearance_profile_xz.last().map(|p| p.x_radius_mm)
    }

    /// Evaluates the conservative radial clearance (mm) at a given height `z_mm` above the nozzle tip
    /// in the nozzle's local frame.
    pub fn clearance_radius_at_z(&self, z_mm: f32) -> Option<f32> {
        self.clearance_half_widths_xy_at_z(z_mm)
            .map(|(wx, wy)| wx.max(wy))
    }

    /// Inverse clearance profile query in the local nozzle frame: given a radial distance
    /// `radial_dist_mm` ($\ge 0$) perpendicular to `nozzle_axis`, returns the maximum allowable
    /// obstacle height $Z_{\text{clear}}(r) \ge 0$ above the nozzle tip before colliding with
    /// the nozzle tip flat, brass cone, or toolhead shroud.
    pub fn max_allowed_obstacle_z_at_radius(&self, radial_dist_mm: f32) -> f32 {
        let r = radial_dist_mm.max(0.0);
        match self.clearance_mode {
            ClearanceProfileMode::PiecewiseXZ => {
                if self.clearance_profile_xz.is_empty() {
                    return r;
                }
                let first = self.clearance_profile_xz[0];
                if r <= first.x_radius_mm {
                    return 0.0;
                }
                for pair in self.clearance_profile_xz.windows(2) {
                    let a = pair[0];
                    let b = pair[1];
                    if r >= a.x_radius_mm && r <= b.x_radius_mm {
                        let dr = b.x_radius_mm - a.x_radius_mm;
                        if dr.abs() < 1.0e-6 {
                            return a.z_height_mm.min(b.z_height_mm);
                        }
                        let t = ((r - a.x_radius_mm) / dr).clamp(0.0, 1.0);
                        return (a.z_height_mm + t * (b.z_height_mm - a.z_height_mm)).max(0.0);
                    }
                }
                if let Some(last) = self.clearance_profile_xz.last() {
                    if self.clearance_profile_xz.len() >= 2 {
                        let prev = self.clearance_profile_xz[self.clearance_profile_xz.len() - 2];
                        let dr = (last.x_radius_mm - prev.x_radius_mm).max(1.0e-3);
                        let dz = (last.z_height_mm - prev.z_height_mm).max(0.0);
                        return (last.z_height_mm + (r - last.x_radius_mm).max(0.0) * (dz / dr))
                            .max(0.0);
                    }
                    return last.z_height_mm.max(0.0);
                }
                r
            }
            ClearanceProfileMode::ParametricCone => {
                let r0 = self
                    .cone_tip_radius_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                if r <= r0 {
                    return 0.0;
                }
                let tan_theta = self
                    .cone_half_angle_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan()
                    .max(1.0e-3);
                (r - r0) / tan_theta
            }
            ClearanceProfileMode::RectilinearCone => {
                let r0 = self
                    .rect_tip_half_width_x_mm
                    .max(self.rect_tip_half_width_y_mm)
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                if r <= r0 {
                    return 0.0;
                }
                let tan_x = self
                    .rect_half_angle_x_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan();
                let tan_y = self
                    .rect_half_angle_y_deg
                    .clamp(5.0, 80.0)
                    .to_radians()
                    .tan();
                let tan_max = tan_x.max(tan_y).max(1.0e-3);
                (r - r0) / tan_max
            }
        }
    }

    /// Returns the maximum allowable layer slope angles `(alpha_max_x_deg, alpha_max_y_deg)`
    /// relative to the plane perpendicular to `nozzle_axis` along local X (`travel_axis`) and Y (`lateral_axis`).
    pub fn max_layer_slope_xy_deg(&self) -> (f32, f32) {
        match self.clearance_mode {
            ClearanceProfileMode::PiecewiseXZ => {
                if self.clearance_profile_xz.is_empty() {
                    return (45.0, 45.0);
                }
                let mut r0 = (0.5 * self.nozzle_diameter_mm).max(0.2);
                for pt in &self.clearance_profile_xz {
                    if pt.z_height_mm <= 1.0e-3 {
                        r0 = r0.max(pt.x_radius_mm);
                    }
                }
                let mut min_tan = 75.0_f32.to_radians().tan();
                let mut found = false;
                for pt in &self.clearance_profile_xz {
                    if pt.z_height_mm > 0.05 {
                        found = true;
                        let dr = (pt.x_radius_mm - r0).max(0.05);
                        min_tan = min_tan.min(pt.z_height_mm / dr);
                    }
                }
                let alpha = if found {
                    min_tan.atan().to_degrees().clamp(8.0, 75.0)
                } else {
                    45.0
                };
                (alpha, alpha)
            }
            ClearanceProfileMode::ParametricCone => {
                let alpha = (90.0 - self.cone_half_angle_deg.clamp(5.0, 80.0)).clamp(8.0, 75.0);
                (alpha, alpha)
            }
            ClearanceProfileMode::RectilinearCone => {
                let alpha_x =
                    (90.0 - self.rect_half_angle_x_deg.clamp(5.0, 80.0)).clamp(8.0, 75.0);
                let alpha_y =
                    (90.0 - self.rect_half_angle_y_deg.clamp(5.0, 80.0)).clamp(8.0, 75.0);
                (alpha_x, alpha_y)
            }
        }
    }

    /// Returns the minimum nozzle-tip height above the bed plane (mm) required so that none
    /// of the clearance profile stages intersect the bed when tilted by `tilt_angle_rad`
    /// from the bed normal. Mirrors `computeBedSafeTiltRad` in `eikonal_solver.cpp` by
    /// skipping the `z = 0` tip orifice flat.
    pub fn min_bed_clearance_height_mm(&self, tilt_angle_rad: f32) -> f32 {
        let gamma = tilt_angle_rad.clamp(0.0, std::f32::consts::FRAC_PI_2);
        if gamma <= 1.0e-5 {
            return 0.0;
        }
        let (sin_g, cos_g) = gamma.sin_cos();
        let stage_drop = |r: f32, z: f32| -> f32 {
            if r <= 1.0e-4 || z <= 1.0e-3 {
                return 0.0;
            }
            (r * sin_g - z * cos_g).max(0.0)
        };
        match self.clearance_mode {
            ClearanceProfileMode::ParametricCone => {
                let z_top = self.cone_height_mm.max(1.0);
                let r0 = self
                    .cone_tip_radius_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let theta = self.cone_half_angle_deg.clamp(5.0, 80.0).to_radians();
                let r_top = r0 + z_top * theta.tan();
                stage_drop(r_top, z_top)
            }
            ClearanceProfileMode::RectilinearCone => {
                let z_top = self.rect_height_mm.max(1.0);
                let wx0 = self
                    .rect_tip_half_width_x_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let wy0 = self
                    .rect_tip_half_width_y_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let theta_x = self.rect_half_angle_x_deg.clamp(5.0, 80.0).to_radians();
                let theta_y = self.rect_half_angle_y_deg.clamp(5.0, 80.0).to_radians();
                let wx_top = wx0 + z_top * theta_x.tan();
                let wy_top = wy0 + z_top * theta_y.tan();
                stage_drop(wx_top.max(wy_top), z_top)
            }
            ClearanceProfileMode::PiecewiseXZ => self
                .clearance_profile_xz
                .iter()
                .fold(0.0_f32, |acc, pt| {
                    acc.max(stage_drop(pt.x_radius_mm.max(0.0), pt.z_height_mm.max(0.0)))
                }),
        }
    }

    /// Computes the maximum tilt angle (radians) from the bed normal at height `h_bed_mm`
    /// above the bed so that none of the clearance profile stages `(r_m, z_m)` intersect
    /// the bed: `h_bed_mm + z_m * cos(gamma) - r_m * sin(gamma) >= 0`.
    /// Exact Rust mirror of `computeBedSafeTiltRad` in `backend/src/eikonal_solver.cpp`.
    pub fn max_bed_safe_tilt_rad(&self, h_bed_mm: f32, user_max_angle_rad: f32) -> f32 {
        let mut safe_max = user_max_angle_rad.clamp(0.0, 85.0_f32.to_radians());
        if safe_max <= 1.0e-5 {
            return safe_max;
        }
        let h = h_bed_mm.max(0.0);
        let mut clamp_stage = |r: f32, z: f32| {
            if r <= 1.0e-4 || z <= 1.0e-3 {
                return;
            }
            let hypot_rz = r.hypot(z);
            let phi = z.atan2(r);
            let ratio = (h / hypot_rz.max(1.0e-5)).clamp(0.0, 1.0);
            let limit_rad = phi + ratio.asin();
            safe_max = safe_max.min(limit_rad);
        };
        match self.clearance_mode {
            ClearanceProfileMode::ParametricCone => {
                let z_top = self.cone_height_mm.max(1.0);
                let r0 = self
                    .cone_tip_radius_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let theta = self.cone_half_angle_deg.clamp(5.0, 80.0).to_radians();
                let r_top = r0 + z_top * theta.tan();
                clamp_stage(r_top, z_top);
            }
            ClearanceProfileMode::RectilinearCone => {
                let z_top = self.rect_height_mm.max(1.0);
                let wx0 = self
                    .rect_tip_half_width_x_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let wy0 = self
                    .rect_tip_half_width_y_mm
                    .max(0.5 * self.nozzle_diameter_mm)
                    .max(0.2);
                let theta_x = self.rect_half_angle_x_deg.clamp(5.0, 80.0).to_radians();
                let theta_y = self.rect_half_angle_y_deg.clamp(5.0, 80.0).to_radians();
                let wx_top = wx0 + z_top * theta_x.tan();
                let wy_top = wy0 + z_top * theta_y.tan();
                clamp_stage(wx_top.max(wy_top), z_top);
            }
            ClearanceProfileMode::PiecewiseXZ => {
                for pt in &self.clearance_profile_xz {
                    clamp_stage(pt.x_radius_mm.max(0.0), pt.z_height_mm.max(0.0));
                }
            }
        }
        safe_max.max(0.0)
    }

    /// Converts this `ToolConfig` into the C++/Rust FFI `ToolSpec` struct.
    pub fn to_ffi_tool_spec(&self) -> crate::bridge::ffi::ToolSpec {
        crate::bridge::ffi::ToolSpec {
            id: self.id,
            name: self.name.clone(),
            nozzle_diameter_mm: self.nozzle_diameter_mm,
            temperature_celsius: self.temperature_celsius,
            has_rotational_axes: self.has_rotational_axes,
            max_angle_from_bed_normal_deg: self.max_angle_from_bed_normal_deg,
            clearance_mode: self.clearance_mode.as_u8(),
            clearance_profile_xz: self
                .clearance_profile_xz
                .iter()
                .map(|p| crate::bridge::ffi::ClearanceXZ {
                    x_radius_mm: p.x_radius_mm,
                    z_height_mm: p.z_height_mm,
                })
                .collect(),
            cone_tip_radius_mm: self.cone_tip_radius_mm,
            cone_half_angle_deg: self.cone_half_angle_deg,
            cone_height_mm: self.cone_height_mm,
            rect_tip_half_width_x_mm: self.rect_tip_half_width_x_mm,
            rect_tip_half_width_y_mm: self.rect_tip_half_width_y_mm,
            rect_half_angle_x_deg: self.rect_half_angle_x_deg,
            rect_half_angle_y_deg: self.rect_half_angle_y_deg,
            rect_height_mm: self.rect_height_mm,
        }
    }

    /// Returns this tool's effective Kubelka-Munk filament Transmission Distance (`TD` in mm),
    /// using the explicit override if configured or [`crate::color_optics::estimate_default_td_mm`].
    pub fn effective_transmission_distance_mm(&self) -> f32 {
        match self.transmission_distance_mm {
            Some(td) if td.is_finite() => td.clamp(0.05, 50.0),
            _ => crate::color_optics::estimate_default_td_mm(
                &self.filament_type,
                [
                    self.filament_color_srgba[0],
                    self.filament_color_srgba[1],
                    self.filament_color_srgba[2],
                ],
            ),
        }
    }

    /// Sets `filament_color_srgba` and updates `filament_color_hex` accordingly.
    pub fn set_color_from_srgba(&mut self, srgba: [f32; 4]) {
        let clamped = [
            srgba[0].clamp(0.0, 1.0),
            srgba[1].clamp(0.0, 1.0),
            srgba[2].clamp(0.0, 1.0),
            srgba[3].clamp(0.0, 1.0),
        ];
        self.filament_color_srgba = clamped;
        self.filament_color_hex = crate::color_optics::srgba_to_hex(clamped);
    }

    /// Parses any standard colour encoding (`#RGB`, `#RRGGBB`, `#RRGGBBAA`, `rgb(...)`, `rgba(...)`,
    /// or CSS colour name) and updates both `filament_color_srgba` and `filament_color_hex`.
    pub fn set_color_from_encoding(&mut self, input: &str) -> bool {
        if let Some(srgba) = crate::color_optics::parse_color_encoding_srgba(input) {
            self.set_color_from_srgba(srgba);
            true
        } else {
            false
        }
    }

    /// Builds a [`crate::color_optics::ToolOpticalInput`] descriptor for optical colour mixing.
    pub fn to_optical_input(&self, tool_index: usize) -> crate::color_optics::ToolOpticalInput {
        crate::color_optics::ToolOpticalInput {
            tool_index,
            color_srgb: [
                self.filament_color_srgba[0],
                self.filament_color_srgba[1],
                self.filament_color_srgba[2],
            ],
            td_mm: self.effective_transmission_distance_mm(),
        }
    }
}

/// Non-constant layer thickness specification for conformal / non-planar slicing,
/// represented as `(target_mm, min_mm, max_mm, first_layer_mm, top_layer_mm)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerHeightConfig {
    /// Nominal target layer thickness (mm).
    pub target_mm: f32,
    /// Minimum allowable layer thickness in compressed/high-curvature zones (mm).
    pub min_mm: f32,
    /// Maximum allowable layer thickness in expanded conformal zones (mm).
    pub max_mm: f32,
    /// Dedicated first-layer thickness for the initial isosurface off the bed (mm).
    pub first_layer_mm: f32,
    /// Dedicated top-layer thickness setting the final isosurface in each branch (mm).
    pub top_layer_mm: f32,
}

impl Default for LayerHeightConfig {
    fn default() -> Self {
        Self {
            target_mm: 0.20,
            min_mm: 0.08,
            max_mm: 0.32,
            first_layer_mm: 0.20,
            top_layer_mm: 0.20,
        }
    }
}

impl LayerHeightConfig {
    /// Ensures `0.01 <= min_mm <= target_mm <= max_mm` and positive `first_layer_mm`/`top_layer_mm`.
    pub fn sanitize(&mut self) {
        self.min_mm = self.min_mm.max(0.01);
        if self.max_mm < self.min_mm {
            self.max_mm = self.min_mm;
        }
        self.target_mm = self.target_mm.clamp(self.min_mm, self.max_mm);
        self.first_layer_mm = self.first_layer_mm.clamp(0.01, self.max_mm.max(1.0));
        self.top_layer_mm = self.top_layer_mm.clamp(0.01, self.max_mm.max(1.0));
    }
}

/// Shape of the 3D printer build plate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BedShape {
    Rectangular,
    Circular,
}

/// Configuration for the printer build volume and bed dimensions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrintBedConfig {
    pub shape: BedShape,
    /// Bed width along X axis (mm), or diameter if Circular.
    pub width_x: f32,
    /// Bed depth along Y axis (mm).
    pub depth_y: f32,
    /// Maximum printable Z height (mm).
    pub height_z: f32,
    /// Grid spacing for the viewport visualization (mm).
    pub grid_spacing: f32,
    /// Show the 3D build volume wireframe box.
    pub show_volume_box: bool,
}

impl Default for PrintBedConfig {
    fn default() -> Self {
        Self {
            shape: BedShape::Rectangular,
            width_x: 256.0,
            depth_y: 256.0,
            height_z: 256.0,
            grid_spacing: 20.0,
            show_volume_box: true,
        }
    }
}

/// Parameters controlling automatic part arrangement on the build plate.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ArrangementConfig {
    /// Minimum XY clearance between adjacent objects (mm).
    pub part_clearance_mm: f32,
    /// Minimum margin from the outer edge of the build plate (mm).
    pub bed_edge_margin_mm: f32,
    /// Allow nesting packer to rotate parts in 90-degree increments around the bed normal.
    pub allow_90_deg_rotations: bool,
    /// Angular step size (radians) when searching along the Archimedean spiral.
    pub spiral_angle_step_rad: f32,
    /// Radial pitch per revolution (mm) of the Archimedean spiral.
    pub spiral_radial_pitch_mm: f32,
}

impl Default for ArrangementConfig {
    fn default() -> Self {
        Self {
            part_clearance_mm: 4.0,
            bed_edge_margin_mm: 5.0,
            allow_90_deg_rotations: true,
            spiral_angle_step_rad: 0.20,
            spiral_radial_pitch_mm: 8.0,
        }
    }
}

/// Configurable variable extrusion line width `(target_mm, min_mm, max_mm)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LineWidthConfig {
    /// Nominal target extrusion line width (mm).
    pub target_mm: f32,
    /// Minimum allowable line width when compressing to fit narrow spaces (mm).
    pub min_mm: f32,
    /// Maximum allowable line width when expanding to fill residual gaps (mm).
    pub max_mm: f32,
}

impl Default for LineWidthConfig {
    fn default() -> Self {
        Self {
            target_mm: 0.40,
            min_mm: 0.28,
            max_mm: 0.56,
        }
    }
}

impl LineWidthConfig {
    pub const fn new(target_mm: f32, min_mm: f32, max_mm: f32) -> Self {
        Self {
            target_mm,
            min_mm,
            max_mm,
        }
    }

    /// Ensures `0.05 <= min_mm <= target_mm <= max_mm`.
    pub fn sanitize(&mut self) {
        self.min_mm = self.min_mm.max(0.05);
        if self.max_mm < self.min_mm {
            self.max_mm = self.min_mm;
        }
        self.target_mm = self.target_mm.clamp(self.min_mm, self.max_mm);
    }
}

/// Pattern used to generate solid infill inside the outer shell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolidInfillPattern {
    /// Monotonic directional flood fill across the remaining shell region.
    #[default]
    Monotonic,
    /// Continued inward SDF/geodesic insetting across the remaining shell region.
    Concentric,
}

impl SolidInfillPattern {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Monotonic => 0,
            Self::Concentric => 1,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Concentric,
            _ => Self::Monotonic,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Monotonic => "Monotonic (Flood Fill)",
            Self::Concentric => "Concentric (Continued Insetting)",
        }
    }
}

/// Brick-layer perimeter staggering mode used to interlock adjacent wall extrusions across layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrickLayerMode {
    /// Standard stacked walls (each perimeter loop sits directly atop the corresponding loop below).
    #[default]
    Standard,
    /// Running-bond lateral staggering: shifts inner wall centerlines by $+0.5 w_{\text{inner}}$ on odd
    /// layers (widening `InnerWall 1` to $1.5 w_{\text{inner}}$) so each extrusion straddles the seam
    /// between two extrusions on the previous layer.
    LateralSeamStagger,
    /// True brick-layer vertical interlocking: offsets odd-indexed inner walls ($j = 1, 3, \dots$)
    /// by $+0.5 h_{\text{layer}}$ along the local nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$,
    /// with half-height ($0.5 h$) starter and cap passes on the first and top layers.
    VerticalHalfLayer,
    /// Combines both running-bond lateral seam staggering and $+0.5 h_{\text{layer}}$ vertical
    /// half-layer interlocking.
    CombinedLateralAndVertical,
}

impl BrickLayerMode {
    pub const ALL: [Self; 4] = [
        Self::Standard,
        Self::LateralSeamStagger,
        Self::VerticalHalfLayer,
        Self::CombinedLateralAndVertical,
    ];

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Standard => 0,
            Self::LateralSeamStagger => 1,
            Self::VerticalHalfLayer => 2,
            Self::CombinedLateralAndVertical => 3,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::LateralSeamStagger,
            2 => Self::VerticalHalfLayer,
            3 => Self::CombinedLateralAndVertical,
            _ => Self::Standard,
        }
    }

    pub const fn has_lateral_stagger(self) -> bool {
        matches!(
            self,
            Self::LateralSeamStagger | Self::CombinedLateralAndVertical
        )
    }

    pub const fn has_vertical_interlock(self) -> bool {
        matches!(
            self,
            Self::VerticalHalfLayer | Self::CombinedLateralAndVertical
        )
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard (Aligned Walls)",
            Self::LateralSeamStagger => "Lateral Seam Stagger (Running Bond)",
            Self::VerticalHalfLayer => "Vertical Half-Layer Interlock (+0.5h)",
            Self::CombinedLateralAndVertical => "Combined Lateral + Vertical Brick",
        }
    }
}

/// Pattern used to generate sparse infill inside the interior core ($\phi_{\text{sdf}}(\mathbf{x}) < -T_{\text{shell}}$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SparseInfillPattern {
    /// Alternating-angle rectilinear scanlines with Union-Find island splitting & boustrophedon chaining.
    Monotonic,
    /// 3D isotropic space-diagonal truss (dual orthogonal ±45° scanlines with √2 phase drift).
    Cubic,
    /// Triply Periodic Minimal Surface (Gyroid: sin X cos Y + sin Y cos Z + sin Z cos X = 0).
    #[default]
    Gyroid,
    /// Triply Periodic Minimal Surface (Schwarz D / Diamond lattice).
    SchwarzD,
    /// Triply Periodic Minimal Surface (Schwarz P / Primitive lattice).
    SchwarzP,
    /// Iterative inward geodesic/SDF offset rings at spacing w / ρ.
    Concentric,
    /// Iterative inward geodesic/SDF offset rings at 1× line width (100% concentric perimeters).
    AllWalls,
}

impl SparseInfillPattern {
    pub const ALL: [Self; 7] = [
        Self::Monotonic,
        Self::Cubic,
        Self::Gyroid,
        Self::SchwarzD,
        Self::SchwarzP,
        Self::Concentric,
        Self::AllWalls,
    ];

    pub fn as_u8(self) -> u8 {
        match self {
            Self::Monotonic => 0,
            Self::Cubic => 1,
            Self::Gyroid => 2,
            Self::SchwarzD => 3,
            Self::SchwarzP => 4,
            Self::Concentric => 5,
            Self::AllWalls => 6,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Monotonic,
            1 => Self::Cubic,
            2 => Self::Gyroid,
            3 => Self::SchwarzD,
            4 => Self::SchwarzP,
            5 => Self::Concentric,
            6 => Self::AllWalls,
            _ => Self::Gyroid,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Monotonic => "Monotonic (Rectilinear)",
            Self::Cubic => "Cubic (3D Space-Diagonal Truss)",
            Self::Gyroid => "Gyroid (TPMS)",
            Self::SchwarzD => "Schwarz D (Diamond TPMS)",
            Self::SchwarzP => "Schwarz P (Primitive TPMS)",
            Self::Concentric => "Concentric (Inward Offset)",
            Self::AllWalls => "All Walls (100% Concentric)",
        }
    }
}

/// Support structure topology & toolpath generation style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SupportStyle {
    /// Classic gravity-aligned rectilinear scanline columns (`ColumnarGrid`).
    #[default]
    ColumnarGrid,
    /// Organic coalescing tree supports (`NonPlanarTree`) that route around part geometry
    /// using the 3D SDF $\phi_{\text{sdf}}(\mathbf{x})$, merge into hollow/ribbed trunks on the
    /// build plate, conform to non-planar slicing isosurfaces, and orient nozzle beads along
    /// the 3D branch tangent on 5/6-axis hardware.
    NonPlanarTree,
}

impl SupportStyle {
    pub const ALL: [Self; 2] = [Self::ColumnarGrid, Self::NonPlanarTree];

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::ColumnarGrid => 0,
            Self::NonPlanarTree => 1,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::NonPlanarTree,
            _ => Self::ColumnarGrid,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ColumnarGrid => "Columnar Grid",
            Self::NonPlanarTree => "Non-Planar Tree",
        }
    }
}

/// Filament / tool assignment mode for Sparse Infill (`feature_kind == 4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InfillFilamentMode {
    /// Follow the object's or region's assigned filament (`None` override).
    #[default]
    FollowObject,
    /// Auto / Purge into Infill: uses the currently active tool to avoid unnecessary
    /// toolchanges just for infill, and when a toolchange occurs in `PurgeIntoInfill`
    /// mode, routes the incoming tool through sparse infill first to absorb purge volume.
    AutoPurgeIntoInfill,
    /// Print sparse infill using a specific machine tool index (`0..tools.len()`).
    SingleTool(usize),
    /// Print sparse infill using a specific 3MF / Virtual Filament slot (`0..filament_slots.len()`).
    FilamentSlot(u8),
}

impl InfillFilamentMode {
    /// Human-readable label for dropdown menus.
    pub fn label(&self, tools: &[ToolConfig], slots: &[ThreeMfFilamentSlot]) -> String {
        match *self {
            Self::FollowObject => "Follow Object / Region Filament".to_string(),
            Self::AutoPurgeIntoInfill => "Auto (Current Tool / Purge into Infill)".to_string(),
            Self::SingleTool(idx) => {
                if let Some(t) = tools.get(idx) {
                    format!("Tool T{} — {}", t.id, t.name)
                } else {
                    format!("Tool T{idx}")
                }
            }
            Self::FilamentSlot(slot_idx) => {
                if let Some(s) = slots.get(slot_idx as usize) {
                    if s.is_virtual_mix() {
                        format!(
                            "Slot #{} — Virtual Mix ({})",
                            slot_idx + 1,
                            s.format_ratio_summary(tools)
                        )
                    } else {
                        format!(
                            "Slot #{} — {} ({})",
                            slot_idx + 1,
                            s.filament_type,
                            s.color_hex
                        )
                    }
                } else {
                    format!("Filament Slot #{}", slot_idx + 1)
                }
            }
        }
    }

    /// Compact label for narrow UI columns.
    pub fn short_label(&self, tools: &[ToolConfig], slots: &[ThreeMfFilamentSlot]) -> String {
        match *self {
            Self::FollowObject => "Follow Object".to_string(),
            Self::AutoPurgeIntoInfill => "Auto (Purge / Active Tool)".to_string(),
            Self::SingleTool(idx) => {
                let tid = tools.get(idx).map(|t| t.id).unwrap_or(idx as u32);
                format!("Tool T{tid}")
            }
            Self::FilamentSlot(slot_idx) => {
                if let Some(s) = slots.get(slot_idx as usize) {
                    if s.is_virtual_mix() {
                        format!("Slot #{} ({})", slot_idx + 1, s.format_ratio_summary(tools))
                    } else {
                        format!("Slot #{} ({})", slot_idx + 1, s.color_hex)
                    }
                } else {
                    format!("Slot #{}", slot_idx + 1)
                }
            }
        }
    }
}

/// Multi-tool filament purge strategy after a toolchange (`T_old -> T_new`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PurgeMode {
    /// No dedicated purge after toolchanges.
    Disabled,
    /// Purge the full `min_purge_volume_mm3` onto an external rectangular-prism purge tower
    /// after every toolchange.
    PurgeTowerOnly,
    /// Purge into the part's Sparse Infill first; when available sparse infill on the layer
    /// is less than `min_purge_volume_mm3`, deposit only the remaining deficit volume onto
    /// the non-planar minimal purge tower.
    #[default]
    PurgeIntoInfillThenTower,
    /// Purge into the part's Sparse Infill on the current layer without building an external
    /// purge tower.
    PurgeIntoInfillOnly,
}

impl PurgeMode {
    pub const ALL: [Self; 4] = [
        Self::Disabled,
        Self::PurgeTowerOnly,
        Self::PurgeIntoInfillThenTower,
        Self::PurgeIntoInfillOnly,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled (No Toolchange Purge)",
            Self::PurgeTowerOnly => "Purge Tower (Minimal Non-Planar Rectangular Prism)",
            Self::PurgeIntoInfillThenTower => {
                "Purge into Infill + Minimal Tower Fallback (Zero-Waste)"
            }
            Self::PurgeIntoInfillOnly => "Purge into Infill Only (No External Tower)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::PurgeTowerOnly => "Purge Tower Only",
            Self::PurgeIntoInfillThenTower => "Infill + Minimal Tower",
            Self::PurgeIntoInfillOnly => "Purge into Infill Only",
        }
    }

    pub const fn uses_infill_purge(self) -> bool {
        matches!(
            self,
            Self::PurgeIntoInfillThenTower | Self::PurgeIntoInfillOnly
        )
    }

    pub const fn uses_purge_tower(self) -> bool {
        matches!(self, Self::PurgeTowerOnly | Self::PurgeIntoInfillThenTower)
    }
}

/// Non-planar slicing process & shell/sparse toolpath generation configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SlicingProcessConfig {
    /// Variable non-planar layer height (`target_mm`, `min_mm`, `max_mm`, `first_layer_mm`, `top_layer_mm`).
    pub layer_height: LayerHeightConfig,
    pub max_nonplanar_slope_deg: f32,
    pub perimeter_count: u32,
    /// Sparse infill density percentage (`0.0..=100.0`).
    pub infill_density_percent: f32,
    /// Base in-plane rotation angle for scanline infill patterns (`0.0..=180.0` degrees).
    pub infill_angle_deg: f32,
    /// Thickness of the outer shell (mm), defining the shell region $-T_{\text{shell}} \le \phi_{\text{sdf}}(\mathbf{x}) \le 0$.
    pub shell_thickness_mm: f32,
    /// Number of inner walls immediately inside the outer wall (in addition to the 1 outer wall).
    pub inner_wall_count: u32,
    /// Brick-layer perimeter staggering mode (`Standard`, `LateralSeamStagger`, `VerticalHalfLayer`, `CombinedLateralAndVertical`).
    pub brick_layer_mode: BrickLayerMode,
    /// Variable line width `(target_mm, min_mm, max_mm)` for outer walls contacting $\phi_{\text{sdf}} = 0$.
    pub outer_wall_width: LineWidthConfig,
    /// Variable line width `(target_mm, min_mm, max_mm)` for inner walls.
    pub inner_wall_width: LineWidthConfig,
    /// Variable line width `(target_mm, min_mm, max_mm)` for solid infill and shell gap fill.
    pub solid_infill_width: LineWidthConfig,
    /// Solid infill pattern within the shell (`Monotonic` or `Concentric`).
    pub solid_infill_pattern: SolidInfillPattern,
    /// Variable line width `(target_mm, min_mm, max_mm)` for sparse infill inside the core ($\phi_{\text{sdf}} < -T_{\text{shell}}$).
    pub sparse_infill_width: LineWidthConfig,
    /// Sparse infill pattern inside the interior core (`Monotonic`, `Cubic`, `Gyroid`, `SchwarzD`, `SchwarzP`, `Concentric`, `AllWalls`).
    pub sparse_infill_pattern: SparseInfillPattern,
    /// Filament / tool assignment mode for Sparse Infill (`FollowObject`, `AutoPurgeIntoInfill`, `SingleTool`, `FilamentSlot`).
    pub infill_filament_mode: InfillFilamentMode,
    /// Minimum continuous extrusion length (mm); defaults to $2 \times d_{\text{nozzle}}$.
    /// Individual segments of a continuous extrusion may be shorter than this.
    pub min_extrusion_length_mm: f32,
    /// Overhang angle threshold from vertical (degrees, `5.0..=85.0`) derived from the `"overhang"`
    /// field above which unsupported extrusions switch to Bridging or Wave Overhangs.
    pub overhang_angle_threshold_deg: f32,
    /// Maximum unsupported 3D straight-line span length (mm) for circular Bridging extrusions.
    pub max_bridge_length_mm: f32,
    /// Lateral overlap fraction (`0.01..=0.35`, default `0.08` = 8%) of a standard line width
    /// maintained between each inside-out Wave Overhang extrusion and the preceding extrusion.
    pub wave_overhang_overlap_fraction: f32,
    /// Enable automatic support detection and support toolpath generation for regions unreachable
    /// by the constrained Eikonal order field.
    pub enable_support_generation: bool,
    /// Optional dedicated tool index into `SlicerConfig::tools` used for support base generation
    /// (`None` = use the active object tool `active_tool_index`). Allows printing supports and
    /// support interfaces with a different tool/nozzle and support material (e.g., breakaway or soluble).
    pub support_tool_index: Option<usize>,
    /// Optional dedicated tool index into `SlicerConfig::tools` used specifically for dense support
    /// interface roofs and floors (`None` = use `support_tool_index` if set, otherwise `active_tool_index`).
    pub support_interface_tool_index: Option<usize>,
    /// Support structure style (`ColumnarGrid` vs. `NonPlanarTree`).
    pub support_style: SupportStyle,
    /// When true ("On Build Plate Only"), supports are never placed on upper model surfaces:
    /// columnar supports skip columns blocked by lower part surfaces, while `NonPlanarTree`
    /// branches actively steer around the part's 3D SDF $\phi_{\text{sdf}}(\mathbf{x})$ along
    /// gravity $\hat{\mathbf{g}}_{\text{bed}}$ to anchor exclusively on the build plate.
    pub support_on_bed_only: bool,
    /// Seed the constrained Eikonal order field $\tau(\mathbf{x})$ from support contact regions
    /// so unreachable cantilevers and hanging islands are reached causally.
    pub seed_order_field_from_supports: bool,
    /// When true, only generate supports for regions that are actually causally unreachable by
    /// the constrained order field (floating islands / downward-hanging local minima) and two-pier
    /// bridges whose span exceeds `max_bridge_length_mm` (leaving reachable overhangs to conformal
    /// layers and inside-out wave overhangs).
    pub support_only_unreachable_and_bridges: bool,
    /// Vertical clearance gap (mm) along anti-gravity between support interface/floor and the part surface.
    pub support_z_gap_mm: f32,
    /// Lateral clearance gap (mm) between support structures and the object boundary $\phi_{\text{sdf}} = 0$.
    pub support_xy_gap_mm: f32,
    /// Number of dense support interface layers immediately beneath unreachable overhang roofs.
    pub support_interface_layers: u32,
    /// Number of dense bottom support interface floor layers printed directly on the build plate for bed adhesion (`0` = disabled).
    pub support_bed_interface_layers: u32,
    /// Line spacing (mm) for coarse support base scanlines.
    pub support_base_spacing_mm: f32,
    /// Edge-to-edge gap (mm, `>= 0.0`) between adjacent support interface extrusions (`0.0` = zero gap / 100% solid contact roof where center-to-center pitch equals line width).
    pub support_interface_spacing_mm: f32,
    /// Extruded line width (mm) for support structures.
    pub support_line_width_mm: f32,
    /// Maximum lateral branch lean angle (degrees, `15.0..=65.0`, default `45.0`) relative to
    /// anti-gravity $-\hat{\mathbf{g}}_{\text{bed}}$ for `NonPlanarTree` supports as branches
    /// steer around part obstacles and coalesce into trunks.
    pub tree_branch_angle_deg: f32,
    /// Initial branch tip diameter (mm, `0.8..=8.0`, default `2.4`) at the overhang roof interface
    /// for `NonPlanarTree` supports.
    pub tree_tip_diameter_mm: f32,
    /// Maximum merged trunk diameter (mm, `2.0..=30.0`, default `12.0`) at the build plate for
    /// `NonPlanarTree` supports.
    pub tree_trunk_max_diameter_mm: f32,
    /// Number of concentric perimeter walls (`1..=4`, default `1`) printed for hollow `NonPlanarTree`
    /// branches and trunks.
    pub tree_branch_wall_count: u32,
    /// Automatically detect oblique exit/top surfaces (where Eikonal layers arrive at an angle
    /// exceeding `conformal_skin_min_oblique_deg`) and slice `conformal_skin_layers` conformal
    /// SDF surface skin layers parallel to $\phi_{\text{sdf}} = 0$.
    pub enable_auto_conformal_skin: bool,
    /// Default number of conformal SDF surface skin layers ($N \in [1, 12]$, default `3`) sliced
    /// parallel to $\phi_{\text{sdf}} = 0$ on automatic or manually selected conformal skin surfaces.
    pub conformal_skin_layers: u32,
    /// Minimum angle (degrees, `2.0..=60.0`, default `12.0`) between $\nabla \tau$ and $\nabla \phi_{\text{sdf}}$
    /// required to trigger automatic conformal skin slicing on an exit surface.
    pub conformal_skin_min_oblique_deg: f32,
    /// Maximum surface slope angle relative to the local nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$
    /// (degrees, `10.0..=85.0`, default `60.0`) eligible for automatic conformal skin slicing.
    pub conformal_skin_max_slope_deg: f32,
    /// When true (default), the outermost layer ($m = N_p$) of each conformal skin patch prints only
    /// a single perimeter (`OuterWall` only, with `InnerWall`s replaced by `SolidInfill`), while
    /// deeper conformal patch layers ($m < N_p$) retain the configured `inner_wall_count`.
    pub one_perimeter_on_conformal_patches: bool,
    /// When true (default), lifts exposed top-surface `InnerWall`, `SolidInfill`, and `GapFill`
    /// extrusions along the local nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$ toward the CAD
    /// surface (capped at `layer_height.max_mm`) and scales bead height/volume to compensate,
    /// smoothing shallow non-conformal slopes and recessed top ledges.
    pub enable_top_surface_lofting: bool,
    /// When true (default) on multi-axis tools (`has_rotational_axes`), outer surfaces (outer walls
    /// and outermost conformal skin layers) orient the tool parallel (or within `outer_surface_parallel_angle_deg`)
    /// to the outward surface normal if reachable; otherwise they fall back to the isosurface normal.
    pub orient_outer_surfaces_to_normal: bool,
    /// Maximum angular deviation (degrees, `0.0..=85.0`, default `15.0`) between the reachable clamped
    /// tool axis and the outward surface normal considered "almost parallel" when `orient_outer_surfaces_to_normal` is enabled.
    pub outer_surface_parallel_angle_deg: f32,
    /// Multi-filament CMYKW & arbitrary-filament Kubelka-Munk optical colour approximation configuration.
    pub color_mixing: crate::color_optics::ColorMixingConfig,
}

impl Default for SlicingProcessConfig {
    fn default() -> Self {
        Self {
            layer_height: LayerHeightConfig::default(),
            max_nonplanar_slope_deg: 35.0,
            perimeter_count: 3,
            infill_density_percent: 20.0,
            infill_angle_deg: 45.0,
            shell_thickness_mm: 1.60,
            inner_wall_count: 2,
            brick_layer_mode: BrickLayerMode::Standard,
            outer_wall_width: LineWidthConfig::new(0.40, 0.28, 0.56),
            inner_wall_width: LineWidthConfig::new(0.42, 0.28, 0.58),
            solid_infill_width: LineWidthConfig::new(0.42, 0.26, 0.60),
            solid_infill_pattern: SolidInfillPattern::Monotonic,
            sparse_infill_width: LineWidthConfig::new(0.45, 0.30, 0.65),
            sparse_infill_pattern: SparseInfillPattern::Gyroid,
            infill_filament_mode: InfillFilamentMode::FollowObject,
            min_extrusion_length_mm: 0.80,
            overhang_angle_threshold_deg: 45.0,
            max_bridge_length_mm: 40.0,
            wave_overhang_overlap_fraction: 0.08,
            enable_support_generation: true,
            support_tool_index: None,
            support_interface_tool_index: None,
            support_style: SupportStyle::ColumnarGrid,
            support_on_bed_only: false,
            seed_order_field_from_supports: true,
            support_only_unreachable_and_bridges: false,
            support_z_gap_mm: 0.20,
            support_xy_gap_mm: 0.50,
            support_interface_layers: 2,
            support_bed_interface_layers: 1,
            support_base_spacing_mm: 2.50,
            support_interface_spacing_mm: 0.15,
            support_line_width_mm: 0.40,
            tree_branch_angle_deg: 45.0,
            tree_tip_diameter_mm: 2.40,
            tree_trunk_max_diameter_mm: 12.00,
            tree_branch_wall_count: 1,
            enable_auto_conformal_skin: false,
            conformal_skin_layers: 3,
            conformal_skin_min_oblique_deg: 12.0,
            conformal_skin_max_slope_deg: 60.0,
            one_perimeter_on_conformal_patches: true,
            enable_top_surface_lofting: true,
            orient_outer_surfaces_to_normal: true,
            outer_surface_parallel_angle_deg: 15.0,
            color_mixing: crate::color_optics::ColorMixingConfig::default(),
        }
    }
}

impl SlicingProcessConfig {
    pub fn sanitize(&mut self) {
        self.layer_height.sanitize();
        self.color_mixing.sanitize();
        self.infill_density_percent = self.infill_density_percent.clamp(0.0, 100.0);
        self.infill_angle_deg = self.infill_angle_deg.clamp(0.0, 180.0);
        self.shell_thickness_mm = self.shell_thickness_mm.max(0.05);
        self.outer_wall_width.sanitize();
        self.inner_wall_width.sanitize();
        self.solid_infill_width.sanitize();
        self.sparse_infill_width.sanitize();
        self.min_extrusion_length_mm = self.min_extrusion_length_mm.max(0.0);
        self.overhang_angle_threshold_deg = self.overhang_angle_threshold_deg.clamp(5.0, 85.0);
        self.max_bridge_length_mm = self.max_bridge_length_mm.clamp(0.0, 500.0);
        self.wave_overhang_overlap_fraction = self.wave_overhang_overlap_fraction.clamp(0.01, 0.35);
        self.support_z_gap_mm = self.support_z_gap_mm.clamp(0.05, 5.0);
        self.support_xy_gap_mm = self.support_xy_gap_mm.clamp(0.10, 10.0);
        self.support_interface_layers = self.support_interface_layers.min(16);
        self.support_bed_interface_layers = self.support_bed_interface_layers.min(8);
        self.support_base_spacing_mm = self.support_base_spacing_mm.clamp(0.40, 20.0);
        self.support_interface_spacing_mm = self.support_interface_spacing_mm.clamp(0.0, 5.0);
        self.support_line_width_mm = if self.support_line_width_mm <= 0.05 {
            0.0
        } else {
            self.support_line_width_mm.clamp(0.15, 3.0)
        };
        self.tree_branch_angle_deg = self.tree_branch_angle_deg.clamp(15.0, 65.0);
        self.tree_tip_diameter_mm = self.tree_tip_diameter_mm.clamp(0.80, 8.00);
        self.tree_trunk_max_diameter_mm = self
            .tree_trunk_max_diameter_mm
            .clamp(self.tree_tip_diameter_mm.max(2.0), 30.0);
        self.tree_branch_wall_count = self.tree_branch_wall_count.clamp(1, 4);
        self.conformal_skin_layers = self.conformal_skin_layers.clamp(1, 12);
        self.conformal_skin_min_oblique_deg = self.conformal_skin_min_oblique_deg.clamp(2.0, 60.0);
        self.conformal_skin_max_slope_deg = self.conformal_skin_max_slope_deg.clamp(10.0, 85.0);
        if !self.outer_surface_parallel_angle_deg.is_finite() {
            self.outer_surface_parallel_angle_deg = 15.0;
        }
        self.outer_surface_parallel_angle_deg =
            self.outer_surface_parallel_angle_deg.clamp(0.0, 85.0);
    }
}

/// Mode for a surface-face orientation hint selected on a STEP B-Rep face or near-planar mesh patch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceHintMode {
    /// Suggests isosurface normal $\nabla \tau$ orthogonal to the selected face
    /// ($\nabla \tau \parallel \pm \hat{\mathbf{n}}_{\text{face}}$), making layers tangent/conformal to the surface.
    #[default]
    NormalOrthogonalToSurface,
    /// Suggests isosurface normal $\nabla \tau$ tangent to the selected face
    /// ($\nabla \tau \perp \hat{\mathbf{n}}_{\text{face}}$), making layers meet the surface orthogonally ($90^\circ$).
    NormalTangentToSurface,
    /// Erodes $N$ top/surface layers of thickness $N \cdot h_{\text{top}}$ from the underlying core
    /// Eikonal layers and slices that surface patch separately into $N$ conformal SDF skin layers
    /// ($\phi_{\text{sdf}}(\mathbf{x}) = -(N - m + 0.15)\,h_{\text{top}}$), with automatic stand-off
    /// around rising protrusions. Setting `skin_layer_count = 0` explicitly excludes the patch in auto mode.
    ConformalSurfaceSkin,
}

impl SurfaceHintMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::NormalOrthogonalToSurface => "Normal ⊥ Surface (Conformal Layers)",
            Self::NormalTangentToSurface => "Normal ∥ Surface (⊥ Layers)",
            Self::ConformalSurfaceSkin => "Conformal Surface Skin (SDF Layers)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::NormalOrthogonalToSurface => "⊥ Normal",
            Self::NormalTangentToSurface => "∥ Normal",
            Self::ConformalSurfaceSkin => "Conformal Skin",
        }
    }
}

const fn default_skin_layer_count() -> u32 {
    3
}

/// A soft orientation hint assigned to a selectable `SurfacePatch` on an object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFaceHint {
    pub object_id: u64,
    pub patch_id: u32,
    pub mode: SurfaceHintMode,
    pub influence_depth_mm: f32,
    pub weight: f32,
    /// Number of conformal SDF skin layers ($N$) for `SurfaceHintMode::ConformalSurfaceSkin`
    /// (`0` explicitly excludes this surface patch when automatic conformal skin mode is active).
    #[serde(default = "default_skin_layer_count")]
    pub skin_layer_count: u32,
}

/// A soft orientation hint placed at a 3D point in space (stored in object-local coordinates
/// so it follows the object if moved/rotated on the build plate).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointNormalHint {
    pub id: u32,
    pub object_id: u64,
    /// Position in the object's local coordinate frame (mm).
    pub local_position: [f32; 3],
    /// Desired unit normal direction $\hat{\mathbf{d}}$ for $\nabla \tau$ in the object's local coordinate frame.
    pub local_direction: [f32; 3],
    pub influence_radius_mm: f32,
    pub weight: f32,
}

/// Computes the default fine OpenVDB voxel size (mm) from the active tool's nozzle diameter
/// $d_{\text{nozzle}}$ and target layer height $h_{\text{target}}$:
/// $$\Delta x_{\text{fine}} = \text{clamp}\!\left(0.375\,d_{\text{nozzle}} + 0.50\,h_{\text{target}},\; 0.08,\; 2.00\right)$$
/// For a standard $0.40\text{ mm}$ nozzle and $0.20\text{ mm}$ layer height, this yields
/// $\Delta x_{\text{fine}} = 0.25\text{ mm}$ (placing $\sim 3\text{--}5$ fine voxels across
/// thin walls of $0.8\text{--}1.2\text{ mm}$), and scales proportionally for larger nozzles
/// and thicker layers where the physical deposition process sets the achievable feature detail.
pub fn compute_auto_fine_voxel_size_mm(
    nozzle_diameter_mm: f32,
    target_layer_height_mm: f32,
) -> f32 {
    let d = nozzle_diameter_mm.max(0.10);
    let h = target_layer_height_mm.max(0.02);
    let raw = 0.375 * d + 0.50 * h;
    ((raw * 100.0).round() / 100.0).clamp(0.08, 2.00)
}

/// Mode used to construct the volumetric order field $\tau(\mathbf{x})$ whose isosurfaces
/// $\tau(\mathbf{x}) = \tau_k$ define the slicing layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderFieldMode {
    /// Iterative constrained 3D non-planar Eikonal solver with 5/6-axis tool clearance,
    /// overhang conformal/orthogonal surface bias, and soft orientation hints.
    #[default]
    ConstrainedNonPlanar,
    /// Height-only planar order field $\tau(\mathbf{x}) = \max(0,\; \mathbf{x} \cdot \hat{\mathbf{z}}_{\text{nozzle}}(\mathbf{x}) - z_{\min,\text{bed}})$
    /// projected along the queried local nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$ for planar slicing.
    HeightOnlyPlanar,
}

impl OrderFieldMode {
    pub const ALL: [Self; 2] = [Self::ConstrainedNonPlanar, Self::HeightOnlyPlanar];

    pub const fn as_u8(self) -> u8 {
        match self {
            Self::ConstrainedNonPlanar => 0,
            Self::HeightOnlyPlanar => 1,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::HeightOnlyPlanar,
            _ => Self::ConstrainedNonPlanar,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstrainedNonPlanar => "Constrained Non-Planar (Eikonal)",
            Self::HeightOnlyPlanar => "Height-Only (Planar Slicing)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ConstrainedNonPlanar => "Non-Planar Eikonal",
            Self::HeightOnlyPlanar => "Height-Only (Planar)",
        }
    }
}

/// OpenVDB volumetric Eikonal and SDF field parameters and soft orientation hints.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EikonalFieldConfig {
    /// Order field generation mode (`ConstrainedNonPlanar` vs. `HeightOnlyPlanar`).
    pub order_field_mode: OrderFieldMode,
    pub voxel_size_mm: f32,
    /// Automatically scale the fine grid `voxel_size_mm` from the active nozzle diameter
    /// and target layer height (`0.375 * nozzle_diameter_mm + 0.50 * target_layer_height_mm`).
    pub auto_voxel_size: bool,
    /// Enable Dual-Grid Multi-Resolution (coarse full-interior core + fine boundary-shell narrow band)
    /// to support large build volumes without excessive memory or compute.
    pub enable_multi_resolution_grid: bool,
    /// Coarse-to-fine voxel size multiplier (`2..=8`, default `4`) used for the interior core grid.
    pub coarse_grid_ratio: u32,
    pub narrow_band_width_voxels: u32,
    pub curvature_regularization: f32,
    /// Number of outer constraint & tool-orientation relaxation iterations (`>= 1`).
    pub solver_iterations: u32,
    /// Default interior influence depth (mm) for newly placed surface-face hints.
    pub default_surface_hint_depth_mm: f32,
    /// Default spherical influence radius (mm) for newly placed 3D point hints.
    pub default_point_hint_radius_mm: f32,
    /// Default soft blend weight (`0.0..=1.0`) for newly placed hints.
    pub default_hint_weight: f32,
    /// Enable automatic overhang-driven conformal vs. orthogonal surface orientation bias
    /// using the gravity-aware `"overhang"` scalar field ($o = -\nabla \phi_{\text{sdf}} \cdot \hat{\mathbf{g}}_{\text{bed}}$).
    pub enable_overhang_orientation_bias: bool,
    /// Soft blend weight (`0.0..=1.0`, default `0.75`) for the overhang-driven surface orientation bias.
    pub overhang_bias_weight: f32,
    /// Supported surface angle from vertical (degrees, default `30.0`, i.e., `-30°` signed overhang angle)
    /// marking the lower boundary of the orthogonal-to-surface regime ($\nabla \tau \perp \hat{\mathbf{n}}_{\text{surf}}$).
    /// Shallower supported surfaces ($< -30^\circ$) bias toward conformal ($\nabla \tau \parallel +\hat{\mathbf{n}}_{\text{surf}}$).
    pub orthogonal_supported_angle_deg: f32,
    /// Overhang surface angle past vertical (degrees, default `60.0`, i.e., `+60°` signed overhang angle)
    /// marking the upper boundary of the orthogonal-to-surface regime ($\nabla \tau \perp \hat{\mathbf{n}}_{\text{surf}}$).
    /// Steeper overhangs ($> +60^\circ$) bias toward conformal ($\nabla \tau \parallel -\hat{\mathbf{n}}_{\text{surf}}$).
    pub orthogonal_overhang_angle_deg: f32,
    /// Smooth transition width (degrees, default `15.0`) over which the weight transitions ($C^1$ cubic
    /// Hermite `smoothstep`) between orthogonal and conformal around `-orthogonal_supported_angle_deg`
    /// and `+orthogonal_overhang_angle_deg`.
    pub overhang_bias_transition_deg: f32,
    /// Active surface-face hints placed on STEP B-Rep faces or contiguous planar mesh patches.
    pub surface_hints: Vec<SurfaceFaceHint>,
    /// Active 3D point normal hints placed in space.
    pub point_hints: Vec<PointNormalHint>,
}

impl Default for EikonalFieldConfig {
    fn default() -> Self {
        Self {
            order_field_mode: OrderFieldMode::ConstrainedNonPlanar,
            voxel_size_mm: 0.25,
            auto_voxel_size: true,
            enable_multi_resolution_grid: true,
            coarse_grid_ratio: 4,
            narrow_band_width_voxels: 6,
            curvature_regularization: 0.05,
            solver_iterations: 4,
            default_surface_hint_depth_mm: 12.0,
            default_point_hint_radius_mm: 18.0,
            default_hint_weight: 0.85,
            enable_overhang_orientation_bias: true,
            overhang_bias_weight: 0.75,
            orthogonal_supported_angle_deg: 30.0,
            orthogonal_overhang_angle_deg: 60.0,
            overhang_bias_transition_deg: 15.0,
            surface_hints: Vec::new(),
            point_hints: Vec::new(),
        }
    }
}

impl EikonalFieldConfig {
    pub fn sanitize(&mut self) {
        self.voxel_size_mm = self.voxel_size_mm.clamp(0.05, 5.0);
        self.coarse_grid_ratio = self.coarse_grid_ratio.clamp(2, 8);
        self.narrow_band_width_voxels = self.narrow_band_width_voxels.clamp(2, 32);
        self.curvature_regularization = self.curvature_regularization.clamp(0.0, 1.0);
        self.solver_iterations = self.solver_iterations.clamp(1, 16);
        self.overhang_bias_weight = self.overhang_bias_weight.clamp(0.0, 1.0);
        self.orthogonal_supported_angle_deg = self.orthogonal_supported_angle_deg.clamp(0.0, 89.0);
        self.orthogonal_overhang_angle_deg = self.orthogonal_overhang_angle_deg.clamp(0.0, 89.0);
        self.overhang_bias_transition_deg = self.overhang_bias_transition_deg.clamp(1.0, 45.0);
    }
}

/// Target firmware G-code dialect for dynamic pressure advance, acceleration limits,
/// object cancellation, and multi-axis coordination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GcodeDialect {
    /// Klipper (`SET_PRESSURE_ADVANCE`, `SET_VELOCITY_LIMIT`, `EXCLUDE_OBJECT_*`).
    #[default]
    Klipper,
    /// Prusa Buddy / Marlin 2 (`M572 S...`, `M204 P... T...`, `M486`, `M104`/`M109`, `M555`/`G29`).
    Prusa,
    /// RepRapFirmware / Duet (`M572 D... S...`, `M204`, `M486`, `M568`/`M116`, 5-axis RTCP `XYZBC`).
    RepRapFirmware,
    /// Bambu Lab (X1C, X1E, P1P, P1S, A1, A1 Mini: `M900 K...`, `M204 P... T...`, `M106 P1 S...`, `M73`/`M991`, `M620`/`M621` AMS, `.gcode.3mf`).
    BambuLab,
}

impl GcodeDialect {
    pub const ALL: [Self; 4] = [
        Self::Klipper,
        Self::Prusa,
        Self::RepRapFirmware,
        Self::BambuLab,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Klipper => "Klipper",
            Self::Prusa => "Prusa (Buddy / Marlin 2)",
            Self::RepRapFirmware => "RepRapFirmware (RRF / Duet)",
            Self::BambuLab => "Bambu Lab (X1 / P1 / A1 + AMS)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Klipper => "Klipper",
            Self::Prusa => "Prusa",
            Self::RepRapFirmware => "RRF / Duet",
            Self::BambuLab => "Bambu Lab",
        }
    }
}

/// Machine kinematics mode for multi-axis G-code generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FiveAxisKinematicsMode {
    /// Standard 3-axis Cartesian / CoreXY / Delta (`X Y Z E`).
    #[default]
    ThreeAxis,
    /// 5-axis tilting build plate with `A` (roll/pitch around X) and `B` (pitch/roll around Y)
    /// tilt axes (`X Y Z A B E`), where the bed tilts relative to world gravity and gravity
    /// dynamically tracks the `(A, B)` bed orientation in bed coordinates (Klipper & RRF).
    FiveAxisTiltingBedAB,
    /// 5-axis machine with `B` (polar tilt) and `C` (azimuthal rotation) rotary axes (`X Y Z B C E`)
    /// and firmware RTCP / work-coordinate tracking relative to the bed center.
    FiveAxisBC,
}

impl FiveAxisKinematicsMode {
    pub const ALL: [Self; 3] = [
        Self::ThreeAxis,
        Self::FiveAxisTiltingBedAB,
        Self::FiveAxisBC,
    ];

    pub const fn is_five_axis(self) -> bool {
        matches!(self, Self::FiveAxisTiltingBedAB | Self::FiveAxisBC)
    }

    pub const fn rotary_axis_letters(self) -> (&'static str, &'static str) {
        match self {
            Self::FiveAxisTiltingBedAB => ("A", "B"),
            Self::ThreeAxis | Self::FiveAxisBC => ("B", "C"),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ThreeAxis => "3-Axis (X Y Z)",
            Self::FiveAxisTiltingBedAB => "5-Axis Tilting Bed (X Y Z + A B)",
            Self::FiveAxisBC => "5-Axis Circular Bed (X Y Z + B C)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ThreeAxis => "3-Axis (X Y Z)",
            Self::FiveAxisTiltingBedAB => "5-Axis Tilting Bed (X Y Z + A B)",
            Self::FiveAxisBC => "5-Axis Circular (X Y Z + B C)",
        }
    }
}

/// Angular rate / kinematic limit model for 5-axis tilting-bed machines (`FiveAxisTiltingBedAB`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BedTiltRateModel {
    /// Simple constant angular rate & acceleration limits (`max_a/b_speed_deg_s`, `a/b_accel_deg_s2`).
    #[default]
    DirectAngular,
    /// Three-leadscrew Maxwell coupling (3 bed-pinned spherical joints sliding on radial linear
    /// rails toward the bed center). Derives position- & tilt-dependent angular rate/acceleration
    /// caps from per-screw `v_z` / `a_z` limits and checks bearing cone, rail stroke, and Z stroke.
    ThreePointMaxwell,
}

impl BedTiltRateModel {
    pub const ALL: [Self; 2] = [Self::DirectAngular, Self::ThreePointMaxwell];

    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectAngular => "Direct Angular (°/s & °/s²)",
            Self::ThreePointMaxwell => "3-Point Maxwell (Z-Actuator Derived)",
        }
    }
}

/// Physical geometry and actuator limits of a 3-point Maxwell tilting bed coupling
/// (e.g., Voron Trident 5-axis mod with 3 spherical joints pinned to the bed underside
/// riding on horizontal MGN9 radial linear rails carried by the 3 Z leadscrews).
///
/// All XY coordinates are expressed in bed-centered coordinates `(0, 0)` at flat home (`A=0, B=0`),
/// with `+X` right, `+Y` rear, and `+Z` up.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaxwellCouplingConfig {
    /// Bed-centered XY positions `(mm)` of the 3 bed-pinned spherical joints `[FL, FR, Rear]`.
    pub pivot_xy_mm: [[f32; 2]; 3],
    /// Bed-centered XY positions `(mm)` of the 3 fixed vertical Z leadscrews `[FL, FR, Rear]`.
    pub leadscrew_xy_mm: [[f32; 2]; 3],
    /// Minimum usable carriage-center distance `(mm)` along each rail from its leadscrew `[FL, FR, Rear]`.
    pub rail_stroke_min_mm: [f32; 3],
    /// Maximum usable carriage-center distance `(mm)` along each rail from its leadscrew `[FL, FR, Rear]`.
    pub rail_stroke_max_mm: [f32; 3],
    /// Vertical distance `(mm)` from the printable bed top surface (`z = 0`) down to the spherical joint ball plane.
    pub pivot_z_offset_mm: f32,
    /// Maximum spherical bearing compound tilt cone angle `(deg)` (e.g., `24.0°` for Igus `ECLM-12-06-HD`).
    pub max_bearing_tilt_deg: f32,
    /// Maximum upward Z-actuator travel `(mm)` above flat `Z = 0` home.
    pub z_actuator_up_max_mm: f32,
    /// Maximum downward Z-actuator travel `(mm)` below flat `Z = 0` home (`> 0`).
    pub z_actuator_down_max_mm: f32,
    /// Maximum linear speed `(mm/s)` of each Z actuator leadscrew.
    pub max_z_speed_mms: f32,
    /// Maximum linear acceleration `(mm/s²)` of each Z actuator leadscrew.
    pub max_z_accel_mms2: f32,
    /// Maximum instantaneous Z-actuator velocity jump `(mm/s)` permitted at segment junctions in lookahead.
    pub z_junction_scv_mms: f32,
}

impl Default for MaxwellCouplingConfig {
    fn default() -> Self {
        Self::voron_trident_300()
    }
}

/// Solved 3-point Maxwell bed pose and limit checks at a single `(p_bed, A, B)` point.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaxwellPoseSolution {
    /// Relative Z actuator displacements `(mm)` `[FL, FR, Rear]` from flat `Z = 0` home.
    pub actuator_z_mm: [f32; 3],
    /// Radial carriage-center positions `(mm)` measured from each leadscrew along its rail.
    pub rail_pos_mm: [f32; 3],
    /// Minimum remaining travel margin `(mm)` to any rail end-stop (`< 0` means out of rail range).
    pub min_rail_margin_mm: f32,
    /// Compound bed tilt angle `(deg)` (`acos(n_z)`).
    pub compound_tilt_deg: f32,
    /// Compensating XY bed shift `(mm)` induced by the radial Maxwell constraints.
    pub bed_xy_shift_mm: [f32; 2],
    /// Parasitic bed Z-yaw rotation `(deg)` induced by compound tilt on 3 radial rails.
    pub bed_yaw_deg: f32,
    pub bearing_ok: bool,
    pub rails_ok: bool,
    pub z_stroke_ok: bool,
}

impl MaxwellPoseSolution {
    #[inline]
    pub const fn all_limits_ok(&self) -> bool {
        self.bearing_ok && self.rails_ok && self.z_stroke_ok
    }
}

/// Clamping indicators returned when bounding `(A, B)` to Maxwell hardware limits.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaxwellClampFlags {
    pub bearing_clamped: bool,
    pub rail_clamped: bool,
    pub z_stroke_clamped: bool,
    pub z_stroke_unreachable: bool,
}

/// Derived bed-tilt angular rate summary (`deg/s`) across flat bed center and outer corners.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaxwellDerivedRateSummary {
    pub center_min_deg_s: f32,
    pub center_max_deg_s: f32,
    pub corner_min_deg_s: f32,
    pub corner_max_deg_s: f32,
    pub pure_pitch_center_deg_s: f32,
    pub pure_roll_center_deg_s: f32,
}

impl MaxwellCouplingConfig {
    /// Standard Voron Trident 250 (`W = 370`, `254 × 254 mm` MIC6 bed, `100 mm MGN9` rails, `Igus ECLM-12-06-HD`).
    pub fn voron_trident_250() -> Self {
        Self::trident_with_dims(370.0, 254.0, 204.75)
    }

    /// Standard Voron Trident 300 (`W = 420`, `305 × 305 mm` MIC6 bed, `100 mm MGN9` rails, `Igus ECLM-12-06-HD`).
    pub fn voron_trident_300() -> Self {
        Self::trident_with_dims(420.0, 305.0, 204.75)
    }

    /// Standard Voron Trident 350 (`W = 470`, `355 × 355 mm` MIC6 bed, `100 mm MGN9` rails, `Igus ECLM-12-06-HD`).
    pub fn voron_trident_350(tall_z: bool) -> Self {
        Self::trident_with_dims(470.0, 355.0, if tall_z { 254.75 } else { 204.75 })
    }

    fn trident_with_dims(frame_w_mm: f32, bed_span_mm: f32, z_down_max_mm: f32) -> Self {
        // Frame: X in [-W/2, W/2], Y in [0, W]; bed Y_front = 18.8, center Y = 18.8 + B/2.
        let half_b = 0.5 * bed_span_mm;
        let half_w = 0.5 * frame_w_mm;
        let y_center = 18.8 + half_b;
        let piv_front_y = (18.8 + 42.0) - y_center;
        let piv_rear_y = (18.8 + bed_span_mm - 7.0) - y_center;
        let piv_front_x = half_b - 7.0;
        let ls_front_y = 26.0 - y_center;
        let ls_rear_y = (frame_w_mm - 22.0) - y_center;
        let ls_front_x = half_w - 22.0;
        Self {
            pivot_xy_mm: [
                [-piv_front_x, piv_front_y],
                [piv_front_x, piv_front_y],
                [0.0, piv_rear_y],
            ],
            leadscrew_xy_mm: [
                [-ls_front_x, ls_front_y],
                [ls_front_x, ls_front_y],
                [0.0, ls_rear_y],
            ],
            // 100 mm MGN9 rail + 39.9 mm MGN9H carriage -> 60.1 mm usable carriage-center window;
            // Rear rail shifted +10 mm inward from leadscrew.
            rail_stroke_min_mm: [28.0, 28.0, 56.0],
            rail_stroke_max_mm: [88.0, 88.0, 116.0],
            pivot_z_offset_mm: 25.85,
            max_bearing_tilt_deg: 24.0,
            z_actuator_up_max_mm: 54.55,
            z_actuator_down_max_mm: z_down_max_mm,
            max_z_speed_mms: 50.0,
            max_z_accel_mms2: 500.0,
            z_junction_scv_mms: 2.0,
        }
    }

    pub fn sanitize(&mut self) {
        self.pivot_z_offset_mm = self.pivot_z_offset_mm.clamp(0.0, 200.0);
        self.max_bearing_tilt_deg = self.max_bearing_tilt_deg.clamp(1.0, 60.0);
        self.z_actuator_up_max_mm = self.z_actuator_up_max_mm.clamp(0.0, 500.0);
        self.z_actuator_down_max_mm = self.z_actuator_down_max_mm.clamp(5.0, 1000.0);
        self.max_z_speed_mms = self.max_z_speed_mms.clamp(1.0, 500.0);
        self.max_z_accel_mms2 = self.max_z_accel_mms2.clamp(10.0, 10000.0);
        self.z_junction_scv_mms = self.z_junction_scv_mms.clamp(0.05, 50.0);
        for i in 0..3 {
            self.rail_stroke_min_mm[i] = self.rail_stroke_min_mm[i].clamp(0.0, 500.0);
            self.rail_stroke_max_mm[i] = self.rail_stroke_max_mm[i].clamp(0.0, 500.0);
            if self.rail_stroke_max_mm[i] < self.rail_stroke_min_mm[i] {
                std::mem::swap(&mut self.rail_stroke_min_mm[i], &mut self.rail_stroke_max_mm[i]);
            }
        }
    }

    /// Closed-form vertical Z actuator positions `[FL, FR, Rear]` (`mm` relative to flat `Z = 0` home)
    /// when holding nozzle contact at `p_bed` with unit nozzle axis `nozzle_axis_bed` (`R_bed^T * Z`).
    ///
    /// Because the 3rd row of `R_bed = R_y(ry) * R_x(rx)` equals `nozzle_axis_bed` and the planar
    /// Maxwell shift/yaw `(tx, ty, gamma)` leaves world `Z` invariant, this exact `O(1)` identity holds
    /// across arbitrary compound tilts.
    #[inline]
    pub fn actuator_z_mm_for_nozzle_axis(&self, p_bed: Vec3, nozzle_axis_bed: Vec3) -> [f32; 3] {
        let n = nozzle_axis_bed.try_normalize().unwrap_or(Vec3::Z);
        let d = self.pivot_z_offset_mm;
        let dz_local = -d - p_bed.z;
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let dx = self.pivot_xy_mm[i][0] - p_bed.x;
            let dy = self.pivot_xy_mm[i][1] - p_bed.y;
            out[i] = d + n.x * dx + n.y * dy + n.z * dz_local;
        }
        out
    }

    /// Solves the complete 3-point Maxwell coupling kinematics at `(p_bed, rx_deg, ry_deg)`,
    /// including exact Z actuator positions, horizontal radial rail carriage positions (solving
    /// compensating XY shift and parasitic yaw via Newton-Raphson), and hardware limit flags.
    pub fn solve_pose(&self, p_bed: Vec3, rx_deg: f32, ry_deg: f32) -> MaxwellPoseSolution {
        let rx = (rx_deg as f64).to_radians();
        let ry = (ry_deg as f64).to_radians();
        let (sx, cx_r) = rx.sin_cos();
        let (sy, cy_r) = ry.sin_cos();

        // R0 = Ry(ry) * Rx(rx)
        let r0 = [
            [cy_r, sy * sx, sy * cx_r],
            [0.0, cx_r, -sx],
            [-sy, cy_r * sx, cy_r * cx_r],
        ];
        let nozzle_axis = Vec3::new(-sy as f32, (sx * cy_r) as f32, (cx_r * cy_r) as f32);
        let compound_tilt_deg = (cx_r * cy_r).clamp(-1.0, 1.0).acos().to_degrees() as f32;
        let actuator_z_mm = self.actuator_z_mm_for_nozzle_axis(p_bed, nozzle_axis);

        let mut u = [[0.0f64; 2]; 3];
        let mut p = [[0.0f64; 2]; 3];
        for i in 0..3 {
            let dx = (self.pivot_xy_mm[i][0] - self.leadscrew_xy_mm[i][0]) as f64;
            let dy = (self.pivot_xy_mm[i][1] - self.leadscrew_xy_mm[i][1]) as f64;
            let len = dx.hypot(dy).max(1.0e-6);
            u[i] = [dx / len, dy / len];
            p[i] = [-u[i][1], u[i][0]];
        }

        // Intersection of rail 0 and rail 1 normals defines the Maxwell kinematic center.
        let det_c = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        let (mcx, mcy) = if det_c.abs() > 1.0e-6 {
            let rhs0 =
                p[0][0] * (self.leadscrew_xy_mm[0][0] as f64) + p[0][1] * (self.leadscrew_xy_mm[0][1] as f64);
            let rhs1 =
                p[1][0] * (self.leadscrew_xy_mm[1][0] as f64) + p[1][1] * (self.leadscrew_xy_mm[1][1] as f64);
            (
                (rhs0 * p[1][1] - p[0][1] * rhs1) / det_c,
                (p[0][0] * rhs1 - rhs0 * p[1][0]) / det_c,
            )
        } else {
            (
                (self.pivot_xy_mm[0][0] + self.pivot_xy_mm[1][0] + self.pivot_xy_mm[2][0]) as f64
                    / 3.0,
                (self.pivot_xy_mm[0][1] + self.pivot_xy_mm[1][1] + self.pivot_xy_mm[2][1]) as f64
                    / 3.0,
            )
        };

        let mut p0_rot = [[0.0f64; 2]; 3];
        for i in 0..3 {
            let rx_p = self.pivot_xy_mm[i][0] as f64 - mcx;
            let ry_p = self.pivot_xy_mm[i][1] as f64 - mcy;
            p0_rot[i] = [
                r0[0][0] * rx_p + r0[0][1] * ry_p,
                r0[1][0] * rx_p + r0[1][1] * ry_p,
            ];
        }

        let mut tx = 0.0f64;
        let mut ty = 0.0f64;
        let mut yaw = 0.0f64;
        for _ in 0..12 {
            let (syaw, cyaw) = yaw.sin_cos();
            let mut a = [[0.0f64; 4]; 3];
            let mut max_err = 0.0f64;
            for i in 0..3 {
                let qx = cyaw * p0_rot[i][0] - syaw * p0_rot[i][1];
                let qy = syaw * p0_rot[i][0] + cyaw * p0_rot[i][1];
                let wx = mcx + qx + tx;
                let wy = mcy + qy + ty;
                let f = (wx - self.leadscrew_xy_mm[i][0] as f64) * p[i][0]
                    + (wy - self.leadscrew_xy_mm[i][1] as f64) * p[i][1];
                max_err = max_err.max(f.abs());
                a[i][0] = p[i][0];
                a[i][1] = p[i][1];
                a[i][2] = -qy * p[i][0] + qx * p[i][1];
                a[i][3] = -f;
            }
            if max_err < 1.0e-10 {
                break;
            }
            // Gaussian elimination with partial pivoting
            let mut singular = false;
            for col in 0..3 {
                let mut best_row = col;
                let mut best_val = a[col][col].abs();
                for row in (col + 1)..3 {
                    if a[row][col].abs() > best_val {
                        best_val = a[row][col].abs();
                        best_row = row;
                    }
                }
                if best_val < 1.0e-12 {
                    singular = true;
                    break;
                }
                if best_row != col {
                    a.swap(col, best_row);
                }
                let piv = a[col][col];
                for row in (col + 1)..3 {
                    let fac = a[row][col] / piv;
                    for c in col..4 {
                        a[row][c] -= fac * a[col][c];
                    }
                }
            }
            if singular {
                break;
            }
            let mut delta = [0.0f64; 3];
            for r in (0..3).rev() {
                let mut rhs = a[r][3];
                for c in (r + 1)..3 {
                    rhs -= a[r][c] * delta[c];
                }
                delta[r] = rhs / a[r][r];
            }
            tx += delta[0];
            ty += delta[1];
            yaw += delta[2];
        }

        let (syaw, cyaw) = yaw.sin_cos();
        let mut rail_pos_mm = [0.0f32; 3];
        let mut min_rail_margin_mm = f32::INFINITY;
        for i in 0..3 {
            let qx = cyaw * p0_rot[i][0] - syaw * p0_rot[i][1];
            let qy = syaw * p0_rot[i][0] + cyaw * p0_rot[i][1];
            let wx = mcx + qx + tx;
            let wy = mcy + qy + ty;
            let s = ((wx - self.leadscrew_xy_mm[i][0] as f64) * u[i][0]
                + (wy - self.leadscrew_xy_mm[i][1] as f64) * u[i][1]) as f32;
            rail_pos_mm[i] = s;
            let m = (s - self.rail_stroke_min_mm[i]).min(self.rail_stroke_max_mm[i] - s);
            min_rail_margin_mm = min_rail_margin_mm.min(m);
        }

        let bearing_ok = compound_tilt_deg <= self.max_bearing_tilt_deg + 1.0e-3;
        let rails_ok = min_rail_margin_mm >= -1.0e-3;
        let z_stroke_ok = actuator_z_mm.iter().all(|&z| {
            z >= -self.z_actuator_down_max_mm - 1.0e-3 && z <= self.z_actuator_up_max_mm + 1.0e-3
        });

        MaxwellPoseSolution {
            actuator_z_mm,
            rail_pos_mm,
            min_rail_margin_mm,
            compound_tilt_deg,
            bed_xy_shift_mm: [tx as f32, ty as f32],
            bed_yaw_deg: yaw.to_degrees() as f32,
            bearing_ok,
            rails_ok,
            z_stroke_ok,
        }
    }

    /// Evaluates the instantaneous maximum tilt angular rate (`deg/s`) at nozzle position `p_bed`
    /// and tilt `(rx_deg, ry_deg)` when rotating the bed normal around horizontal axis `azimuth_rad`
    /// (`0` = pitch around `+X`, `pi/2` = roll around `+Y`), constrained by `max_z_speed_mms`.
    pub fn derived_angular_rate_at(
        &self,
        p_bed: Vec3,
        rx_deg: f32,
        ry_deg: f32,
        azimuth_rad: f32,
    ) -> f32 {
        let rx = rx_deg.to_radians();
        let ry = ry_deg.to_radians();
        let n0 = Vec3::new(-ry.sin(), rx.sin() * ry.cos(), rx.cos() * ry.cos())
            .try_normalize()
            .unwrap_or(Vec3::Z);
        let axis = Vec3::new(azimuth_rad.cos(), azimuth_rad.sin(), 0.0)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let dtheta_deg = 0.01f32;
        let dtheta_rad = dtheta_deg.to_radians();
        let n1 = (Quat::from_axis_angle(axis, dtheta_rad) * n0)
            .try_normalize()
            .unwrap_or(Vec3::Z);
        let z0 = self.actuator_z_mm_for_nozzle_axis(p_bed, n0);
        let z1 = self.actuator_z_mm_for_nozzle_axis(p_bed, n1);
        let max_dz = (0..3)
            .map(|i| (z1[i] - z0[i]).abs())
            .fold(0.0f32, f32::max);
        if max_dz <= 1.0e-8 {
            720.0
        } else {
            (dtheta_deg * self.max_z_speed_mms.max(1.0) / max_dz).min(720.0)
        }
    }

    /// Computes flat `0°` derived angular rates (`deg/s`) at bed center and at the 4 bed corners
    /// across all `360°` tilt directions (`bed_width_x`, `bed_depth_y` in mm).
    pub fn derived_angular_rate_summary(
        &self,
        bed_width_x: f32,
        bed_depth_y: f32,
    ) -> MaxwellDerivedRateSummary {
        let hx = 0.5 * bed_width_x.max(10.0);
        let hy = 0.5 * bed_depth_y.max(10.0);
        let mut center_min = f32::INFINITY;
        let mut center_max = 0.0f32;
        let mut corner_min = f32::INFINITY;
        let mut corner_max = 0.0f32;
        let corners = [
            Vec3::new(-hx, -hy, 0.0),
            Vec3::new(hx, -hy, 0.0),
            Vec3::new(-hx, hy, 0.0),
            Vec3::new(hx, hy, 0.0),
        ];

        for deg_idx in 0..36 {
            let az = ((deg_idx as f32) * 10.0).to_radians();
            let rc = self.derived_angular_rate_at(Vec3::ZERO, 0.0, 0.0, az);
            center_min = center_min.min(rc);
            center_max = center_max.max(rc);
            for &c in &corners {
                let r_corner = self.derived_angular_rate_at(c, 0.0, 0.0, az);
                corner_min = corner_min.min(r_corner);
                corner_max = corner_max.max(r_corner);
            }
        }

        MaxwellDerivedRateSummary {
            center_min_deg_s: center_min,
            center_max_deg_s: center_max,
            corner_min_deg_s: corner_min,
            corner_max_deg_s: corner_max,
            pure_pitch_center_deg_s: self.derived_angular_rate_at(Vec3::ZERO, 0.0, 0.0, 0.0),
            pure_roll_center_deg_s: self.derived_angular_rate_at(
                Vec3::ZERO,
                0.0,
                0.0,
                std::f32::consts::FRAC_PI_2,
            ),
        }
    }
}

const fn default_orientation_relaxation_strength() -> f32 {
    1.0
}

const fn default_orientation_relaxation_max_dev_deg() -> f32 {
    18.0
}

/// Multi-axis machine kinematics state in bed coordinates (6-axis robot arm nozzle
/// orientation & 5-axis tilting build plate gravity orientation).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineKinematicsConfig {
    /// Active G-code kinematics mode (`ThreeAxis`, `FiveAxisTiltingBedAB`, or `FiveAxisBC`).
    pub kinematics_mode: FiveAxisKinematicsMode,
    /// Unit vector pointing opposite to the nozzle discharge direction in bed coordinates.
    /// Currently defaults to `[0.0, 0.0, 1.0]` (parallel to +Z), but will vary dynamically.
    pub nozzle_axis_bed: [f32; 3],
    /// Unit vector pointing in the direction of gravity in bed coordinates.
    /// Defaults to `[0.0, 0.0, -1.0]`, and rotates as the machine tilts the bed.
    pub gravity_direction_bed: [f32; 3],
    /// Bed tilt around the bed X axis (degrees) for 5-axis bed-tilt kinematics (`A` axis).
    pub bed_tilt_rx_deg: f32,
    /// Bed tilt around the bed Y axis (degrees) for 5-axis bed-tilt kinematics (`B` axis).
    pub bed_tilt_ry_deg: f32,
    /// Minimum allowed `A` tilt angle around X (degrees) for `FiveAxisTiltingBedAB`.
    pub a_min_deg: f32,
    /// Maximum allowed `A` tilt angle around X (degrees) for `FiveAxisTiltingBedAB`.
    pub a_max_deg: f32,
    /// Invert the sign of the emitted `A` tilt axis (`FiveAxisTiltingBedAB`).
    pub invert_a: bool,
    /// Maximum angular speed of the `A` tilt axis (`deg/s`).
    pub max_a_speed_deg_s: f32,
    /// Maximum angular acceleration of the `A` tilt axis (`deg/s²`).
    pub a_accel_deg_s2: f32,
    /// Minimum allowed `B` polar/Y tilt angle (degrees). Set `< 0.0` (e.g. `-45.0` or `-60.0`) if `B` can tilt bilaterally.
    pub b_min_deg: f32,
    /// Maximum allowed `B` polar/Y tilt angle (degrees, e.g. `45.0` or `60.0`).
    pub b_max_deg: f32,
    /// Whether the `C` rotary axis can rotate continuously past `±180°` without cable wind-up.
    /// When `false`, `C` wraps within `[-180°, +180°]`.
    pub c_continuous: bool,
    /// Invert the sign of the emitted `B` tilt axis.
    pub invert_b: bool,
    /// Invert the sign of the emitted `C` rotary axis.
    pub invert_c: bool,
    /// Zero-reference angular offset added to `C` (degrees). At `C = c_zero_offset_deg` and `B > 0`,
    /// the nozzle axis tilts toward `+X` in bed coordinates.
    pub c_zero_offset_deg: f32,
    /// Maximum angular speed of the `B` tilt axis (`deg/s`).
    pub max_b_speed_deg_s: f32,
    /// Maximum angular speed of the `C` rotary axis (`deg/s`).
    pub max_c_speed_deg_s: f32,
    /// Maximum angular acceleration of the `B` tilt axis (`deg/s²`).
    pub b_accel_deg_s2: f32,
    /// Maximum angular acceleration of the `C` rotary axis (`deg/s²`).
    pub c_accel_deg_s2: f32,
    /// Arc-length smoothing window (mm) applied to toolpath nozzle axes before 5-axis IK.
    pub orientation_smoothing_window_mm: f32,
    /// Relax nozzle-to-isosurface orientation matching on inner walls and internal
    /// (non-outer-surface) infill to reduce rotary throttling on 5-axis machines.
    #[serde(default = "default_true_bool_cfg")]
    pub relax_infill_orientation: bool,
    /// Relaxation strength in `[0.0, 1.0]` scaling mean-orientation blend and taut-string slack.
    #[serde(default = "default_orientation_relaxation_strength")]
    pub orientation_relaxation_strength: f32,
    /// Upper cap (degrees) on angular deviation from the solved local nozzle axis when relaxing.
    /// Always further bounded by the active tool's clearance slope limit and bed-safe tilt envelope.
    #[serde(default = "default_orientation_relaxation_max_dev_deg")]
    pub orientation_relaxation_max_dev_deg: f32,
    /// Whether the physical rotary axes tilt the build plate relative to world gravity,
    /// dynamically rotating `gravity_direction_bed` with `(A, B)` or `(B, C)` per AGENTS.md Rule 2.
    pub bed_tilts_with_b: bool,
    /// Tilt angular rate/acceleration model for `FiveAxisTiltingBedAB` (`DirectAngular` vs `ThreePointMaxwell`).
    pub bed_tilt_rate_model: BedTiltRateModel,
    /// Three-point Maxwell bed-tilt coupling geometry & linear Z-actuator limits.
    pub maxwell_coupling: MaxwellCouplingConfig,
    /// Emit `G93` inverse-time feedrates (`F = 60 / dt_sec`) on synchronized 5-axis moves
    /// instead of `G94` units-per-minute feedrates.
    pub use_inverse_time_feedrate_g93: bool,
    /// Whether to draw the active tool's nozzle frame, XZ clearance profile, and gravity
    /// vector gizmo in the 3D viewport.
    pub show_nozzle_clearance_gizmo: bool,
}

impl Default for MachineKinematicsConfig {
    fn default() -> Self {
        Self {
            kinematics_mode: FiveAxisKinematicsMode::ThreeAxis,
            nozzle_axis_bed: [0.0, 0.0, 1.0],
            gravity_direction_bed: [0.0, 0.0, -1.0],
            bed_tilt_rx_deg: 0.0,
            bed_tilt_ry_deg: 0.0,
            a_min_deg: -45.0,
            a_max_deg: 45.0,
            invert_a: false,
            max_a_speed_deg_s: 60.0,
            a_accel_deg_s2: 300.0,
            b_min_deg: 0.0,
            b_max_deg: 60.0,
            c_continuous: true,
            invert_b: false,
            invert_c: false,
            c_zero_offset_deg: 0.0,
            max_b_speed_deg_s: 60.0,
            max_c_speed_deg_s: 120.0,
            b_accel_deg_s2: 300.0,
            c_accel_deg_s2: 600.0,
            orientation_smoothing_window_mm: 2.5,
            relax_infill_orientation: true,
            orientation_relaxation_strength: 1.0,
            orientation_relaxation_max_dev_deg: 18.0,
            bed_tilts_with_b: true,
            bed_tilt_rate_model: BedTiltRateModel::DirectAngular,
            maxwell_coupling: MaxwellCouplingConfig::default(),
            use_inverse_time_feedrate_g93: false,
            show_nozzle_clearance_gizmo: false,
        }
    }
}

/// Wraps an angle in degrees into `(-180.0, 180.0]`.
#[inline]
pub fn wrap_deg_180(deg: f32) -> f32 {
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a <= -180.0 {
        a += 360.0;
    }
    a
}

impl MachineKinematicsConfig {
    pub fn sanitize(&mut self) {
        self.a_min_deg = self.a_min_deg.clamp(-120.0, 0.0);
        self.a_max_deg = self.a_max_deg.clamp(0.0, 120.0);
        if self.a_max_deg < self.a_min_deg {
            std::mem::swap(&mut self.a_min_deg, &mut self.a_max_deg);
        }
        self.max_a_speed_deg_s = self.max_a_speed_deg_s.clamp(1.0, 720.0);
        self.a_accel_deg_s2 = self.a_accel_deg_s2.clamp(10.0, 20000.0);
        self.b_min_deg = self.b_min_deg.clamp(-120.0, 0.0);
        self.b_max_deg = self.b_max_deg.clamp(0.0, 120.0);
        if self.b_max_deg < self.b_min_deg {
            std::mem::swap(&mut self.b_min_deg, &mut self.b_max_deg);
        }
        self.c_zero_offset_deg = wrap_deg_180(self.c_zero_offset_deg);
        self.max_b_speed_deg_s = self.max_b_speed_deg_s.clamp(1.0, 720.0);
        self.max_c_speed_deg_s = self.max_c_speed_deg_s.clamp(1.0, 1440.0);
        self.b_accel_deg_s2 = self.b_accel_deg_s2.clamp(10.0, 20000.0);
        self.c_accel_deg_s2 = self.c_accel_deg_s2.clamp(10.0, 40000.0);
        self.orientation_smoothing_window_mm =
            self.orientation_smoothing_window_mm.clamp(0.0, 25.0);
        self.orientation_relaxation_strength =
            self.orientation_relaxation_strength.clamp(0.0, 1.0);
        self.orientation_relaxation_max_dev_deg =
            self.orientation_relaxation_max_dev_deg.clamp(0.0, 45.0);
        self.maxwell_coupling.sanitize();
    }

    /// Returns `true` when 5-axis A/B bed tilting with the 3-point Maxwell coupling model is active.
    #[inline]
    pub fn is_maxwell_bed_active(&self) -> bool {
        self.kinematics_mode == FiveAxisKinematicsMode::FiveAxisTiltingBedAB
            && self.bed_tilt_rate_model == BedTiltRateModel::ThreePointMaxwell
    }

    /// Solves the 3-point Maxwell coupling pose at `(p_bed, a_deg, b_deg)`, applying `invert_a`/`invert_b`.
    pub fn solve_maxwell_pose(&self, p_bed: Vec3, a_deg: f32, b_deg: f32) -> MaxwellPoseSolution {
        let rx_deg = if self.invert_a { -a_deg } else { a_deg };
        let ry_deg = if self.invert_b { -b_deg } else { b_deg };
        self.maxwell_coupling.solve_pose(p_bed, rx_deg, ry_deg)
    }

    /// Bounds tilting-bed `(a_deg, b_deg)` at `p_bed` against spherical bearing cone, radial MGN9
    /// rail travel, and vertical Z actuator stroke limits.
    pub fn clamp_ab_to_maxwell_limits(
        &self,
        p_bed: Vec3,
        a_deg: f32,
        b_deg: f32,
    ) -> (f32, f32, MaxwellPoseSolution, MaxwellClampFlags) {
        let mut flags = MaxwellClampFlags::default();
        let raw_axis = self.ab_deg_to_nozzle_axis(a_deg, b_deg);
        let raw_cone_deg = raw_axis.z.clamp(-1.0, 1.0).acos().to_degrees();
        let max_cone = self.maxwell_coupling.max_bearing_tilt_deg.clamp(1.0, 85.0);
        let (a_cone, b_cone) = if raw_cone_deg > max_cone + 1.0e-3 {
            flags.bearing_clamped = true;
            let (ac, bc, _) = self.nozzle_axis_to_ab_deg(raw_axis, max_cone);
            (ac, bc)
        } else {
            (a_deg, b_deg)
        };

        let sol = self.solve_maxwell_pose(p_bed, a_cone, b_cone);
        if sol.rails_ok && sol.z_stroke_ok {
            return (a_cone, b_cone, sol, flags);
        }

        flags.rail_clamped = !sol.rails_ok;
        flags.z_stroke_clamped = !sol.z_stroke_ok;

        let sol0 = self.solve_maxwell_pose(p_bed, 0.0, 0.0);
        if !sol0.z_stroke_ok {
            flags.z_stroke_unreachable = true;
            return (0.0, 0.0, sol0, flags);
        }

        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        let mut best_sol = sol0;
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let cand = self.solve_maxwell_pose(p_bed, mid * a_cone, mid * b_cone);
            if cand.bearing_ok && cand.rails_ok && cand.z_stroke_ok {
                lo = mid;
                best_sol = cand;
            } else {
                hi = mid;
            }
        }
        (lo * a_cone, lo * b_cone, best_sol, flags)
    }

    /// Returns `true` when the active kinematics mode physically tilts the build plate relative to
    /// world gravity so that $\hat{\mathbf{g}}_{\text{bed}} = -\hat{\mathbf{z}}_{\text{nozzle}}$
    /// dynamically tracks the instantaneous rotary axes (`AGENTS.md` Rule 2).
    pub const fn gravity_couples_to_bed_tilt(&self) -> bool {
        match self.kinematics_mode {
            FiveAxisKinematicsMode::ThreeAxis => false,
            FiveAxisKinematicsMode::FiveAxisTiltingBedAB => true,
            FiveAxisKinematicsMode::FiveAxisBC => self.bed_tilts_with_b,
        }
    }

    /// Updates `gravity_direction_bed` (and `nozzle_axis_bed`, since the gantry remains stationary in the
    /// world frame while the bed tilts underneath it) from the 5-axis bed tilt angles (`bed_tilt_rx_deg`, `bed_tilt_ry_deg`).
    /// When the bed tilts by $R_{\text{bed}}$, the world gravity vector $(0, 0, -1)$ expressed in
    /// bed coordinates becomes $R_{\text{bed}}^{-1} (0, 0, -1)$, and the world-vertical gantry nozzle axis
    /// $(0, 0, 1)$ expressed in bed coordinates becomes $R_{\text{bed}}^{-1} (0, 0, 1) = -\hat{\mathbf{g}}_{\text{bed}}$.
    pub fn update_gravity_from_bed_tilt(&mut self) {
        let rx = self.bed_tilt_rx_deg.to_radians();
        let ry = self.bed_tilt_ry_deg.to_radians();
        let bed_rot = Quat::from_euler(EulerRot::XYZ, rx, ry, 0.0);
        let g_bed = (bed_rot.inverse() * (-Vec3::Z)).normalize_or_zero();
        let g = if g_bed.length_squared() > 0.5 {
            g_bed
        } else {
            -Vec3::Z
        };
        self.gravity_direction_bed = g.to_array();
        self.nozzle_axis_bed = (-g).to_array();
    }

    /// Maps a target unit nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}} = (n_x, n_y, n_z)$ in bed coordinates
    /// to `(a_deg, b_deg, clamped_nozzle_axis_bed)` for a `FiveAxisTiltingBedAB` (`X Y Z A B`) machine.
    ///
    /// On a tilting-bed printer (`R_bed = R_x(A) * R_y(B)`), the world-vertical nozzle expressed in bed
    /// coordinates is $R_{\text{bed}}^{-1}(0, 0, 1) = (-\sin B,\; \sin A \cos B,\; \cos A \cos B)$,
    /// and world gravity $(0, 0, -1)$ in bed coordinates is $-\hat{\mathbf{z}}_{\text{nozzle}}$.
    pub fn nozzle_axis_to_ab_deg(
        &self,
        nozzle_axis_bed: Vec3,
        max_tool_tilt_deg: f32,
    ) -> (f32, f32, Vec3) {
        let mut n = nozzle_axis_bed.try_normalize().unwrap_or(Vec3::Z);
        if n.z < 0.0 {
            n = Vec3::new(n.x, n.y, 0.0).try_normalize().unwrap_or(Vec3::Z);
        }
        // Clamp overall cone angle against max_tool_tilt_deg first
        let max_cone_deg = max_tool_tilt_deg.clamp(0.0, 85.0);
        let raw_cone_deg = n.z.clamp(-1.0, 1.0).acos().to_degrees();
        if raw_cone_deg > max_cone_deg && raw_cone_deg > 1.0e-4 {
            let target_rad = max_cone_deg.to_radians();
            let r_xy = (n.x * n.x + n.y * n.y).sqrt().max(1.0e-6);
            let s = target_rad.sin() / r_xy;
            n = Vec3::new(n.x * s, n.y * s, target_rad.cos()).normalize_or_zero();
        }

        // Exact Euler XYZ bed-tilt inverse kinematics:
        // n_x = -sin(ry), n_y = sin(rx) * cos(ry), n_z = cos(rx) * cos(ry)
        let ry_deg = (-n.x).clamp(-1.0, 1.0).asin().to_degrees();
        let rx_deg = n.y.atan2(n.z.max(1.0e-5)).to_degrees();

        let a_raw = if self.invert_a { -rx_deg } else { rx_deg };
        let b_raw = if self.invert_b { -ry_deg } else { ry_deg };

        let a_clamped = a_raw.clamp(self.a_min_deg, self.a_max_deg);
        let b_clamped = b_raw.clamp(self.b_min_deg, self.b_max_deg);
        let clamped_axis = self.ab_deg_to_nozzle_axis(a_clamped, b_clamped);
        (a_clamped, b_clamped, clamped_axis)
    }

    /// Forward kinematics for `FiveAxisTiltingBedAB`: maps `(a_deg, b_deg)` bed-tilt angles to the
    /// unit nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$ in bed coordinates.
    pub fn ab_deg_to_nozzle_axis(&self, a_deg: f32, b_deg: f32) -> Vec3 {
        let rx_deg = if self.invert_a { -a_deg } else { a_deg };
        let ry_deg = if self.invert_b { -b_deg } else { b_deg };
        let rx = rx_deg.to_radians();
        let ry = ry_deg.to_radians();
        let (sin_x, cos_x) = rx.sin_cos();
        let (sin_y, cos_y) = ry.sin_cos();
        Vec3::new(-sin_y, sin_x * cos_y, cos_x * cos_y)
            .try_normalize()
            .unwrap_or(Vec3::Z)
    }

    /// Unified 5-axis inverse kinematics: maps a target unit nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$
    /// in bed coordinates to the active machine's two rotary coordinates `(rot1_deg, rot2_deg, clamped_nozzle_axis_bed)`:
    /// - For `FiveAxisTiltingBedAB`: returns `(a_deg, b_deg, clamped_axis)`.
    /// - For `FiveAxisBC` (or `ThreeAxis`): returns `(b_deg, c_deg, clamped_axis)`.
    pub fn nozzle_axis_to_bc_deg(
        &self,
        nozzle_axis_bed: Vec3,
        prev_b_deg: f32,
        prev_c_deg: f32,
        max_tool_tilt_deg: f32,
    ) -> (f32, f32, Vec3) {
        if self.kinematics_mode == FiveAxisKinematicsMode::FiveAxisTiltingBedAB {
            return self.nozzle_axis_to_ab_deg(nozzle_axis_bed, max_tool_tilt_deg);
        }
        let mut n = nozzle_axis_bed.try_normalize().unwrap_or(Vec3::Z);
        if n.z < 0.0 {
            n = Vec3::new(n.x, n.y, 0.0).try_normalize().unwrap_or(Vec3::Z);
        }

        let max_machine_tilt = self.b_min_deg.abs().max(self.b_max_deg.abs());
        let allowed_tilt_deg = max_tool_tilt_deg.max(0.0).min(max_machine_tilt);
        let raw_tilt_rad = n.z.clamp(-1.0, 1.0).acos();
        let raw_tilt_deg = raw_tilt_rad.to_degrees();
        let clamped_tilt_deg = raw_tilt_deg.min(allowed_tilt_deg);

        let r_xy = (n.x * n.x + n.y * n.y).sqrt();
        // Zenith singularity threshold: 0.25 degrees (~0.00436 rad)
        const ZENITH_EPS_DEG: f32 = 0.25;
        if clamped_tilt_deg < ZENITH_EPS_DEG || r_xy < 1.0e-4 {
            return (0.0, prev_c_deg, Vec3::Z);
        }

        let phi_rad = n.y.atan2(n.x);
        let phi_deg = phi_rad.to_degrees();
        let c_base = if self.invert_c { -phi_deg } else { phi_deg } + self.c_zero_offset_deg;
        let b_pos = if self.invert_b {
            -clamped_tilt_deg
        } else {
            clamped_tilt_deg
        };

        let resolve_c = |target_c: f32| -> f32 {
            if self.c_continuous {
                prev_c_deg + wrap_deg_180(target_c - prev_c_deg)
            } else {
                wrap_deg_180(target_c)
            }
        };

        // Candidate 1: (+b_pos, c_base)
        // Candidate 2: (-b_pos, c_base + 180)
        let candidates = [(b_pos, c_base), (-b_pos, c_base + 180.0)];
        let mut best: Option<(f32, f32, f32)> = None;
        for (b_cand, c_cand_raw) in candidates {
            if b_cand >= self.b_min_deg - 1.0e-3 && b_cand <= self.b_max_deg + 1.0e-3 {
                let b_clamped = b_cand.clamp(self.b_min_deg, self.b_max_deg);
                let c_resolved = resolve_c(c_cand_raw);
                let cost = (b_clamped - prev_b_deg).abs() + 0.5 * (c_resolved - prev_c_deg).abs();
                if best.map_or(true, |(_, _, best_cost)| cost < best_cost) {
                    best = Some((b_clamped, c_resolved, cost));
                }
            }
        }

        let (b_final, c_final) = match best {
            Some((b, c, _)) => (b, c),
            None => {
                let b_clamped = b_pos.clamp(self.b_min_deg, self.b_max_deg);
                (b_clamped, resolve_c(c_base))
            }
        };

        let clamped_axis = self.bc_deg_to_nozzle_axis(b_final, c_final);
        (b_final, c_final, clamped_axis)
    }

    /// Forward kinematics: maps `(rot1_deg, rot2_deg)` rotary angles (`(A, B)` for `FiveAxisTiltingBedAB`
    /// or `(B, C)` for `FiveAxisBC`) back to the unit nozzle axis $\hat{\mathbf{z}}_{\text{nozzle}}$ in bed coordinates.
    pub fn bc_deg_to_nozzle_axis(&self, b_deg: f32, c_deg: f32) -> Vec3 {
        if self.kinematics_mode == FiveAxisKinematicsMode::FiveAxisTiltingBedAB {
            return self.ab_deg_to_nozzle_axis(b_deg, c_deg);
        }
        let theta_deg = if self.invert_b { -b_deg } else { b_deg };
        let phi_deg = if self.invert_c {
            -(c_deg - self.c_zero_offset_deg)
        } else {
            c_deg - self.c_zero_offset_deg
        };
        let theta = theta_deg.to_radians();
        let phi = phi_deg.to_radians();
        let (sin_t, cos_t) = theta.sin_cos();
        let (sin_p, cos_p) = phi.sin_cos();
        Vec3::new(sin_t * cos_p, sin_t * sin_p, cos_t)
            .try_normalize()
            .unwrap_or(Vec3::Z)
    }

    /// Computes the unit gravity direction vector $\hat{\mathbf{g}}_{\text{bed}}$ in bed coordinates
    /// for a given `(rot1_deg, rot2_deg)` posture (`(A, B)` for `FiveAxisTiltingBedAB` or `(B, C)` for
    /// `FiveAxisBC`), respecting bed-tilt gravity coupling (`AGENTS.md` Rule 2).
    pub fn gravity_bed_at_bc(&self, b_deg: f32, c_deg: f32) -> Vec3 {
        if self.gravity_couples_to_bed_tilt() {
            -self.bc_deg_to_nozzle_axis(b_deg, c_deg)
        } else {
            self.query_gravity_bed(Vec3::ZERO)
        }
    }

    /// Queries the nozzle's local orthonormal frame at `position_bed` moving along `travel_dir_bed`.
    pub fn query_nozzle_frame(&self, _position_bed: Vec3, travel_dir_bed: Vec3) -> NozzleFrame {
        let axis = Vec3::from_array(self.nozzle_axis_bed);
        NozzleFrame::from_nozzle_and_travel(axis, travel_dir_bed)
    }

    /// Queries the unit gravity direction vector in bed coordinates at `position_bed`.
    pub fn query_gravity_bed(&self, _position_bed: Vec3) -> Vec3 {
        Vec3::from_array(self.gravity_direction_bed)
            .try_normalize()
            .unwrap_or(-Vec3::Z)
    }
}

/// Ordering strategy for multiple walls within an island on a layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WallPrintOrder {
    /// Prints inner walls `[n-1 .. 2]`, then outer wall `0`, then backing inner wall `1`
    /// so the outer wall sets before backing pressure is applied.
    #[default]
    InnerOuterInner,
    /// Prints outer wall `0` first, followed by inner walls `1 .. n`.
    OutsideIn,
}

impl WallPrintOrder {
    pub const ALL: [Self; 2] = [Self::InnerOuterInner, Self::OutsideIn];

    pub fn label(self) -> &'static str {
        match self {
            Self::InnerOuterInner => "Inner -> Outer -> Backing (In-Out-In)",
            Self::OutsideIn => "Outside -> In",
        }
    }
}

/// Multi-object plate printing sequence strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrintSequenceMode {
    /// Clearance-bounded leapfrog interleaving (default): prints each object continuously
    /// until reaching the toolhead/gantry safe height lead ahead of the lowest unfinished
    /// neighbor (or an optional cooling hop), then hops once and leapfrogs past it.
    #[default]
    AdaptiveChunked,
    /// Elevation-synchronized layer interleaving along `up_bed = -gravity_bed`, visiting
    /// objects in serpentine nearest-neighbor order with tool-continuity preference.
    ByLayer,
    /// Prints each object completely from base to top (ordered low-to-high) with
    /// obstacle-aware inter-object Z-hops.
    Sequential,
}

impl PrintSequenceMode {
    pub const ALL: [Self; 3] = [Self::AdaptiveChunked, Self::ByLayer, Self::Sequential];

    pub fn label(self) -> &'static str {
        match self {
            Self::AdaptiveChunked => "Adaptive Chunked (Clearance-Bounded Leapfrog)",
            Self::ByLayer => "By Layer (Elevation-Synchronized Interleaved)",
            Self::Sequential => "By Object (Sequential Low-to-High)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::AdaptiveChunked => "Adaptive Chunked",
            Self::ByLayer => "By Layer",
            Self::Sequential => "By Object (Sequential)",
        }
    }
}

/// Configuration for toolpath-to-Gcode kinematic planning, flow/rheology compensation,
/// dynamic Pressure Advance, retractions, and start/end G-code templates.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GcodeProcessConfig {
    /// Target firmware G-code dialect (`Klipper` or `RepRapFirmware`).
    pub gcode_dialect: GcodeDialect,
    /// Heated bed target temperature (°C).
    pub bed_temperature_celsius: f32,
    /// Filament material type identifier (e.g., `"PLA"`, `"PETG"`, `"ABS"`, `"ASA"`, `"TPU"`, `"PA-CF"`).
    pub filament_type: String,
    /// Raw filament diameter (mm), typically `1.75` or `2.85`.
    pub filament_diameter_mm: f32,
    /// Filament bulk density (g/cm³), e.g., `1.24` for PLA, `1.27` for PETG, `1.04` for ABS.
    pub filament_density_g_cm3: f32,
    /// Global extrusion flow multiplier (`0.5..=1.5`).
    pub extrusion_multiplier: f32,
    /// First-layer extrusion multiplier (`0.7..=1.5`).
    pub first_layer_flow_multiplier: f32,
    /// Wall printing order (`InnerOuterInner` or `OutsideIn`).
    pub wall_print_order: WallPrintOrder,
    /// Multi-object build-plate print sequence mode (`AdaptiveChunked`, `ByLayer`, or `Sequential`).
    pub print_sequence_mode: PrintSequenceMode,
    /// Maximum vertical height lead (mm) before an X-gantry crossbar collides with an unfinished
    /// taller/lower neighbor (`0.0` = unlimited, e.g. for a 6-axis robot arm without a crossbar).
    pub gantry_clearance_z_mm: f32,
    /// In `AdaptiveChunked` mode, hop early to another eligible object when a non-first layer's
    /// estimated print duration is shorter than `target_layer_cooling_time_s`.
    pub interleave_cooling_hop: bool,
    /// Optional cap (mm) on a single continuous chunk height in `AdaptiveChunked` mode
    /// (`0.0` = automatic clearance-limited chunk height).
    pub max_chunk_height_mm: f32,
    /// When `false` (default for rectangular beds), G-code XY coordinates place `(0, 0)` at the
    /// front-left corner of the bed (`[0..width_x, 0..depth_y]`). When `true`, `(0, 0)` is at bed center.
    pub gcode_origin_at_bed_center: bool,
    /// Emit Klipper `[exclude_object]` commands (`EXCLUDE_OBJECT_DEFINE`, `EXCLUDE_OBJECT_START`, `EXCLUDE_OBJECT_END`).
    pub emit_exclude_object: bool,
    /// Embed base64-encoded PNG preview thumbnails (`32x32` and `300x300`) in the G-code header for Moonraker/Mainsail/Fluidd.
    pub emit_thumbnails: bool,

    // --- Linear Speeds (mm/s) ---
    pub first_layer_speed_mms: f32,
    pub outer_wall_speed_mms: f32,
    pub inner_wall_speed_mms: f32,
    pub solid_infill_speed_mms: f32,
    pub sparse_infill_speed_mms: f32,
    pub gap_fill_speed_mms: f32,
    pub bridge_speed_mms: f32,
    pub wave_overhang_speed_mms: f32,
    pub support_speed_mms: f32,
    pub support_interface_speed_mms: f32,
    pub travel_speed_mms: f32,
    pub z_hop_speed_mms: f32,

    // --- Accelerations (mm/s²) & Klipper Lookahead ---
    pub outer_wall_accel_mms2: f32,
    pub inner_wall_accel_mms2: f32,
    pub infill_accel_mms2: f32,
    pub travel_accel_mms2: f32,
    pub square_corner_velocity_mms: f32,
    pub minimum_cruise_ratio: f32,
    pub max_volumetric_flow_mm3s: f32,
    pub use_stepper_dynamics: bool,
    pub max_stepper_speed_mms: f32,
    pub z_travel_penalty: f32,

    // --- Seam, Scarf Joint, Wipe & Retraction ---
    pub enable_scarf_joint: bool,
    pub scarf_length_mm: f32,
    pub scarf_start_height_ratio: f32,
    pub seam_gap_mm: f32,
    pub pre_retract_taper_mm: f32,
    pub wipe_length_mm: f32,
    pub retract_length_mm: f32,
    pub retract_speed_mms: f32,
    pub min_travel_for_retract_mm: f32,
    pub z_hop_mm: f32,
    pub ooze_relaxation_extra_prime_mm: f32,
    pub ooze_relaxation_tau_s: f32,
    /// Estimated physical toolchange / MMU filament swap duration in seconds added per `T{id}` tool switch.
    pub tool_change_time_s: f32,
    /// Hop along `up_bed` (`z_nozzle`) to a clearance height above the highest so-far printed material before emitting `T{id}` toolchange.
    pub tool_change_hop_before: bool,
    /// After emitting `T{id}` toolchange, emit a travel move to the elevated approach position above the next chain start (same height as a hop) before descending to start extruding.
    pub tool_change_approach_after: bool,
    /// Multi-tool filament purge strategy after a toolchange (`Disabled`, `PurgeTowerOnly`, `PurgeIntoInfillThenTower`, `PurgeIntoInfillOnly`).
    pub purge_mode: PurgeMode,
    /// Minimum polymer volume ($\text{mm}^3$) to purge after each toolchange `T_old -> T_new`.
    pub min_purge_volume_mm3: f32,
    /// When `true` (default), automatically chooses the rectangular prism purge tower width and depth from `min_purge_volume_mm3` and target layer height.
    pub purge_tower_auto_dimensions: bool,
    /// Rectangular prism purge tower width along the bed U/X axis (mm) when `purge_tower_auto_dimensions` is `false`.
    pub purge_tower_width_mm: f32,
    /// Rectangular prism purge tower depth along the bed V/Y axis (mm) when `purge_tower_auto_dimensions` is `false`.
    pub purge_tower_depth_mm: f32,
    /// Print an outward bed-adhesion anchor brim around the purge tower base on its first deposited layer.
    pub purge_tower_brim: bool,
    /// When `true` (default), automatically places the purge tower outside the objects' bounding box on the build plate.
    /// When `false`, places the purge tower at `purge_tower_position_xy` in scene build-plate coordinates (mm).
    pub purge_tower_auto_position: bool,
    /// Center `(x_mm, y_mm)` of the rectangular-prism purge tower in scene build-plate coordinates (`(0, 0)` = bed center).
    pub purge_tower_position_xy: [f32; 2],

    // --- Bed Adhesion Brim & Lever-Arm / Curled-Corner Speed Governor ---
    /// Automatically generate a first-layer brim around narrow-footprint / high-lever-ratio parts
    /// when `brim_width_mm == 0.0` and $H_{\max} / W_{\text{base}} > 2.2$.
    pub enable_auto_brim: bool,
    /// Explicit outward first-layer brim width in mm (`0.0` = use auto-brim when enabled, `> 0.0` = fixed brim width).
    pub brim_width_mm: f32,
    /// Separation gap (mm) between the innermost brim loop and the first-layer outer wall for clean peel-off.
    pub brim_gap_mm: f32,
    /// Automatically calculate overturning lever arm relative to the bed contact footprint and local island width,
    /// slowing down speed and acceleration as height/cantilever ratio increases, especially near curled overhang corners.
    pub enable_lever_arm_slowdown: bool,
    /// Reference height-to-base-width lever ratio $\Lambda_{\text{ref}}$ above which progressive slowdown begins.
    pub lever_arm_reference_ratio: f32,
    /// Minimum speed and acceleration scaling fraction (`0.10..=1.0`) at high lever arm and curled-corner risk.
    pub lever_arm_min_speed_fraction: f32,

    // --- Non-Newtonian Rheology, Pressure Advance, Die Swell & Cooling ---
    pub enable_flat_nozzle_comp: bool,
    pub enable_corner_flow_comp: bool,
    pub corner_flow_comp_ratio: f32,
    pub enable_transient_pressure_comp: bool,
    pub transient_pressure_exponent: f32,
    pub transient_min_flow_multiplier: f32,
    /// Viscoelastic melt-chamber pressure relaxation time constant $\tau_{\text{melt}}$ (seconds)
    /// governing the exponential decay of stored melt-zone pressure across cross-section / flow step-downs.
    pub transient_pressure_tau_s: f32,
    pub enable_dynamic_pa: bool,
    pub enable_slicer_pa_subdivision: bool,
    pub pa_low_flow_s: f32,
    pub pa_high_flow_s: f32,
    pub pa_ref_low_flow_mm3s: f32,
    pub pa_ref_high_flow_mm3s: f32,
    #[serde(default)]
    pub use_pa_flow_table: bool,
    #[serde(default)]
    pub pa_flow_table: Vec<PaFlowPoint>,
    pub swell_low: f32,
    pub swell_high: f32,
    /// Additional extrusion multiplier for circular Bridge extrusions (applied on top of PA, die swell, etc.).
    pub bridge_flow_multiplier: f32,
    /// Additional extrusion multiplier for Wave Overhang extrusions (applied on top of overlap volume, PA, die swell, etc.).
    pub wave_overhang_flow_multiplier: f32,
    pub fan_speed_percent: f32,
    pub first_layer_fan_speed_percent: f32,
    pub disable_fan_first_layers: u32,
    /// Part cooling fan speed (%) specifically for circular Bridge extrusions.
    pub bridge_fan_speed_percent: f32,
    /// Part cooling fan speed (%) specifically for Wave Overhang extrusions.
    pub wave_overhang_fan_speed_percent: f32,
    /// Dynamically modulate part cooling fan speed around `fan_speed_percent` to match volumetric
    /// extrusion heat flux, residence time inside the cooling duct airflow, layer return time, and overhang curl risk.
    pub enable_dynamic_fan_speed: bool,
    /// Minimum part cooling fan speed (%) on low-flow, well-supported structural segments when dynamic fan is enabled.
    pub min_fan_speed_percent: f32,
    /// Maximum part cooling fan speed (%) when boosting airflow for high volumetric heat flux, short duct residence time, short layer time, or curled corners.
    pub max_fan_speed_percent: f32,
    /// Target minimum layer cooling return time (seconds) below which dynamic fan duty cycle is progressively boosted.
    pub target_layer_cooling_time_s: f32,

    // --- Start & End G-code Templates ---
    pub start_gcode_template: String,
    pub end_gcode_template: String,
}

impl Default for GcodeProcessConfig {
    fn default() -> Self {
        Self {
            gcode_dialect: GcodeDialect::Klipper,
            bed_temperature_celsius: 60.0,
            filament_type: "PLA".to_string(),
            filament_diameter_mm: 1.75,
            filament_density_g_cm3: 1.24,
            extrusion_multiplier: 1.0,
            first_layer_flow_multiplier: 1.02,
            wall_print_order: WallPrintOrder::InnerOuterInner,
            print_sequence_mode: PrintSequenceMode::AdaptiveChunked,
            gantry_clearance_z_mm: 35.0,
            interleave_cooling_hop: true,
            max_chunk_height_mm: 0.0,
            gcode_origin_at_bed_center: false,
            emit_exclude_object: true,
            emit_thumbnails: true,
            first_layer_speed_mms: 45.0,
            outer_wall_speed_mms: 65.0,
            inner_wall_speed_mms: 100.0,
            solid_infill_speed_mms: 130.0,
            sparse_infill_speed_mms: 160.0,
            gap_fill_speed_mms: 60.0,
            bridge_speed_mms: 35.0,
            wave_overhang_speed_mms: 30.0,
            support_speed_mms: 80.0,
            support_interface_speed_mms: 45.0,
            travel_speed_mms: 250.0,
            z_hop_speed_mms: 25.0,
            outer_wall_accel_mms2: 2500.0,
            inner_wall_accel_mms2: 4500.0,
            infill_accel_mms2: 6500.0,
            travel_accel_mms2: 9000.0,
            square_corner_velocity_mms: 5.0,
            minimum_cruise_ratio: 0.50,
            max_volumetric_flow_mm3s: 18.0,
            use_stepper_dynamics: true,
            max_stepper_speed_mms: 400.0,
            z_travel_penalty: 4.0,
            enable_scarf_joint: true,
            scarf_length_mm: 8.0,
            scarf_start_height_ratio: 0.12,
            seam_gap_mm: 0.06,
            pre_retract_taper_mm: 1.0,
            wipe_length_mm: 1.5,
            retract_length_mm: 0.80,
            retract_speed_mms: 45.0,
            min_travel_for_retract_mm: 1.50,
            z_hop_mm: 0.40,
            ooze_relaxation_extra_prime_mm: -0.02,
            ooze_relaxation_tau_s: 1.50,
            tool_change_time_s: 15.0,
            tool_change_hop_before: true,
            tool_change_approach_after: true,
            purge_mode: PurgeMode::Disabled,
            min_purge_volume_mm3: 45.0,
            purge_tower_auto_dimensions: true,
            purge_tower_width_mm: 22.0,
            purge_tower_depth_mm: 11.0,
            purge_tower_brim: true,
            purge_tower_auto_position: true,
            purge_tower_position_xy: [0.0, 55.0],
            enable_auto_brim: true,
            brim_width_mm: 0.0,
            brim_gap_mm: 0.10,
            enable_lever_arm_slowdown: true,
            lever_arm_reference_ratio: 2.0,
            lever_arm_min_speed_fraction: 0.28,
            enable_flat_nozzle_comp: true,
            enable_corner_flow_comp: true,
            corner_flow_comp_ratio: 0.85,
            enable_transient_pressure_comp: true,
            transient_pressure_exponent: 0.35,
            transient_min_flow_multiplier: 0.72,
            transient_pressure_tau_s: 0.25,
            enable_dynamic_pa: true,
            enable_slicer_pa_subdivision: false,
            pa_low_flow_s: 0.042,
            pa_high_flow_s: 0.024,
            pa_ref_low_flow_mm3s: 2.0,
            pa_ref_high_flow_mm3s: 14.0,
            use_pa_flow_table: false,
            pa_flow_table: Vec::new(),
            swell_low: 1.03,
            swell_high: 1.10,
            bridge_flow_multiplier: 0.95,
            wave_overhang_flow_multiplier: 1.00,
            fan_speed_percent: 100.0,
            first_layer_fan_speed_percent: 0.0,
            disable_fan_first_layers: 1,
            bridge_fan_speed_percent: 100.0,
            wave_overhang_fan_speed_percent: 100.0,
            enable_dynamic_fan_speed: true,
            min_fan_speed_percent: 20.0,
            max_fan_speed_percent: 100.0,
            target_layer_cooling_time_s: 10.0,
            start_gcode_template: concat!(
                "; --- Manifold2 Non-Planar Print Start ---\n",
                "; Print Bounds: X[{bbox_min_x}..{bbox_max_x}] Y[{bbox_min_y}..{bbox_max_y}] Z[{bbox_min_z}..{bbox_max_z}]\n",
                "G90 ; Absolute positioning\n",
                "M83 ; Relative extrusion\n",
                "M140 S{bed_temp} ; Set bed temperature\n",
                "M104 S{nozzle_temp} T{tool_id} ; Set nozzle temperature\n",
                "G28 ; Home all axes\n",
                "T{tool_id} ; Select active tool\n",
                "M190 S{bed_temp} ; Wait for bed temperature\n",
                "M109 S{nozzle_temp} T{tool_id} ; Wait for nozzle temperature\n",
                "G92 E0 ; Reset extruder"
            )
            .to_string(),
            end_gcode_template: concat!(
                "; --- Manifold2 Non-Planar Print End ---\n",
                "M400 ; Wait for moves to finish\n",
                "M104 S0 ; Turn off hotend\n",
                "M140 S0 ; Turn off bed\n",
                "M107 ; Turn off part cooling fan\n",
                "G28 X Y ; Park toolhead\n",
                "M84 ; Disable steppers"
            )
            .to_string(),
        }
    }
}

impl GcodeProcessConfig {
    pub fn sanitize(&mut self) {
        self.bed_temperature_celsius = self.bed_temperature_celsius.clamp(0.0, 150.0);
        if self.filament_type.trim().is_empty() {
            self.filament_type = "PLA".to_string();
        }
        self.filament_diameter_mm = self.filament_diameter_mm.clamp(1.0, 3.5);
        self.filament_density_g_cm3 = self.filament_density_g_cm3.clamp(0.5, 4.0);
        self.extrusion_multiplier = self.extrusion_multiplier.clamp(0.2, 2.0);
        self.first_layer_flow_multiplier = self.first_layer_flow_multiplier.clamp(0.5, 2.0);
        if !self.gantry_clearance_z_mm.is_finite() {
            self.gantry_clearance_z_mm = 35.0;
        }
        self.gantry_clearance_z_mm = self.gantry_clearance_z_mm.clamp(0.0, 500.0);
        if !self.max_chunk_height_mm.is_finite() {
            self.max_chunk_height_mm = 0.0;
        }
        self.max_chunk_height_mm = self.max_chunk_height_mm.clamp(0.0, 500.0);
        self.first_layer_speed_mms = self.first_layer_speed_mms.clamp(5.0, 500.0);
        self.outer_wall_speed_mms = self.outer_wall_speed_mms.clamp(5.0, 600.0);
        self.inner_wall_speed_mms = self.inner_wall_speed_mms.clamp(5.0, 600.0);
        self.solid_infill_speed_mms = self.solid_infill_speed_mms.clamp(5.0, 800.0);
        self.sparse_infill_speed_mms = self.sparse_infill_speed_mms.clamp(5.0, 800.0);
        self.gap_fill_speed_mms = self.gap_fill_speed_mms.clamp(5.0, 500.0);
        self.bridge_speed_mms = self.bridge_speed_mms.clamp(5.0, 500.0);
        self.wave_overhang_speed_mms = self.wave_overhang_speed_mms.clamp(5.0, 500.0);
        self.support_speed_mms = self.support_speed_mms.clamp(5.0, 600.0);
        self.support_interface_speed_mms = self.support_interface_speed_mms.clamp(5.0, 500.0);
        self.travel_speed_mms = self.travel_speed_mms.clamp(20.0, 1200.0);
        self.z_hop_speed_mms = self.z_hop_speed_mms.clamp(2.0, 200.0);
        self.outer_wall_accel_mms2 = self.outer_wall_accel_mms2.clamp(100.0, 50000.0);
        self.inner_wall_accel_mms2 = self.inner_wall_accel_mms2.clamp(100.0, 50000.0);
        self.infill_accel_mms2 = self.infill_accel_mms2.clamp(100.0, 50000.0);
        self.travel_accel_mms2 = self.travel_accel_mms2.clamp(100.0, 80000.0);
        self.square_corner_velocity_mms = self.square_corner_velocity_mms.clamp(0.5, 50.0);
        self.minimum_cruise_ratio = self.minimum_cruise_ratio.clamp(0.0, 0.95);
        self.max_volumetric_flow_mm3s = self.max_volumetric_flow_mm3s.clamp(1.0, 100.0);
        self.max_stepper_speed_mms = self.max_stepper_speed_mms.clamp(50.0, 2000.0);
        self.z_travel_penalty = self.z_travel_penalty.clamp(1.0, 20.0);
        self.scarf_length_mm = self.scarf_length_mm.clamp(1.0, 40.0);
        self.scarf_start_height_ratio = self.scarf_start_height_ratio.clamp(0.02, 0.50);
        self.seam_gap_mm = self.seam_gap_mm.clamp(0.0, 1.0);
        self.pre_retract_taper_mm = self.pre_retract_taper_mm.clamp(0.0, 10.0);
        self.wipe_length_mm = self.wipe_length_mm.clamp(0.0, 10.0);
        self.retract_length_mm = self.retract_length_mm.clamp(0.0, 10.0);
        self.retract_speed_mms = self.retract_speed_mms.clamp(5.0, 150.0);
        self.min_travel_for_retract_mm = self.min_travel_for_retract_mm.clamp(0.1, 20.0);
        self.z_hop_mm = self.z_hop_mm.clamp(0.0, 5.0);
        self.ooze_relaxation_extra_prime_mm =
            self.ooze_relaxation_extra_prime_mm.clamp(-0.5, 0.5);
        self.ooze_relaxation_tau_s = self.ooze_relaxation_tau_s.clamp(0.1, 30.0);
        if !self.tool_change_time_s.is_finite() {
            self.tool_change_time_s = 15.0;
        }
        self.tool_change_time_s = self.tool_change_time_s.clamp(0.0, 600.0);
        if !self.min_purge_volume_mm3.is_finite() {
            self.min_purge_volume_mm3 = 45.0;
        }
        self.min_purge_volume_mm3 = self.min_purge_volume_mm3.clamp(0.0, 500.0);
        if !self.purge_tower_width_mm.is_finite() {
            self.purge_tower_width_mm = 22.0;
        }
        self.purge_tower_width_mm = self.purge_tower_width_mm.clamp(8.0, 120.0);
        if !self.purge_tower_depth_mm.is_finite() {
            self.purge_tower_depth_mm = 11.0;
        }
        self.purge_tower_depth_mm = self.purge_tower_depth_mm.clamp(6.0, 120.0);
        if !self.purge_tower_position_xy[0].is_finite() {
            self.purge_tower_position_xy[0] = 0.0;
        }
        if !self.purge_tower_position_xy[1].is_finite() {
            self.purge_tower_position_xy[1] = 55.0;
        }
        self.brim_width_mm = self.brim_width_mm.clamp(0.0, 30.0);
        self.brim_gap_mm = self.brim_gap_mm.clamp(0.0, 1.0);
        self.lever_arm_reference_ratio = self.lever_arm_reference_ratio.clamp(0.5, 15.0);
        self.lever_arm_min_speed_fraction = self.lever_arm_min_speed_fraction.clamp(0.10, 1.0);
        self.corner_flow_comp_ratio = self.corner_flow_comp_ratio.clamp(0.0, 1.0);
        self.transient_pressure_exponent = self.transient_pressure_exponent.clamp(0.05, 1.0);
        self.transient_min_flow_multiplier = self.transient_min_flow_multiplier.clamp(0.40, 1.0);
        self.transient_pressure_tau_s = self.transient_pressure_tau_s.clamp(0.01, 5.0);
        self.pa_low_flow_s = self.pa_low_flow_s.clamp(0.0, 0.5);
        self.pa_high_flow_s = self.pa_high_flow_s.clamp(0.0, 0.5);
        self.pa_ref_low_flow_mm3s = self.pa_ref_low_flow_mm3s.clamp(0.1, 30.0);
        self.pa_ref_high_flow_mm3s = self
            .pa_ref_high_flow_mm3s
            .clamp(self.pa_ref_low_flow_mm3s + 0.5, 100.0);
        sanitize_pa_flow_table(&mut self.pa_flow_table);
        self.swell_low = self.swell_low.clamp(1.0, 2.0);
        self.swell_high = self.swell_high.clamp(self.swell_low, 2.0);
        self.bridge_flow_multiplier = self.bridge_flow_multiplier.clamp(0.2, 2.0);
        self.wave_overhang_flow_multiplier = self.wave_overhang_flow_multiplier.clamp(0.2, 2.0);
        self.fan_speed_percent = self.fan_speed_percent.clamp(0.0, 100.0);
        self.first_layer_fan_speed_percent = self.first_layer_fan_speed_percent.clamp(0.0, 100.0);
        self.disable_fan_first_layers = self.disable_fan_first_layers.min(20);
        self.bridge_fan_speed_percent = self.bridge_fan_speed_percent.clamp(0.0, 100.0);
        self.wave_overhang_fan_speed_percent = self.wave_overhang_fan_speed_percent.clamp(0.0, 100.0);
        self.min_fan_speed_percent = self.min_fan_speed_percent.clamp(0.0, 100.0);
        self.max_fan_speed_percent = self
            .max_fan_speed_percent
            .clamp(self.min_fan_speed_percent, 100.0);
        self.target_layer_cooling_time_s = self.target_layer_cooling_time_s.clamp(1.0, 60.0);
    }

    /// Effective minimum travel distance before triggering a retraction, accounting for scarf joint length.
    pub fn effective_min_travel_for_retract(&self) -> f32 {
        if self.enable_scarf_joint {
            self.min_travel_for_retract_mm + 0.35 * self.scarf_length_mm
        } else {
            self.min_travel_for_retract_mm
        }
    }

    /// Returns the effective `(width_mm, depth_mm)` footprint of the rectangular-prism purge tower.
    /// When `purge_tower_auto_dimensions` is `true`, computes a horizontal rectangular footprint
    /// whose single-layer capacity at `target_layer_height_mm` comfortably holds all toolchanges
    /// on a layer horizontally side-by-side without stacking vertically.
    pub fn effective_purge_tower_dimensions_mm(
        &self,
        target_layer_height_mm: f32,
        nozzle_diam_mm: f32,
    ) -> (f32, f32) {
        self.effective_purge_tower_dimensions_for_swaps_mm(target_layer_height_mm, nozzle_diam_mm, 1)
    }

    /// Returns the effective `(width_mm, depth_mm)` footprint of the rectangular-prism purge tower
    /// scaled horizontally to accommodate `swaps_per_layer` toolchanges on a single tower layer.
    pub fn effective_purge_tower_dimensions_for_swaps_mm(
        &self,
        target_layer_height_mm: f32,
        nozzle_diam_mm: f32,
        swaps_per_layer: usize,
    ) -> (f32, f32) {
        if !self.purge_tower_auto_dimensions {
            return (
                self.purge_tower_width_mm.clamp(8.0, 160.0),
                self.purge_tower_depth_mm.clamp(6.0, 120.0),
            );
        }
        let d_noz = nozzle_diam_mm.max(0.20);
        let h_ref = target_layer_height_mm.clamp(0.12, 0.65 * d_noz);
        let swaps = swaps_per_layer.clamp(1, 16) as f32;
        // Include a 1.35x packing margin so perimeter insets and scanline turnarounds never spill
        // a single layer's purges onto a second vertical layer; grow width horizontally with swaps!
        let single_vol = self.min_purge_volume_mm3.max(5.0) * 1.35;
        let single_area = single_vol / (0.85 * h_ref);
        let base_depth = (0.55 * single_area).sqrt().clamp(10.0, 45.0);
        let base_width = (single_area / base_depth).max(16.0);
        let total_width = (base_width * swaps.sqrt() * 1.15).clamp(16.0, 160.0);
        let total_depth = (base_depth * swaps.powf(0.35)).clamp(10.0, 80.0);
        (total_width, total_depth)
    }
}

/// Local network API protocol used for printer telemetry, connection tests, and G-code upload/print.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrinterNetworkProtocol {
    /// Moonraker HTTP/HTTPS API for Klipper (`/server/info`, `/printer/objects/query`, `POST /server/files/upload`).
    #[default]
    Moonraker,
    /// PrusaLink API v1 for Prusa Buddy / Raspberry Pi printers (`/api/v1/info`, `/api/v1/status`, `/api/v1/job`, `PUT /api/v1/files/{storage}/{path}` with HTTP Digest Auth & `X-Api-Key`).
    PrusaLink,
    /// Bambu Lab LAN Mode (`FTPS` implicit TLS on port 990 + `MQTT` over TLS on port 8883 with username `bblp`, 8-char Access Code, and printer Serial Number).
    BambuLan,
}

impl PrinterNetworkProtocol {
    pub const ALL: [Self; 3] = [Self::Moonraker, Self::PrusaLink, Self::BambuLan];

    /// Returns the default network protocol for a printer given its firmware dialect and preset name:
    /// - `BambuLan` for Bambu Lab printers / `GcodeDialect::BambuLab`
    /// - `PrusaLink` for Prusa printers / `GcodeDialect::Prusa`
    /// - `Moonraker` for Voron / Klipper printers
    pub fn default_for_printer(dialect: GcodeDialect, printer_name: &str) -> Self {
        let lower_name = printer_name.to_ascii_lowercase();
        if dialect == GcodeDialect::BambuLab || lower_name.contains("bambu") {
            Self::BambuLan
        } else if dialect == GcodeDialect::Prusa || lower_name.contains("prusa") {
            Self::PrusaLink
        } else {
            Self::Moonraker
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Moonraker => "Klipper (Moonraker HTTP/HTTPS)",
            Self::PrusaLink => "Prusa (PrusaLink API v1 / Buddy)",
            Self::BambuLan => "Bambu Lab (LAN Mode FTPS :990 + MQTT-TLS :8883)",
        }
    }

    pub const fn choice_label(self) -> &'static str {
        match self {
            Self::Moonraker => "Klipper (Moonraker)",
            Self::PrusaLink => "Prusa (PrusaLink)",
            Self::BambuLan => "Bambu Lab (LAN Mode)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Moonraker => "Moonraker",
            Self::PrusaLink => "PrusaLink",
            Self::BambuLan => "Bambu LAN",
        }
    }
}

/// Network printing & status monitoring configuration for Moonraker (Klipper), PrusaLink (Prusa Buddy), and Bambu Lab (LAN Mode) printers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MoonrakerNetworkConfig {
    /// Selected printer network protocol (`Moonraker`, `PrusaLink`, or `BambuLan`).
    pub protocol: PrinterNetworkProtocol,
    /// Base URL or IP/hostname of the printer (e.g., "http://voron.local:7125", "http://prusa-core-one.local", or "192.168.1.50").
    pub printer_uri: String,
    /// Optional override URL for launching the printer's Web UI (Mainsail / Fluidd / PrusaLink) in the system browser.
    /// When empty, defaults to `printer_uri` (with `:7125` stripped to standard HTTP/HTTPS port for Moonraker).
    pub web_ui_uri: String,
    /// Username for PrusaLink HTTP Digest / Basic authentication (defaults to `"maker"` on Prusa Buddy printers, or `"bblp"` on Bambu Lab LAN Mode).
    pub username: String,
    /// Password for PrusaLink HTTP Digest / Basic authentication, or 8-character LAN Access Code for Bambu Lab LAN Mode.
    pub password: String,
    /// Printer Serial Number for Bambu Lab LAN Mode MQTT topics (`device/<SERIAL>/request` and `device/<SERIAL>/report`, e.g. `"01P00A..."`).
    #[serde(default)]
    pub serial_number: String,
    /// Enable AMS filament mapping when starting a print on Bambu Lab printers (`use_ams: true`).
    #[serde(default = "default_true_bool_cfg")]
    pub bambu_use_ams: bool,
    /// Enable automatic bed leveling when starting a print on Bambu Lab printers (`bed_leveling: true`).
    #[serde(default = "default_true_bool_cfg")]
    pub bambu_bed_leveling: bool,
    /// Optional API key sent in the `X-Api-Key` HTTP header (Moonraker or PrusaLink API-key mode).
    pub api_key: String,
    /// Optional path to a custom PEM-encoded CA certificate bundle for verifying HTTPS connections.
    pub ca_cert_pem_path: String,
    /// Optional path to a PEM-encoded client certificate for mTLS authentication.
    pub client_cert_pem_path: String,
    /// Optional path to a PEM-encoded client private key for mTLS authentication.
    pub client_key_pem_path: String,
    /// Enable automatic background status polling when `printer_uri` is configured.
    pub enable_status_polling: bool,
    /// Poll interval in seconds (clamped to `1.0 ..= 30.0`, default `2.5`).
    pub poll_interval_s: f32,
}

const fn default_true_bool_cfg() -> bool {
    true
}

impl Default for MoonrakerNetworkConfig {
    fn default() -> Self {
        Self {
            protocol: PrinterNetworkProtocol::Moonraker,
            printer_uri: String::new(),
            web_ui_uri: String::new(),
            username: String::new(),
            password: String::new(),
            serial_number: String::new(),
            bambu_use_ams: true,
            bambu_bed_leveling: true,
            api_key: String::new(),
            ca_cert_pem_path: String::new(),
            client_cert_pem_path: String::new(),
            client_key_pem_path: String::new(),
            enable_status_polling: true,
            poll_interval_s: 2.5,
        }
    }
}

impl MoonrakerNetworkConfig {
    pub fn sanitize(&mut self) {
        self.printer_uri = self.printer_uri.trim().to_string();
        self.web_ui_uri = self.web_ui_uri.trim().to_string();
        self.username = self.username.trim().to_string();
        self.password = self.password.trim_matches(['\r', '\n']).to_string();
        self.serial_number = self.serial_number.trim().to_ascii_uppercase();
        self.api_key = self.api_key.trim().to_string();
        self.ca_cert_pem_path = self.ca_cert_pem_path.trim().to_string();
        self.client_cert_pem_path = self.client_cert_pem_path.trim().to_string();
        self.client_key_pem_path = self.client_key_pem_path.trim().to_string();
        if !self.poll_interval_s.is_finite() {
            self.poll_interval_s = 2.5;
        }
        self.poll_interval_s = self.poll_interval_s.clamp(1.0, 30.0);
    }

    pub fn effective_prusa_username(&self) -> &str {
        let u = self.username.trim();
        if u.is_empty() {
            "maker"
        } else {
            u
        }
    }

    pub fn effective_bambu_username(&self) -> &str {
        let u = self.username.trim();
        if u.is_empty() || u.eq_ignore_ascii_case("maker") {
            "bblp"
        } else {
            u
        }
    }

    /// Returns the Bambu Lab 8-character LAN Access Code (checking `password` first, then `api_key` fallback).
    pub fn effective_bambu_access_code(&self) -> &str {
        let pw = self.password.trim();
        if !pw.is_empty() {
            pw
        } else {
            self.api_key.trim()
        }
    }

    pub fn is_configured(&self) -> bool {
        let trimmed = self.printer_uri.trim().trim_end_matches('/');
        let host_part = trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))
            .or_else(|| trimmed.strip_prefix("ftps://"))
            .or_else(|| trimmed.strip_prefix("mqtts://"))
            .unwrap_or(trimmed);
        !host_part.trim().is_empty() && !host_part.ends_with(':')
    }
}

/// A single real-filament component of a Virtual Filament (`ThreeMfFilamentSlot`),
/// pairing a physical machine tool index (`tool_index`) with a positive integer weight (`ratio`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualFilamentComponent {
    /// Index into `SlicerConfig::tools` (`0..tools.len()`).
    pub tool_index: usize,
    /// Positive integer dither weight ($r_k \ge 1$, e.g. `2` in a `2 : 1` mix).
    pub ratio: u32,
}

impl Default for VirtualFilamentComponent {
    fn default() -> Self {
        Self {
            tool_index: 0,
            ratio: 1,
        }
    }
}

/// Spatial dithering strategy used to interleave real filaments in an integer ratio
/// ($r_0 : r_1 : \dots : r_{k-1}$) for a Virtual Filament.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VirtualFilamentDitherMode {
    /// Interleave real filaments across both perimeter wall depth (`wall_index`) and
    /// layer index (`layer_index`) using a balanced Bresenham ratio schedule.
    /// Zero mid-perimeter tool switches; blends both radially through the shell and vertically.
    #[default]
    ByWallAndLayer,
    /// Interleave real filaments strictly layer-by-layer (`layer_index`) using a balanced
    /// Bresenham ratio schedule. Minimum possible toolchanges (at most 1 tool per virtual
    /// filament per layer).
    ByLayer,
    /// Subdivide extrusions into short segments (`min_short_extrusion_mm`) and step through
    /// the integer ratio along each extrusion path (with brick-staggered phase across layers).
    AlongPathSegments,
}

impl VirtualFilamentDitherMode {
    pub const ALL: [Self; 3] = [
        Self::ByWallAndLayer,
        Self::ByLayer,
        Self::AlongPathSegments,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ByWallAndLayer => "By Wall & Layer (Radial + Vertical)",
            Self::ByLayer => "By Layer Only (Min Toolchanges)",
            Self::AlongPathSegments => "Along-Path Short Segments",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::ByWallAndLayer => "Wall + Layer",
            Self::ByLayer => "Layer Only",
            Self::AlongPathSegments => "Along Path",
        }
    }
}

/// Per-object filament assignment and optical colour-mixing mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ObjectFilamentMode {
    /// Follow the project's default active tool, imported 3MF/OBJ slot assignments,
    /// and global `config.slicing.color_mixing` setting.
    #[default]
    ProjectDefault,
    /// Print this entire object with a single physical machine tool (`0..config.tools.len()`),
    /// bypassing optical colour mixing for this object.
    SingleTool(usize),
    /// Print this object using a specific slot in `config.filament_slots` (`0..filament_slots.len()`),
    /// such as a Virtual Filament (integer-ratio dither mix) or 3MF filament slot.
    FilamentSlot(u8),
    /// Force Kubelka-Munk Front-Lit Reflectance optical colour mixing (CMYKW / N-Tool) on this object.
    OpticalFrontLit,
    /// Force Kubelka-Munk Back-Lit Transmittance optical colour mixing (Lithophane CMYKW) on this object.
    OpticalBackLitLithophane,
    /// Keep imported 3MF/OBJ multi-slot assignments mapped directly to their configured tools/virtual mixes,
    /// explicitly disabling Kubelka-Munk optical colour mixing on this object even if enabled globally.
    DirectSlotsNoOptical,
}

impl ObjectFilamentMode {
    /// Compact label suitable for the Build Plate object list row.
    pub fn short_label(self, config: &SlicerConfig) -> String {
        match self {
            Self::ProjectDefault => {
                if config.slicing.color_mixing.enabled && config.tools.len() >= 2 {
                    match config.slicing.color_mixing.lighting_mode {
                        crate::color_optics::OpticalLightingMode::FrontLitReflectance => {
                            "Auto (CMYKW)".to_string()
                        }
                        crate::color_optics::OpticalLightingMode::BackLitTransmittance => {
                            "Auto (Litho)".to_string()
                        }
                        crate::color_optics::OpticalLightingMode::MixedFrontAndBack => {
                            "Auto (Mixed)".to_string()
                        }
                    }
                } else if let Some(s0) = config.filament_slots.first() {
                    if s0.is_virtual_mix() {
                        format!("Auto ({})", s0.format_ratio_summary(&config.tools))
                    } else if let Some(t) = config.active_tool() {
                        format!("Auto (T{})", t.id)
                    } else {
                        "Default".to_string()
                    }
                } else if let Some(t) = config.active_tool() {
                    format!("Auto (T{})", t.id)
                } else {
                    "Default".to_string()
                }
            }
            Self::SingleTool(t_idx) => {
                let tid = config
                    .tools
                    .get(t_idx)
                    .map(|t| t.id)
                    .unwrap_or(t_idx as u32);
                format!("Tool T{tid}")
            }
            Self::FilamentSlot(slot) => {
                if let Some(s) = config
                    .filament_slots
                    .iter()
                    .find(|s| s.slot_index == slot as u32)
                    .or_else(|| config.filament_slots.get(slot as usize))
                {
                    if s.is_virtual_mix() {
                        format!("Slot #{} ({})", slot as usize + 1, s.format_ratio_summary(&config.tools))
                    } else {
                        format!("Slot #{}", slot as usize + 1)
                    }
                } else {
                    format!("Slot #{}", slot as usize + 1)
                }
            }
            Self::OpticalFrontLit => "CMYKW Front-Lit".to_string(),
            Self::OpticalBackLitLithophane => "CMYKW Lithophane".to_string(),
            Self::DirectSlotsNoOptical => "Direct Slots (No Mix)".to_string(),
        }
    }

    /// Detailed label suitable for the Selected Object inspector combo box.
    pub fn full_label(self, config: &SlicerConfig) -> String {
        match self {
            Self::ProjectDefault => {
                if config.slicing.color_mixing.enabled && config.tools.len() >= 2 {
                    format!(
                        "Project Default (Optical {})",
                        config.slicing.color_mixing.lighting_mode.label()
                    )
                } else if let Some(t) = config.active_tool() {
                    format!("Project Default (Active Tool T{} / 3MF Slots)", t.id)
                } else {
                    "Project Default".to_string()
                }
            }
            Self::SingleTool(t_idx) => {
                if let Some(t) = config.tools.get(t_idx) {
                    format!(
                        "Tool T{} — {} ({} {})",
                        t.id, t.name, t.filament_type, t.filament_color_hex
                    )
                } else {
                    format!("Tool T{t_idx}")
                }
            }
            Self::FilamentSlot(slot) => {
                if let Some(s) = config
                    .filament_slots
                    .iter()
                    .find(|s| s.slot_index == slot as u32)
                    .or_else(|| config.filament_slots.get(slot as usize))
                {
                    if s.is_virtual_mix() {
                        format!(
                            "Slot #{} — {} [Mix {}]",
                            slot as usize + 1,
                            s.name,
                            s.format_ratio_summary(&config.tools)
                        )
                    } else {
                        let tid = config
                            .tools
                            .get(s.tool_index)
                            .map(|t| t.id)
                            .unwrap_or(s.tool_index as u32);
                        format!(
                            "Slot #{} — {} (→ T{}, {})",
                            slot as usize + 1,
                            s.name,
                            tid,
                            s.color_hex
                        )
                    }
                } else {
                    format!("Filament Slot #{}", slot as usize + 1)
                }
            }
            Self::OpticalFrontLit => {
                "Optical Colour Mixing — CMYKW Front-Lit (Reflectance)".to_string()
            }
            Self::OpticalBackLitLithophane => {
                "Optical Colour Mixing — CMYKW Back-Lit (Lithophane)".to_string()
            }
            Self::DirectSlotsNoOptical => {
                "Direct 3MF / Virtual Slots (Bypass Optical Mixing)".to_string()
            }
        }
    }
}

/// A colour / filament slot imported from a multi-colour `.3mf` project (or defined manually)
/// and its mapping to either a single machine tool or a Virtual Filament composed of two or more
/// real tools dithered together in an integer ratio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThreeMfFilamentSlot {
    /// Zero-based slot index (`0` corresponds to Extruder/Filament #1 in PrusaSlicer/OrcaSlicer).
    pub slot_index: u32,
    /// Human-readable display label (e.g. `"Filament #1 (PLA)"`).
    pub name: String,
    /// Filament material type parsed from the 3MF (e.g. `"PLA"`, `"PETG"`).
    pub filament_type: String,
    /// Hex color string from 3MF metadata (e.g. `"#25CC0F"`).
    pub color_hex: String,
    /// Display color in sRGB `[r, g, b, a]` (`0.0..=1.0`).
    pub color_srgba: [f32; 4],
    /// Assigned machine tool index in `SlicerConfig::tools` (`0..tools.len()`) when not a virtual mix.
    pub tool_index: usize,
    /// When containing 2 or more components, defines this slot as a Virtual Filament composed of
    /// multiple real tools (`tool_index`) dithered together in the integer ratio `c_0.ratio : c_1.ratio : ...`.
    pub dither_components: Vec<VirtualFilamentComponent>,
    /// Dithering mode used when `dither_components.len() >= 2`.
    pub dither_mode: VirtualFilamentDitherMode,
}

impl Default for ThreeMfFilamentSlot {
    fn default() -> Self {
        Self::default_for_slot(0, 0)
    }
}

impl ThreeMfFilamentSlot {
    /// Constructs a default `ThreeMfFilamentSlot` for `slot_idx` (`0`-based) mapped to `tool_index`.
    pub fn default_for_slot(slot_idx: usize, tool_index: usize) -> Self {
        let (hex, srgba) =
            DEFAULT_FILAMENT_SLOT_PALETTE[slot_idx % DEFAULT_FILAMENT_SLOT_PALETTE.len()];
        Self {
            slot_index: slot_idx as u32,
            name: format!("Filament #{} (PLA {})", slot_idx + 1, hex),
            filament_type: "PLA".to_string(),
            color_hex: hex.to_string(),
            color_srgba: srgba,
            tool_index,
            dither_components: Vec::new(),
            dither_mode: VirtualFilamentDitherMode::default(),
        }
    }

    /// Returns true if this slot is configured as a Virtual Filament mixing 2 or more real tools.
    pub fn is_virtual_mix(&self) -> bool {
        self.dither_components.len() >= 2 && self.total_ratio_parts() >= 2
    }

    /// Returns the sum of integer ratio weights across all `dither_components`.
    pub fn total_ratio_parts(&self) -> u32 {
        self.dither_components
            .iter()
            .map(|c| c.ratio.max(1))
            .sum()
    }

    /// Returns the primary (highest-ratio) real tool index for this slot.
    pub fn primary_tool_index(&self, num_tools: usize) -> usize {
        let max_idx = num_tools.saturating_sub(1);
        if self.is_virtual_mix() {
            self.dither_components
                .iter()
                .max_by_key(|c| c.ratio.max(1))
                .map(|c| c.tool_index.min(max_idx))
                .unwrap_or_else(|| self.tool_index.min(max_idx))
        } else {
            self.tool_index.min(max_idx)
        }
    }

    /// Computes the optically blended sRGBA colour of this Virtual Filament from its constituent
    /// real tools and integer ratios (or returns `self.color_srgba` when mapped to a single tool).
    pub fn compute_blended_srgba(&self, tools: &[ToolConfig]) -> [f32; 4] {
        if !self.is_virtual_mix() || tools.is_empty() {
            return self.color_srgba;
        }
        crate::color_optics::blend_virtual_filament_srgba(&self.dither_components, tools)
    }

    /// Updates `self.color_srgba` and `self.color_hex` to match the blended colour of `self.dither_components`.
    pub fn sync_color_from_dither_components(&mut self, tools: &[ToolConfig]) {
        if self.is_virtual_mix() && !tools.is_empty() {
            let rgba = self.compute_blended_srgba(tools);
            self.color_srgba = rgba;
            self.color_hex = Self::format_hex_color(rgba);
        }
    }

    /// Formats a concise human-readable summary of the integer ratio (e.g. `"2:1 (T0:T1)"`).
    pub fn format_ratio_summary(&self, tools: &[ToolConfig]) -> String {
        if !self.is_virtual_mix() {
            let t_id = tools
                .get(self.tool_index)
                .map(|t| t.id)
                .unwrap_or(self.tool_index as u32);
            return format!("T{t_id}");
        }
        let ratios: Vec<String> = self
            .dither_components
            .iter()
            .map(|c| c.ratio.max(1).to_string())
            .collect();
        let t_names: Vec<String> = self
            .dither_components
            .iter()
            .map(|c| {
                let tid = tools
                    .get(c.tool_index)
                    .map(|t| t.id)
                    .unwrap_or(c.tool_index as u32);
                format!("T{tid}")
            })
            .collect();
        format!("{} ({})", ratios.join(":"), t_names.join(":"))
    }

    /// Parses any standard colour string (`#RGB`, `#RRGGBB`, `#RRGGBBAA`, `rgb(...)`, `rgba(...)`,
    /// or CSS colour name) into sRGBA `[r, g, b, a]` in `[0.0, 1.0]`.
    pub fn parse_hex_color(hex: &str) -> Option<[f32; 4]> {
        crate::color_optics::parse_color_encoding_srgba(hex)
    }

    /// Formats an sRGBA `[r, g, b, a]` color as `#RRGGBB`.
    pub fn format_hex_color(rgba: [f32; 4]) -> String {
        crate::color_optics::srgba_to_hex(rgba)
    }
}

/// Default 8-color fallback palette for 3MF filament slots when explicit hex colors are absent.
pub const DEFAULT_FILAMENT_SLOT_PALETTE: [(&str, [f32; 4]); 8] = [
    ("#25CC0F", [0.145, 0.800, 0.059, 1.0]),
    ("#A958CE", [0.663, 0.345, 0.808, 1.0]),
    ("#1E242B", [0.118, 0.141, 0.169, 1.0]),
    ("#F5F5F2", [0.961, 0.961, 0.949, 1.0]),
    ("#F87028", [0.973, 0.439, 0.157, 1.0]),
    ("#2298FA", [0.133, 0.596, 0.980, 1.0]),
    ("#F8C822", [0.973, 0.784, 0.133, 1.0]),
    ("#F2387A", [0.949, 0.220, 0.478, 1.0]),
];

/// Top-level extensible slicer configuration stored as a Bevy resource and
/// persisted inside `.3mf` project files under `/Metadata/manifold2_config.toml`.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SlicerConfig {
    pub bed: PrintBedConfig,
    pub arrangement: ArrangementConfig,
    pub slicing: SlicingProcessConfig,
    pub gcode: GcodeProcessConfig,
    pub eikonal: EikonalFieldConfig,
    pub machine: MachineKinematicsConfig,
    pub network: MoonrakerNetworkConfig,
    pub tools: Vec<ToolConfig>,
    pub active_tool_index: usize,
    /// Multi-colour / multi-filament slots imported from a `.3mf` archive and their tool mappings.
    pub filament_slots: Vec<ThreeMfFilamentSlot>,
    pub printer_preset_name: String,
    pub tool_preset_name: String,
    pub filament_preset_name: String,
    pub process_preset_name: String,
}

impl Default for SlicerConfig {
    fn default() -> Self {
        Self {
            bed: PrintBedConfig::default(),
            arrangement: ArrangementConfig::default(),
            slicing: SlicingProcessConfig::default(),
            gcode: GcodeProcessConfig::default(),
            eikonal: EikonalFieldConfig::default(),
            machine: MachineKinematicsConfig::default(),
            network: MoonrakerNetworkConfig::default(),
            tools: vec![
                ToolConfig::standard_tool(0, "T0 - 0.4mm Standard", 0.40, 215.0),
                ToolConfig::standard_tool(1, "T1 - 0.6mm High-Flow", 0.60, 230.0),
            ],
            active_tool_index: 0,
            filament_slots: Vec::new(),
            printer_preset_name: "256³ CoreXY (Standard Klipper)".to_string(),
            tool_preset_name: "0.4mm Standard 5/6-Axis Conical".to_string(),
            filament_preset_name: "Generic PLA".to_string(),
            process_preset_name: "0.20mm Standard Non-Planar".to_string(),
        }
    }
}

impl SlicerConfig {
    /// Returns the currently selected tool configuration (creating a default if `tools` was emptied).
    pub fn active_tool(&self) -> Option<&ToolConfig> {
        if self.tools.is_empty() {
            None
        } else {
            let idx = self.active_tool_index.min(self.tools.len() - 1);
            self.tools.get(idx)
        }
    }

    /// Returns true if any slot in `self.filament_slots` is configured as a Virtual Filament
    /// with 2 or more real tools dithered together in an integer ratio.
    pub fn has_virtual_filament_slots(&self) -> bool {
        self.tools.len() >= 2 && self.filament_slots.iter().any(|s| s.is_virtual_mix())
    }

    /// Returns the resolved tool index into `self.tools` for a 0-based 3MF `filament_slot`
    /// or direct optical tool assignment (`0x80 | tool_idx`).
    pub fn tool_index_for_filament_slot(&self, slot: u8) -> usize {
        if self.tools.is_empty() {
            return 0;
        }
        let max_idx = self.tools.len() - 1;
        if let Some(direct_idx) = crate::color_optics::decode_direct_tool_slot(slot) {
            return direct_idx.min(max_idx);
        }
        if let Some(entry) = self
            .filament_slots
            .iter()
            .find(|s| s.slot_index == slot as u32)
            .or_else(|| self.filament_slots.get(slot as usize))
        {
            entry.primary_tool_index(self.tools.len())
        } else {
            self.active_tool_index.min(max_idx)
        }
    }

    /// Returns the `ToolConfig` mapped to a 0-based 3MF `filament_slot` or direct optical tool slot.
    pub fn tool_for_filament_slot(&self, slot: u8) -> Option<&ToolConfig> {
        if self.tools.is_empty() {
            None
        } else {
            self.tools.get(self.tool_index_for_filament_slot(slot))
        }
    }

    /// Returns the firmware `tool_id` (`T{id}`) mapped to a 0-based 3MF `filament_slot` or direct optical tool slot.
    pub fn tool_id_for_filament_slot(&self, slot: u8) -> u32 {
        self.tool_for_filament_slot(slot)
            .map(|t| t.id)
            .unwrap_or(0)
    }

    /// Returns the display sRGB color `[r, g, b, a]` for a 0-based 3MF `filament_slot`
    /// or direct optical tool assignment (`0x80 | tool_idx`).
    pub fn color_srgba_for_filament_slot(&self, slot: u8) -> [f32; 4] {
        if let Some(direct_idx) = crate::color_optics::decode_direct_tool_slot(slot) {
            if let Some(tool) = self
                .tools
                .get(direct_idx)
                .or_else(|| self.tools.last())
            {
                return tool.filament_color_srgba;
            }
            return DEFAULT_FILAMENT_SLOT_PALETTE[direct_idx % DEFAULT_FILAMENT_SLOT_PALETTE.len()].1;
        }
        if let Some(entry) = self
            .filament_slots
            .iter()
            .find(|s| s.slot_index == slot as u32)
            .or_else(|| self.filament_slots.get(slot as usize))
        {
            if entry.is_virtual_mix() {
                entry.compute_blended_srgba(&self.tools)
            } else {
                entry.color_srgba
            }
        } else if self.filament_slots.is_empty() {
            self.active_tool()
                .map(|t| t.filament_color_srgba)
                .unwrap_or(DEFAULT_FILAMENT_SLOT_PALETTE[0].1)
        } else {
            DEFAULT_FILAMENT_SLOT_PALETTE[(slot as usize) % DEFAULT_FILAMENT_SLOT_PALETTE.len()].1
        }
    }

    /// Returns [`crate::color_optics::ToolOpticalInput`] descriptors for all configured tools.
    pub fn tool_optical_inputs(&self) -> Vec<crate::color_optics::ToolOpticalInput> {
        self.tools
            .iter()
            .enumerate()
            .map(|(idx, t)| t.to_optical_input(idx))
            .collect()
    }

    /// Returns the imported 3MF slot sRGBA colours indexed by `slot_index` for optical mixing.
    pub fn imported_slot_colors_srgba(&self) -> Vec<[f32; 4]> {
        if self.filament_slots.is_empty() {
            return Vec::new();
        }
        let max_slot = self
            .filament_slots
            .iter()
            .map(|s| s.slot_index as usize)
            .max()
            .unwrap_or(0)
            .max(self.filament_slots.len().saturating_sub(1));
        let mut out = vec![[0.85, 0.85, 0.85, 1.0]; max_slot + 1];
        for (pos, entry) in self.filament_slots.iter().enumerate() {
            let idx = (entry.slot_index as usize).min(max_slot);
            out[idx] = entry.color_srgba;
            if pos <= max_slot && out[pos] == [0.85, 0.85, 0.85, 1.0] {
                out[pos] = entry.color_srgba;
            }
        }
        out
    }

    /// Configures `self.tools` to match a multi-filament optical palette (e.g. 5-tool CMYKW),
    /// preserving the active tool's nozzle diameter, rotational kinematics, and clearance geometry
    /// while leaving `self.filament_slots` intact as input target colours on painted 3MF models.
    pub fn apply_optical_palette_to_tools(
        &mut self,
        palette: &[crate::color_optics::PaletteFilamentEntry],
    ) {
        if palette.is_empty() {
            return;
        }
        let template_tool = self
            .active_tool()
            .cloned()
            .unwrap_or_else(ToolConfig::default);
        let mut new_tools = Vec::with_capacity(palette.len());
        for (idx, entry) in palette.iter().enumerate() {
            let mut t = template_tool.clone();
            t.id = idx as u32;
            t.apply_filament_type_defaults(entry.filament_type);
            t.name = format!("T{idx} - {}", entry.name);
            t.filament_preset_name = entry.name.to_string();
            if !t.set_color_from_encoding(entry.color_hex) {
                t.set_color_from_srgba([1.0, 1.0, 1.0, 1.0]);
            }
            t.transmission_distance_mm = Some(entry.transmission_distance_mm);
            new_tools.push(t);
        }
        self.tools = new_tools;
        self.active_tool_index = 0;
        self.sync_gcode_from_active_tool();
    }

    /// Applies a list of 3MF filament/colour slots imported from a `.3mf` archive, ensuring
    /// `self.tools` has enough tools for a 1:1 default mapping (`Slot #k -> Tk`) by cloning
    /// the primary tool's nozzle and clearance geometry when additional tools are needed.
    pub fn apply_imported_filament_slots(&mut self, mut slots: Vec<ThreeMfFilamentSlot>) {
        if slots.is_empty() {
            return;
        }
        if self.tools.is_empty() {
            self.tools.push(ToolConfig::default());
        }
        // When Kubelka-Munk optical colour mixing is active on a multi-tool palette (e.g. CMYKW),
        // preserve `self.tools` as the physical printer filaments and record `slots` as the
        // imported 3MF object's target surface colours.
        if self.slicing.color_mixing.enabled && self.tools.len() >= 2 {
            let max_tool_idx = self.tools.len().saturating_sub(1);
            for (i, slot) in slots.iter_mut().enumerate() {
                slot.tool_index = i.min(max_tool_idx);
            }
            self.filament_slots = slots;
            return;
        }
        let template_tool = self
            .active_tool()
            .cloned()
            .unwrap_or_else(ToolConfig::default);
        while self.tools.len() < slots.len() {
            let new_idx = self.tools.len();
            let next_id = self
                .tools
                .iter()
                .map(|t| t.id)
                .max()
                .map_or(0, |m| m + 1)
                .max(new_idx as u32);
            let mut new_tool = template_tool.clone();
            new_tool.id = next_id;
            if let Some(slot_info) = slots.get(new_idx) {
                new_tool.name = format!(
                    "T{next_id} - {:.2}mm ({} {})",
                    new_tool.nozzle_diameter_mm, slot_info.filament_type, slot_info.color_hex
                );
            } else {
                new_tool.name = format!("T{next_id} - {:.2}mm", new_tool.nozzle_diameter_mm);
            }
            self.tools.push(new_tool);
        }
        let max_tool_idx = self.tools.len().saturating_sub(1);
        for (i, slot) in slots.iter_mut().enumerate() {
            let t_idx = i.min(max_tool_idx);
            slot.tool_index = t_idx;
            if let Some(tool) = self.tools.get_mut(t_idx) {
                if !slot.filament_type.trim().is_empty() {
                    tool.apply_filament_type_defaults(&slot.filament_type);
                }
                tool.set_color_from_srgba(slot.color_srgba);
            }
        }
        self.filament_slots = slots;
    }

    /// Returns the resolved tool index into `self.tools` used for support base structures
    /// (`slicing.support_tool_index` if set and valid, otherwise `active_tool_index`).
    pub fn support_tool_index_resolved(&self) -> usize {
        if self.tools.is_empty() {
            return 0;
        }
        let max_idx = self.tools.len() - 1;
        match self.slicing.support_tool_index {
            Some(idx) => idx.min(max_idx),
            None => self.active_tool_index.min(max_idx),
        }
    }

    /// Returns the tool configuration used for support base structures (`Support`).
    pub fn support_tool(&self) -> Option<&ToolConfig> {
        if self.tools.is_empty() {
            None
        } else {
            self.tools.get(self.support_tool_index_resolved())
        }
    }

    /// Returns the resolved tool index into `self.tools` used for dense support interface structures
    /// (`slicing.support_interface_tool_index` if set, otherwise `support_tool_index_resolved()`).
    pub fn support_interface_tool_index_resolved(&self) -> usize {
        if self.tools.is_empty() {
            return 0;
        }
        let max_idx = self.tools.len() - 1;
        match self.slicing.support_interface_tool_index {
            Some(idx) => idx.min(max_idx),
            None => self.support_tool_index_resolved(),
        }
    }

    /// Returns the tool configuration used for dense support interface structures (`SupportInterface`).
    pub fn support_interface_tool(&self) -> Option<&ToolConfig> {
        if self.tools.is_empty() {
            None
        } else {
            self.tools.get(self.support_interface_tool_index_resolved())
        }
    }

    /// Syncs the active tool's filament material fields into `self.gcode` and `self.filament_preset_name`.
    pub fn sync_gcode_from_active_tool(&mut self) {
        let Some(tool) = self.active_tool().cloned() else {
            return;
        };
        if !tool.filament_preset_name.trim().is_empty() {
            self.filament_preset_name = tool.filament_preset_name;
        }
        if !tool.filament_type.trim().is_empty() {
            self.gcode.filament_type = tool.filament_type;
        }
        if tool.filament_density_g_cm3.is_finite() && tool.filament_density_g_cm3 > 0.1 {
            self.gcode.filament_density_g_cm3 = tool.filament_density_g_cm3;
        }
        if tool.extrusion_multiplier.is_finite() && tool.extrusion_multiplier > 0.1 {
            self.gcode.extrusion_multiplier = tool.extrusion_multiplier;
        }
        self.gcode.fan_speed_percent = tool.fan_speed_percent.clamp(0.0, 100.0);
        self.gcode.min_fan_speed_percent = tool.min_fan_speed_percent.clamp(0.0, 100.0);
        self.gcode.max_fan_speed_percent = tool
            .max_fan_speed_percent
            .clamp(self.gcode.min_fan_speed_percent, 100.0);
        self.gcode.bridge_fan_speed_percent = tool.bridge_fan_speed_percent.clamp(0.0, 100.0);
        self.gcode.wave_overhang_fan_speed_percent =
            tool.wave_overhang_fan_speed_percent.clamp(0.0, 100.0);
        if tool.pa_low_flow_s.is_finite() && tool.pa_low_flow_s >= 0.0 {
            self.gcode.pa_low_flow_s = tool.pa_low_flow_s;
        }
        if tool.pa_high_flow_s.is_finite() && tool.pa_high_flow_s >= 0.0 {
            self.gcode.pa_high_flow_s = tool.pa_high_flow_s;
        }
        self.gcode.use_pa_flow_table = tool.use_pa_flow_table;
        self.gcode.pa_flow_table = tool.pa_flow_table.clone();
        if tool.swell_low.is_finite() && tool.swell_low >= 1.0 {
            self.gcode.swell_low = tool.swell_low;
        }
        if tool.swell_high.is_finite() && tool.swell_high >= 1.0 {
            self.gcode.swell_high = tool.swell_high;
        }
    }

    /// Syncs `self.gcode` filament material fields back into the active tool (`self.tools[active_tool_index]`).
    pub fn sync_active_tool_from_gcode(&mut self) {
        if self.tools.is_empty() {
            return;
        }
        let idx = self.active_tool_index.min(self.tools.len() - 1);
        let preset_name = self.filament_preset_name.clone();
        let g = &self.gcode;
        if let Some(tool) = self.tools.get_mut(idx) {
            if !preset_name.trim().is_empty() {
                tool.filament_preset_name = preset_name;
            }
            tool.filament_type = g.filament_type.clone();
            tool.filament_density_g_cm3 = g.filament_density_g_cm3;
            tool.extrusion_multiplier = g.extrusion_multiplier;
            tool.fan_speed_percent = g.fan_speed_percent;
            tool.min_fan_speed_percent = g.min_fan_speed_percent;
            tool.max_fan_speed_percent = g.max_fan_speed_percent;
            tool.bridge_fan_speed_percent = g.bridge_fan_speed_percent;
            tool.wave_overhang_fan_speed_percent = g.wave_overhang_fan_speed_percent;
            tool.pa_low_flow_s = g.pa_low_flow_s;
            tool.pa_high_flow_s = g.pa_high_flow_s;
            tool.use_pa_flow_table = g.use_pa_flow_table;
            tool.pa_flow_table = g.pa_flow_table.clone();
            tool.swell_low = g.swell_low;
            tool.swell_high = g.swell_high;
        }
    }

    /// Updates `eikonal.voxel_size_mm` from the active tool's `nozzle_diameter_mm` and
    /// `slicing.layer_height.target_mm` when `eikonal.auto_voxel_size` is enabled.
    /// Returns `true` when `sync_auto_voxel_size` would modify `eikonal.voxel_size_mm` or
    /// `eikonal.coarse_grid_ratio`, allowing callers to avoid dirtying `ResMut<SlicerConfig>` every frame.
    pub fn needs_auto_voxel_sync(&self) -> bool {
        if self.eikonal.auto_voxel_size {
            let nozzle_mm = self
                .active_tool()
                .map(|t| t.nozzle_diameter_mm)
                .unwrap_or(0.40);
            let target = compute_auto_fine_voxel_size_mm(
                nozzle_mm,
                self.slicing.layer_height.target_mm,
            );
            if (self.eikonal.voxel_size_mm - target).abs() > 1.0e-6 {
                return true;
            }
        }
        self.eikonal.coarse_grid_ratio != self.eikonal.coarse_grid_ratio.clamp(2, 8)
    }

    pub fn sync_auto_voxel_size(&mut self) {
        if self.eikonal.auto_voxel_size {
            let nozzle_mm = self
                .active_tool()
                .map(|t| t.nozzle_diameter_mm)
                .unwrap_or(0.40);
            self.eikonal.voxel_size_mm = compute_auto_fine_voxel_size_mm(
                nozzle_mm,
                self.slicing.layer_height.target_mm,
            );
        }
        self.eikonal.coarse_grid_ratio = self.eikonal.coarse_grid_ratio.clamp(2, 8);
    }

    /// Queries the nozzle's local orthonormal frame at `position_bed` moving along `travel_dir_bed`.
    pub fn query_nozzle_frame(&self, position_bed: Vec3, travel_dir_bed: Vec3) -> NozzleFrame {
        self.machine.query_nozzle_frame(position_bed, travel_dir_bed)
    }

    /// Queries the unit gravity direction vector in bed coordinates at `position_bed`.
    pub fn query_gravity_bed(&self, position_bed: Vec3) -> Vec3 {
        self.machine.query_gravity_bed(position_bed)
    }

    /// Returns the 3D viewport scene position of the printer's G-code `(0, 0, 0)` origin.
    ///
    /// In Manifold2's scene coordinate system, `Vec3::ZERO` is always the center of the build plate
    /// (the default spawn location for objects and the origin for spiral auto-arrangement).
    /// - For rectangular beds with `gcode_origin_at_bed_center == false`, the printer's G-code
    ///   origin `(0, 0, 0)` is at the front-left corner `(-width_x / 2, -depth_y / 2, 0)`.
    /// - For circular beds or when `gcode_origin_at_bed_center == true`, the printer's G-code
    ///   origin `(0, 0, 0)` is at the bed center `(0, 0, 0)`.
    pub fn gcode_origin_scene_pos(&self) -> Vec3 {
        if self.gcode.gcode_origin_at_bed_center || self.bed.shape == BedShape::Circular {
            Vec3::ZERO
        } else {
            Vec3::new(-0.5 * self.bed.width_x, -0.5 * self.bed.depth_y, 0.0)
        }
    }

    /// Returns the translation offset added to scene coordinates (where `(0, 0)` is bed center)
    /// to obtain printer G-code coordinates (where `(0, 0)` is at [`Self::gcode_origin_scene_pos`]).
    pub fn scene_to_gcode_offset(&self) -> Vec3 {
        -self.gcode_origin_scene_pos()
    }

    /// Resolves the purge tower's `(center_xy_scene, [width_mm, depth_mm])` in scene build-plate
    /// coordinates (`(0, 0)` at bed center), given an optional `([min_x, min_y], [max_x, max_y])`
    /// bounding box of printable objects on the plate and `swaps_per_layer`.
    pub fn resolve_purge_tower_footprint_scene(
        &self,
        objects_aabb_xy: Option<([f32; 2], [f32; 2])>,
        swaps_per_layer: usize,
    ) -> ([f32; 2], [f32; 2]) {
        let noz_d = self
            .active_tool()
            .map(|t| t.nozzle_diameter_mm)
            .unwrap_or(0.40);
        let (width_x, depth_y) = self.gcode.effective_purge_tower_dimensions_for_swaps_mm(
            self.slicing.layer_height.target_mm,
            noz_d,
            swaps_per_layer,
        );
        let edge_margin = self.arrangement.bed_edge_margin_mm.max(4.0);
        let half_bed_x = (0.5 * self.bed.width_x - edge_margin - 0.5 * width_x).max(0.0);
        let half_bed_y = (0.5 * self.bed.depth_y - edge_margin - 0.5 * depth_y).max(0.0);

        if !self.gcode.purge_tower_auto_position {
            let cx = self.gcode.purge_tower_position_xy[0].clamp(-half_bed_x, half_bed_x);
            let cy = self.gcode.purge_tower_position_xy[1].clamp(-half_bed_y, half_bed_y);
            return ([cx, cy], [width_x, depth_y]);
        }

        let ([min_x, min_y], [max_x, max_y]) =
            objects_aabb_xy.unwrap_or(([-20.0, -20.0], [20.0, 20.0]));
        let clearance = self.arrangement.part_clearance_mm.max(8.0);
        let obj_cx = 0.5 * (min_x + max_x);
        let obj_cy = 0.5 * (min_y + max_y);

        let candidates = [
            // 1. Rear of objects (+Y)
            [obj_cx, max_y + clearance + 0.5 * depth_y],
            // 2. Front of objects (-Y)
            [obj_cx, min_y - clearance - 0.5 * depth_y],
            // 3. Right of objects (+X)
            [max_x + clearance + 0.5 * width_x, obj_cy],
            // 4. Left of objects (-X)
            [min_x - clearance - 0.5 * width_x, obj_cy],
        ];

        let mut chosen = candidates[0];
        for cand in candidates {
            if cand[0].abs() <= half_bed_x && cand[1].abs() <= half_bed_y {
                chosen = cand;
                break;
            }
        }
        let cx = chosen[0].clamp(-half_bed_x, half_bed_x);
        let cy = chosen[1].clamp(-half_bed_y, half_bed_y);
        ([cx, cy], [width_x, depth_y])
    }

    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn from_toml_str(s: &str) -> Result<Self, toml::de::Error> {
        let mut cfg: Self = toml::from_str(s)?;
        let has_explicit_protocol = toml::from_str::<toml::Value>(s)
            .ok()
            .and_then(|v| v.get("network").and_then(|n| n.get("protocol")).cloned())
            .is_some();
        if !has_explicit_protocol {
            cfg.network.protocol = PrinterNetworkProtocol::default_for_printer(
                cfg.gcode.gcode_dialect,
                &cfg.printer_preset_name,
            );
            if cfg.network.protocol == PrinterNetworkProtocol::PrusaLink
                && cfg.network.username.trim().is_empty()
            {
                cfg.network.username = "maker".to_string();
            }
        }
        Ok(cfg)
    }
}

/// Structured documentation entry for a single configuration parameter.
/// Used both to render interactive `?` help popups in the UI and to generate
/// complete Markdown reference documentation via [`generate_parameter_docs_markdown`].
#[derive(Clone, Copy, Debug)]
pub struct ParameterDoc {
    /// Hierarchical dotted parameter key (e.g. `"gcode.extrusion_multiplier"`).
    pub key: &'static str,
    /// Human-readable category grouping.
    pub category: &'static str,
    /// Display title for popups and reference tables.
    pub title: &'static str,
    /// Physical units or value range description (empty if unitless/boolean).
    pub units: &'static str,
    /// Default value formatted as a string.
    pub default_value: &'static str,
    /// Concise 1-sentence summary shown at the top of the help popup.
    pub summary: &'static str,
    /// Detailed explanation of the physical/geometric behavior and tuning advice.
    pub details: &'static str,
}

/// Complete structured parameter documentation catalog for Manifold2.
pub const PARAMETER_DOCS: &[ParameterDoc] = &[
    // --- Eikonal Field & Orientation Hints ---
    ParameterDoc {
        key: "eikonal.order_field_mode",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Order Field Mode (Non-Planar Eikonal vs. Height-Only Planar)",
        units: "",
        default_value: "Constrained Non-Planar (Eikonal)",
        summary: "Selects whether the slicing order field τ(x) is solved via the 3D Constrained Non-Planar Eikonal solver or evaluated as a linear height field along the queried local nozzle axis for planar slicing.",
        details: "In 'Constrained Non-Planar (Eikonal)' mode, τ(x) is solved iteratively subject to 5/6-axis tool clearance cones, overhang conformal/orthogonal surface bias, and soft orientation hints. In 'Height-Only (Planar Slicing)' mode, τ(x) = max(0, x · z_nozzle(x) - z_min,bed) is evaluated directly along the queried local nozzle axis (AGENTS.md Rule 1) with zero tool tilt, producing flat planar layers perpendicular to z_nozzle while retaining full 3D SDF shell classification, variable layer heights, bridging, and causal overhang/bridge support detection.",
    },
    ParameterDoc {
        key: "eikonal.voxel_size_mm",
        category: "Volumetric Fields & Eikonal Solver",
        title: "OpenVDB Fine Voxel Size",
        units: "mm",
        default_value: "0.25 mm",
        summary: "Spatial resolution of the fine OpenVDB boundary-shell signed-distance and Eikonal grids.",
        details: "Smaller voxel sizes capture finer geometric detail, thin walls, and sharper non-planar curvature transitions. When 'Auto Voxel Size' is enabled, this scales automatically with nozzle diameter and target layer height (0.375 * d_nozzle + 0.50 * h_target).",
    },
    ParameterDoc {
        key: "eikonal.auto_voxel_size",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Auto Fine Voxel Size (Nozzle + Layer Height)",
        units: "",
        default_value: "true",
        summary: "Automatically scales the fine OpenVDB voxel size from nozzle diameter and target layer height.",
        details: "Sets the fine voxel size to 0.375 * d_nozzle + 0.50 * h_target (0.25 mm for a 0.4 mm nozzle at 0.2 mm layers; 0.45 mm for a 0.8 mm nozzle at 0.3 mm layers) so that thin-walled curved parts (~2x nozzle diameter) always span at least 3-5 fine voxels while scaling appropriately for larger nozzles.",
    },
    ParameterDoc {
        key: "eikonal.enable_multi_resolution_grid",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Dual-Grid Multi-Resolution (Coarse Core + Fine Shell)",
        units: "",
        default_value: "true",
        summary: "Uses a coarse full-interior grid for global Eikonal propagation and a fine narrow-band grid in the outer shell.",
        details: "Eliminates the O(L^3 / dx_fine^3) memory and fast-sweeping bottleneck on large build volumes. The deep interior core (sparse infill region) is solved on a coarse grid (e.g. 4x voxel size = 64x fewer interior voxels), while the outer boundary shell (-T_shell <= phi_sdf <= 0) is voxelized and refined at fine resolution with conformal shell mesh subdivision.",
    },
    ParameterDoc {
        key: "eikonal.coarse_grid_ratio",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Coarse Interior Grid Ratio",
        units: "× fine voxel",
        default_value: "4×",
        summary: "Multiplier between the coarse interior core voxel size and the fine boundary-shell voxel size.",
        details: "A 4× ratio reduces interior core voxel count and Eikonal sweeping cost by 64× (4^3) while keeping global arrival-time wavefronts, branch saddle detection, and sparse infill layer spacing smooth and accurate.",
    },
    ParameterDoc {
        key: "eikonal.narrow_band_width_voxels",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Narrow-Band Half-Width",
        units: "voxels",
        default_value: "6.0 voxels",
        summary: "Half-width of the active OpenVDB level-set narrow band around the object boundary.",
        details: "Controls how many voxel layers outside the surface are allocated in the sparse OpenVDB tree before flood-filling the interior.",
    },
    ParameterDoc {
        key: "eikonal.solver_iterations",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Eikonal Solver Iterations",
        units: "sweeps",
        default_value: "4",
        summary: "Number of Gauss-Seidel / Fast-Sweeping passes for the anisotropic Eikonal field.",
        details: "More iterations improve convergence when strong surface/point orientation hints or complex multi-branch topologies bend the arrival-time field.",
    },
    ParameterDoc {
        key: "eikonal.curvature_regularization",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Curvature Regularization",
        units: "0.0 .. 1.0",
        default_value: "0.15",
        summary: "Laplacian smoothing weight applied to the target director field before Eikonal integration.",
        details: "Prevents sharp creases or self-intersecting shocks in the conformal slicing isosurfaces when adjacent surface hints disagree.",
    },
    ParameterDoc {
        key: "eikonal.default_surface_hint_depth_mm",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Default Surface Hint Depth",
        units: "mm",
        default_value: "8.0 mm",
        summary: "Default inward influence distance for newly placed surface tangency/orthogonality hints.",
        details: "Determines how deep into the part interior a B-Rep face or mesh patch hint steers the Eikonal gradient (∇τ).",
    },
    ParameterDoc {
        key: "eikonal.default_point_hint_radius_mm",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Default 3D Point Hint Radius",
        units: "mm",
        default_value: "12.0 mm",
        summary: "Default spherical influence radius for newly placed 3D point orientation hints.",
        details: "Within this radius, the Eikonal layer normal is softly steered toward the 3D arrow direction using a smooth Wendland radial falloff.",
    },
    ParameterDoc {
        key: "eikonal.default_hint_weight",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Default Hint Soft Weight",
        units: "0.05 .. 1.0",
        default_value: "0.85",
        summary: "Relative blending strength of newly placed orientation hints against gravity/nozzle defaults.",
        details: "Hints act as soft constraints: they steer the layer normal where feasible but never override hard toolhead clearance or maximum slope limits.",
    },
    ParameterDoc {
        key: "eikonal.enable_overhang_orientation_bias",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Overhang Conformal / Orthogonal Surface Bias",
        units: "",
        default_value: "true",
        summary: "Automatically steers Eikonal layer orientation between orthogonal and conformal based on the gravity-aware overhang field.",
        details: "Uses the local signed overhang angle θ_ovh = arcsin(∇φ_sdf · g_bed) ∈ [-90°, +90°] to bias slicing isosurfaces toward orthogonal (∇τ ⊥ n_surf) on walls and moderate slopes/overhangs (default 30° supported to 60° overhang), and toward conformal (∇τ ∥ ±n_surf) on shallow supported roofs/domes (< -30°) and steep overhangs/ceilings (> +60°).",
    },
    ParameterDoc {
        key: "eikonal.overhang_bias_weight",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Overhang Surface Bias Weight",
        units: "0.0 .. 1.0",
        default_value: "0.75",
        summary: "Soft blending weight of the automatic overhang-driven conformal/orthogonal surface orientation bias.",
        details: "Controls how strongly the boundary overhang regime steers the Eikonal layer normal and 5/6-axis tool orientation before hard tool clearance cone clamping. Explicit user surface or point hints always take precedence where placed.",
    },
    ParameterDoc {
        key: "eikonal.orthogonal_supported_angle_deg",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Orthogonal Band Supported Limit",
        units: "° supported",
        default_value: "30.0°",
        summary: "Supported slope angle from vertical below which the surface bias transitions from conformal to orthogonal.",
        details: "Corresponds to signed overhang angle θ_min = -orthogonal_supported_angle_deg (default -30°, i.e., 30° supported). Upward-facing surfaces flatter than this angle (θ_ovh < -30°, such as shallow domes and top skins) bias toward conformal layers (∇τ ∥ +n_surf) to eliminate stair-stepping, while steeper walls (θ_ovh ≥ -30°) bias toward orthogonal layers (∇τ ⊥ n_surf).",
    },
    ParameterDoc {
        key: "eikonal.orthogonal_overhang_angle_deg",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Orthogonal Band Overhang Limit",
        units: "° overhang",
        default_value: "60.0°",
        summary: "Overhang angle past vertical up to which the surface bias stays orthogonal before transitioning to conformal.",
        details: "Corresponds to signed overhang angle θ_max = +orthogonal_overhang_angle_deg (default +60°, i.e., 60° overhang). Overhangs up to this angle bias toward orthogonal layers (∇τ ⊥ n_surf) so each layer tilts to support the overhang face at 90°, whereas steeper overhangs and bridge ceilings (θ_ovh > +60°) transition smoothly to conformal layers (∇τ ∥ -n_surf).",
    },
    ParameterDoc {
        key: "eikonal.overhang_bias_transition_deg",
        category: "Volumetric Fields & Eikonal Solver",
        title: "Overhang Bias Smooth Transition Width",
        units: "°",
        default_value: "15.0°",
        summary: "Angular width of the C¹ cubic Hermite smoothstep transition between orthogonal and conformal regimes.",
        details: "Blends the orthogonal and conformal target directions smoothly over [θ_min - 0.5·Δθ, θ_min + 0.5·Δθ] and [θ_max - 0.5·Δθ, θ_max + 0.5·Δθ] so the target director field has no angular discontinuities across curved surfaces.",
    },

    // --- Non-Planar Slicing & Variable Layer Height ---
    ParameterDoc {
        key: "slicing.layer_height.target_mm",
        category: "Non-Planar Layer Slicing",
        title: "Target Layer Thickness",
        units: "mm",
        default_value: "0.20 mm",
        summary: "Nominal layer thickness along the local surface normal between consecutive conformal isosurfaces.",
        details: "Because non-planar isosurfaces expand and contract across curved geometry, the bidirectional branch selector chooses isovalues so the mean normal spacing matches this target while respecting [Min, Max] bounds.",
    },
    ParameterDoc {
        key: "slicing.layer_height.min_mm",
        category: "Non-Planar Layer Slicing",
        title: "Minimum Layer Thickness",
        units: "mm",
        default_value: "0.08 mm",
        summary: "Lower bound on local layer thickness where conformal layers pinch or converge.",
        details: "Prevents nozzle scraping or starved extrusion when non-planar layers compress over high-curvature regions.",
    },
    ParameterDoc {
        key: "slicing.layer_height.max_mm",
        category: "Non-Planar Layer Slicing",
        title: "Maximum Layer Thickness",
        units: "mm",
        default_value: "0.32 mm",
        summary: "Upper bound on local layer thickness where conformal layers fan out.",
        details: "Should not exceed ~75-80% of the nozzle diameter so extruded beads maintain adequate inter-layer squish and bond strength.",
    },
    ParameterDoc {
        key: "slicing.layer_height.first_layer_mm",
        category: "Non-Planar Layer Slicing",
        title: "First Layer Thickness",
        units: "mm",
        default_value: "0.20 mm",
        summary: "Target thickness of the initial build-plate adhesion layer.",
        details: "A slightly thicker first layer (e.g. 0.20-0.25 mm for a 0.4 mm nozzle) tolerates minor bed unevenness and improves first-layer adhesion.",
    },
    ParameterDoc {
        key: "slicing.layer_height.top_layer_mm",
        category: "Non-Planar Layer Slicing",
        title: "Top Layer Thickness",
        units: "mm",
        default_value: "0.20 mm",
        summary: "Target thickness for terminal top surface layers of each branch.",
        details: "Reducing top layer thickness produces smoother conformal top skins with finer step resolution.",
    },
    ParameterDoc {
        key: "slicing.max_nonplanar_slope_deg",
        category: "Non-Planar Layer Slicing",
        title: "Maximum Non-Planar Slope Angle",
        units: "deg (°)",
        default_value: "35.0°",
        summary: "Maximum allowed angle between the isosurface normal (∇τ) and the nozzle axis.",
        details: "Clamps the Eikonal gradient cone so conformal layers never tilt steeper than your nozzle/fan shroud clearance allows.",
    },
    ParameterDoc {
        key: "slicing.enable_auto_conformal_skin",
        category: "Non-Planar Layer Slicing",
        title: "Auto Conformal SDF Surface Skin",
        units: "bool",
        default_value: "false",
        summary: "Automatically detects upward-facing exit surfaces where the order field arrives obliquely and slices N conformal SDF skin layers parallel to φ_sdf = 0.",
        details: "Erodes the underlying core SDF by D_erode = N * h_top across qualifying surface patches (filtered by two-stage 3D tool-clearance collision checks against rising protrusions and already-printed core geometry) so core layers terminate early, then schedules N constant-thickness conformal SDF offset layers at τ_completion(P) + m * 1e-3.",
    },
    ParameterDoc {
        key: "slicing.conformal_skin_layers",
        category: "Non-Planar Layer Slicing",
        title: "Conformal SDF Surface Skin Layers (N)",
        units: "layers",
        default_value: "3",
        summary: "Default number of conformal SDF offset skin layers (1..12) sliced parallel to φ_sdf = 0 on automatic or manually selected conformal skin surfaces.",
        details: "Each skin layer m ∈ {1..N} is extracted from the eroded SDF level set φ_sdf(x) = -(N - m + 0.15) * h_top and printed with dense perimeter + solid infill toolpaths.",
    },
    ParameterDoc {
        key: "slicing.conformal_skin_min_oblique_deg",
        category: "Non-Planar Layer Slicing",
        title: "Conformal Skin Minimum Obliqueness Angle",
        units: "deg (°)",
        default_value: "12.0°",
        summary: "Minimum angle between the order-field gradient (∇τ) and the outward surface normal (∇φ_sdf) required to trigger automatic conformal skinning.",
        details: "Prevents flat horizontal roofs that are already parallel to the slicing layers from being redundantly re-sliced as conformal skin patches.",
    },
    ParameterDoc {
        key: "slicing.conformal_skin_max_slope_deg",
        category: "Non-Planar Layer Slicing",
        title: "Conformal Skin Maximum Surface Slope",
        units: "deg (°)",
        default_value: "60.0°",
        summary: "Maximum surface slope relative to the local nozzle axis (z_nozzle) eligible for automatic conformal skinning.",
        details: "Restricts automatic conformal skin detection to upward-facing sloped decks, roofs, and domes within the toolhead's printable slope envelope.",
    },
    ParameterDoc {
        key: "slicing.one_perimeter_on_conformal_patches",
        category: "Non-Planar Layer Slicing",
        title: "One Perimeter on Conformal Patches",
        units: "bool",
        default_value: "true",
        summary: "Prints only a single outer perimeter wall on the outermost layer (m = N) of each conformal patch, replacing inner walls with solid infill.",
        details: "Eliminates multiple concentric inner-wall rings around cutouts and edges on the visible exterior conformal skin surface while keeping full inner walls on deeper patch layers (m < N).",
    },
    ParameterDoc {
        key: "slicing.enable_top_surface_lofting",
        category: "Shell & Toolpath Generation",
        title: "Top-Surface Lofting",
        units: "bool",
        default_value: "true",
        summary: "Lifts exposed top-surface InnerWall, SolidInfill, and GapFill extrusions along the local nozzle axis toward the CAD surface and scales bead height/volume to compensate.",
        details: "On non-conformal layers, vertices not covered by the next layer (such as shallow slopes just above the conformal cap angle or recessed top ledges) are lifted along the local nozzle axis (z_nozzle) up to layer_height.max_mm while tapering smoothly into the next layer's perimeter and respecting conformal skin caps.",
    },
    ParameterDoc {
        key: "slicing.orient_outer_surfaces_to_normal",
        category: "Shell & Toolpath Generation",
        title: "Orient Tool to Outer Surface Normal (Multi-Axis)",
        units: "bool",
        default_value: "true",
        summary: "On multi-axis tools, orients outer surfaces parallel (or almost parallel) to the outward surface normal if reachable; otherwise uses the isosurface normal.",
        details: "When enabled on a rotational tool (`has_rotational_axes`), outer walls and outermost conformal skin layers check whether clamping the outward surface normal (∇φ_sdf / |∇φ_sdf|) to the bed-safe tool tilt cone leaves a residual angle within `outer_surface_parallel_angle_deg`. If so (and free of self-collision), the tool aligns with that clamped surface normal; otherwise it falls back to the layer's isosurface normal (∇τ / |∇τ|).",
    },
    ParameterDoc {
        key: "slicing.outer_surface_parallel_angle_deg",
        category: "Shell & Toolpath Generation",
        title: "Outer Surface Almost-Parallel Angle Threshold",
        units: "deg (°)",
        default_value: "15.0°",
        summary: "Maximum angle between the reachable clamped tool axis and the outward surface normal considered 'almost parallel' on outer surfaces.",
        details: "If the angle between the outward surface normal n_surf and the closest reachable bed-safe tool axis a_surf is at most this threshold (default 15°), outer surface extrusions orient along a_surf. If n_surf is steeper than the reachable cone by more than this threshold (such as a 90° vertical wall on a 45°-max-tilt machine), the tool falls back to the isosurface normal instead of tilting into the wall.",
    },

    // --- Shell & Toolpath Generation ---
    ParameterDoc {
        key: "slicing.shell_thickness_mm",
        category: "Shell & Toolpath Generation",
        title: "Conformal 3D Shell Thickness",
        units: "mm",
        default_value: "0.80 mm",
        summary: "True 3D Euclidean thickness of the dense outer skin measured via the object's signed distance field (-φ_sdf <= T_shell).",
        details: "Unlike planar slicers that count top/bottom layers vertically, Manifold2 enforces a uniform 3D shell thickness everywhere (roofs, floors, and sloped walls) using the OpenVDB SDF.",
    },
    ParameterDoc {
        key: "slicing.inner_wall_count",
        category: "Shell & Toolpath Generation",
        title: "Inner Wall Loop Count",
        units: "loops",
        default_value: "2",
        summary: "Number of concentric inner perimeter loops printed inside the outer wall.",
        details: "Inner walls back up the outer perimeter and provide structural stiffness before transitioning to solid or sparse infill.",
    },
    ParameterDoc {
        key: "slicing.brick_layer_mode",
        category: "Shell & Toolpath Generation",
        title: "Brick Layers (Perimeter Interlocking)",
        units: "",
        default_value: "Standard (Aligned Walls)",
        summary: "Staggers perimeter extrusions across layers laterally (running bond), vertically (+0.5h along z_nozzle), or both so each extrusion binds to two extrusions on the previous layer.",
        details: "Lateral Seam Stagger shifts inner wall centerlines by +0.5*w_inner on odd layers (widening Inner Wall 1 to 1.5*w_inner) so every bead straddles the seam between two beads below while keeping the outer wall crisp. Vertical Half-Layer Interlock shifts odd-indexed inner walls (1, 3, ...) by +0.5*h_layer along the local nozzle axis (with 0.5*h starter and cap passes on the first and top layers) and orders passes in monotonically increasing elevation so the nozzle tip never dips between raised walls.",
    },
    ParameterDoc {
        key: "slicing.min_extrusion_length_mm",
        category: "Shell & Toolpath Generation",
        title: "Minimum Extrusion Path Length",
        units: "mm",
        default_value: "0.80 mm",
        summary: "Shortest isolated gap-fill or infill segment that will be emitted instead of culled.",
        details: "Filters out microscopic islands shorter than ~2x nozzle diameter that would otherwise cause blobs and unnecessary retractions.",
    },
    ParameterDoc {
        key: "slicing.solid_infill_pattern",
        category: "Shell & Toolpath Generation",
        title: "Solid Shell Infill Pattern",
        units: "",
        default_value: "Monotonic",
        summary: "Toolpath pattern used inside the dense 3D shell band (-φ_sdf <= T_shell).",
        details: "Monotonic lines alternate direction by 90° each layer for flat, ridge-free skins; Concentric follows the 3D shell boundary inward.",
    },
    ParameterDoc {
        key: "slicing.sparse_infill_pattern",
        category: "Shell & Toolpath Generation",
        title: "Sparse Core Infill Pattern",
        units: "",
        default_value: "Gyroid (3D TPMS)",
        summary: "Volumetric infill pattern inside the core interior (-φ_sdf > T_shell).",
        details: "Supports true 3D Triply Periodic Minimal Surfaces (Gyroid, Schwarz-P, Schwarz-D) intersected directly with curved non-planar isosurfaces, as well as Rectilinear, Grid, Triangles, Honeycomb, and Cubic.",
    },
    ParameterDoc {
        key: "slicing.infill_density_percent",
        category: "Shell & Toolpath Generation",
        title: "Sparse Infill Density",
        units: "%",
        default_value: "20.0%",
        summary: "Target volume fraction of sparse infill in the core interior.",
        details: "Determines the spatial period/pitch of TPMS lattices or line spacing of 2D/3D infill patterns. Set to 0% for hollow parts or 100% for solid parts.",
    },
    ParameterDoc {
        key: "slicing.infill_angle_deg",
        category: "Shell & Toolpath Generation",
        title: "Base Infill Orientation Angle",
        units: "deg (°)",
        default_value: "45.0°",
        summary: "In-plane rotation angle of infill lattices and monotonic/rectilinear rasters in bed XY coordinates.",
        details: "Rotates the infill coordinate frame around the bed Z axis to align structural ribs with primary load directions.",
    },
    ParameterDoc {
        key: "slicing.line_widths",
        category: "Shell & Toolpath Generation",
        title: "Arachne-Style Variable Line Widths (Target / Min / Max)",
        units: "mm",
        default_value: "0.42 / 0.28 / 0.56 mm",
        summary: "Target, minimum, and maximum extruded bead widths for Outer Walls, Inner Walls, Solid Infill, and Sparse Infill.",
        details: "Medial-axis adaptive bead sizing dynamically widens or narrows walls within [Min, Max] to fill thin wedges without leaving voids or requiring tiny gap-fill fragments.",
    },
    ParameterDoc {
        key: "slicing.overhang_angle_threshold_deg",
        category: "Shell & Toolpath Generation",
        title: "Overhang Angle Threshold",
        units: "deg (°)",
        default_value: "45.0°",
        summary: "Overhang angle from vertical (derived from the gravity-aware overhang field) above which unsupported extrusions use Bridging or Wave Overhangs.",
        details: "Evaluated against the true bed-coordinate gravity direction via the OpenVDB overhang field.",
    },
    ParameterDoc {
        key: "slicing.max_bridge_length_mm",
        category: "Shell & Toolpath Generation",
        title: "Maximum Bridge Length",
        units: "mm",
        default_value: "40.0 mm",
        summary: "Maximum 3D straight-line span length for circular Bridging extrusions across unsupported gaps.",
        details: "Unsupported spans with accessible supported anchors on both sides within this distance are bridged with straight-line circular extrusions; longer or one-sided spans use inside-out Wave Overhangs.",
    },
    ParameterDoc {
        key: "slicing.wave_overhang_overlap_fraction",
        category: "Shell & Toolpath Generation",
        title: "Wave Overhang Overlap Fraction",
        units: "ratio",
        default_value: "0.08 (8%)",
        summary: "Lateral overlap with the adjacent existing extrusion as a fraction of standard line width.",
        details: "Wave overhang passes are ordered inside-out and maintain continuous contact at this overlap even when line width changes or the 3D centerline rotates around the existing extrusion, with extrusion volume scaled accordingly.",
    },
    ParameterDoc {
        key: "slicing.infill_filament_mode",
        category: "Shell & Toolpath Generation",
        title: "Sparse Infill Filament / Tool Selection",
        units: "enum",
        default_value: "Follow Object / Region Filament",
        summary: "Selects which extruder tool or filament slot prints Sparse Infill, or 'Auto (Purge into Infill)' to absorb toolchange purges and minimize swaps.",
        details: "Can be set to Follow Object, Auto (uses whichever tool is currently active to avoid extra toolchanges, and routes incoming tools through sparse infill first to flush purge volume), a specific Machine Tool (T0..Tn), or a 3MF / Virtual Filament Slot.",
    },
    ParameterDoc {
        key: "slicing.support_interface_tool_index",
        category: "Support Generation",
        title: "Support Interface Tool / Filament",
        units: "tool",
        default_value: "Follow Support Base Tool",
        summary: "Selects a dedicated extruder tool/material specifically for dense support interface roofs and floors.",
        details: "Allows printing bulk support base columns/trees with the primary model material while using soluble (PVA/HIPS) or breakaway (PETG/PLA) filament exclusively on the dense interface contact layers.",
    },
    ParameterDoc {
        key: "gcode.purge_mode",
        category: "Multi-Filament Purge & Prime Tower",
        title: "Toolchange Purge Mode (Tower vs. Purge into Infill)",
        units: "enum",
        default_value: "Disabled",
        summary: "Selects how residual filament in the nozzle melt zone is purged after a multi-colour toolchange (`T_old -> T_new`).",
        details: "Supports 'Purge Tower' (rectangular prism sized for `min_purge_volume_mm3`), 'Purge into Infill + Minimal Tower Fallback' (flushes `T_new` inside the part's sparse infill first and only deposits any remaining deficit on the non-planar purge tower), and 'Purge into Infill Only'. Because Manifold2 supports 3D Z-travel over `PrintedHeightMap`, the purge tower only grows when a toolchange actually requires tower purging—wasting zero filament on layers without toolchanges!",
    },
    ParameterDoc {
        key: "gcode.min_purge_volume_mm3",
        category: "Multi-Filament Purge & Prime Tower",
        title: "Minimum Toolchange Purge Volume",
        units: "mm³",
        default_value: "45.0 mm³",
        summary: "Minimum polymer volume (mm³) to flush through the nozzle after each toolchange before printing visible exterior walls or shells.",
        details: "In 'Purge into Infill + Minimal Tower Fallback' mode, available sparse infill on the current layer absorbs up to this volume first, and only the residual deficit `max(0, min_purge_volume_mm3 - V_infill)` is extruded onto the purge tower.",
    },
    ParameterDoc {
        key: "gcode.purge_tower_auto_dimensions",
        category: "Multi-Filament Purge & Prime Tower",
        title: "Purge Tower Rectangular Prism Dimensions",
        units: "mm",
        default_value: "Auto (from Min Purge Volume)",
        summary: "Automatically chooses the rectangular prism purge tower width and depth from `min_purge_volume_mm3` and target layer height, or uses custom dimensions.",
        details: "Because non-planar Z-travel is allowed, partial residual purge volumes automatically scale layer thickness and serpentine pass length on top of the tower's current elevation without printing empty placeholder layers.",
    },
    ParameterDoc {
        key: "slicing.enable_support_generation",
        category: "Support Generation",
        title: "Generate Support Structures",
        units: "bool",
        default_value: "true",
        summary: "Generates gravity-aligned support base and support interface toolpaths for regions unreachable by the constrained order field.",
        details: "Detects floating islands, downward-hanging local minima, and non-bridgeable overhangs that exceed the constrained Eikonal layer cone, and projects support structures along gravity (+g_bed) to the build plate or lower part surface.",
    },
    ParameterDoc {
        key: "slicing.support_style",
        category: "Support Generation",
        title: "Support Structure Style (Columnar Grid vs. Non-Planar Tree)",
        units: "enum",
        default_value: "ColumnarGrid",
        summary: "Selects between classic rectilinear columnar supports and organic coalescing Non-Planar Tree supports.",
        details: "Non-Planar Tree supports grow branches from overhang contact tips downward along gravity (+g_bed), steering around the part's 3D SDF φ_sdf(x) to avoid scarring upper part surfaces, coalescing into hollow cylindrical trunks on the build plate, conforming to non-planar layer isosurfaces τ(x), and tilting the nozzle along the 3D branch tangent on 5/6-axis hardware.",
    },
    ParameterDoc {
        key: "slicing.support_on_bed_only",
        category: "Support Generation",
        title: "Support on Build Plate Only",
        units: "bool",
        default_value: "false",
        summary: "Prevents support structures from resting on top of upper model surfaces.",
        details: "In Columnar Grid mode, columns whose downward gravity ray intersects a lower part surface are omitted. In Non-Planar Tree mode, branches originating above the model actively steer outward along +∇φ_sdf(x) up to `tree_branch_angle_deg` to route around lower model features and anchor exclusively on the build plate.",
    },
    ParameterDoc {
        key: "slicing.tree_support_params",
        category: "Support Generation",
        title: "Non-Planar Tree Support Geometry (Branch Angle, Tip & Trunk Diameter, Walls)",
        units: "deg / mm / walls",
        default_value: "45° / 2.4 mm tip / 12.0 mm trunk / 1 wall",
        summary: "Controls maximum branch lean angle, tip contact diameter, merged trunk diameter, and perimeter wall count for Non-Planar Tree supports.",
        details: "Higher branch angles allow tree branches to reach further laterally around bulky lower part geometry to reach the build plate. On 5/6-axis tools (`has_rotational_axes`), the nozzle tilts along the 3D branch centerline tangent so steep leaning branches print self-supportingly without overhang step-over failure.",
    },
    ParameterDoc {
        key: "slicing.seed_order_field_from_supports",
        category: "Support Generation",
        title: "Seed Order Field from Support Contacts",
        units: "bool",
        default_value: "true",
        summary: "Seeds the constrained Eikonal order field τ(x) at unreachable support contact patches.",
        details: "Anchors unreachable boundary overhangs and hanging islands to their anti-gravity height so the constrained order field propagates causally upward from the support interface.",
    },
    ParameterDoc {
        key: "slicing.support_only_unreachable_and_bridges",
        category: "Support Generation",
        title: "Only Support Unreachable Regions & Long Bridges",
        units: "bool",
        default_value: "false",
        summary: "Restricts support generation to regions that are causally unreachable by the constrained order field (floating islands / downward-hanging local minima) and two-pier bridges exceeding `Max Bridge Length`.",
        details: "When enabled, causally reachable one-sided overhangs and cantilevers are left unsupported so they can be printed via non-planar conformal layers or inside-out wave overhangs.",
    },
    ParameterDoc {
        key: "slicing.support_z_gap_mm",
        category: "Support Generation",
        title: "Support Z Contact Gap",
        units: "mm",
        default_value: "0.20 mm",
        summary: "Vertical separation along anti-gravity between the support interface/floor and the object surface.",
        details: "Allows supports to detach cleanly from the printed part without fusing.",
    },
    ParameterDoc {
        key: "slicing.support_xy_gap_mm",
        category: "Support Generation",
        title: "Support XY Clearance Gap",
        units: "mm",
        default_value: "0.50 mm",
        summary: "Minimum 3D signed-distance clearance between support columns and adjacent part walls.",
        details: "Prevents support scanlines from colliding with or scarring vertical/sloped object walls.",
    },
    ParameterDoc {
        key: "slicing.support_interface_layers",
        category: "Support Generation",
        title: "Support Roof Interface Layers",
        units: "layers",
        default_value: "2",
        summary: "Number of dense support interface layers printed immediately below overhanging contact roofs.",
        details: "Provides a smooth, closely-spaced support roof beneath unreachable overhangs while keeping the lower support base coarse and fast to print.",
    },
    ParameterDoc {
        key: "slicing.support_tool_index",
        category: "Support Generation",
        title: "Support Tool / Material",
        units: "tool",
        default_value: "Active Object Tool",
        summary: "Selects which tool (and material/temperature) from the Multi-Tool Registry is used to print support structures.",
        details: "When set to a specific tool (e.g. T1), Support Base and Support Interface paths use that tool's nozzle diameter, rotational limits, and print temperature, and the G-code planner automatically emits toolchange commands (T{id}) and temperature transitions when switching between support and object paths.",
    },
    ParameterDoc {
        key: "slicing.support_base_spacing_mm",
        category: "Support Generation",
        title: "Support Base Line Spacing",
        units: "mm",
        default_value: "2.50 mm",
        summary: "Centerline spacing for coarse support base scanlines.",
        details: "Larger spacing reduces support material consumption and print time.",
    },
    ParameterDoc {
        key: "slicing.support_interface_spacing_mm",
        category: "Support Generation",
        title: "Support Interface Gap Spacing",
        units: "mm",
        default_value: "0.15 mm",
        summary: "Edge-to-edge gap (mm) between adjacent support interface extrusions directly beneath overhangs (0.0 mm = solid 100% touching roof).",
        details: "Center-to-center pitch is line_width + interface_spacing_mm. Setting 0.0 mm produces a 100% solid touching support roof (particularly useful with dedicated breakaway or soluble support tools).",
    },
    ParameterDoc {
        key: "gcode.bridge_speed_mms",
        category: "Speeds & Accelerations",
        title: "Bridge Print Speed",
        units: "mm/s",
        default_value: "35.0 mm/s",
        summary: "Feedrate for straight-line circular Bridge extrusions.",
        details: "Controlled bridging speed keeps the free-spanning circular filament under steady tension while solidifying in the cooling airflow.",
    },
    ParameterDoc {
        key: "gcode.wave_overhang_speed_mms",
        category: "Speeds & Accelerations",
        title: "Wave Overhang Print Speed",
        units: "mm/s",
        default_value: "30.0 mm/s",
        summary: "Feedrate for inside-out Wave Overhang extrusions.",
        details: "Moderate speed gives the laterally-overlapping bead time to bond and solidify against the adjacent supported extrusion.",
    },
    ParameterDoc {
        key: "gcode.bridge_flow_multiplier",
        category: "Filament, Multipliers & Cooling",
        title: "Bridge Extrusion Multiplier",
        units: "ratio",
        default_value: "0.95",
        summary: "Dedicated flow multiplier for circular Bridge extrusions, applied in addition to global EM, die swell, and PA multipliers.",
        details: "Slight under-extrusion (< 1.0) keeps free-air circular bridge strands taut and reduces sag across unsupported gaps.",
    },
    ParameterDoc {
        key: "gcode.wave_overhang_flow_multiplier",
        category: "Filament, Multipliers & Cooling",
        title: "Wave Overhang Extrusion Multiplier",
        units: "ratio",
        default_value: "1.00",
        summary: "Dedicated flow multiplier for Wave Overhang extrusions, applied in addition to the overlap volume adjustment, global EM, die swell, corner, and PA multipliers.",
        details: "Scales the overlap-adjusted extrusion volume of inside-out Wave Overhang passes.",
    },
    ParameterDoc {
        key: "gcode.bridge_fan_speed_percent",
        category: "Filament, Multipliers & Cooling",
        title: "Bridge Cooling Fan Speed",
        units: "%",
        default_value: "100%",
        summary: "Part cooling fan duty cycle during circular Bridge extrusions.",
        details: "Emits M106 before bridge spans to rapidly solidify free-spanning circular extrusions.",
    },
    ParameterDoc {
        key: "gcode.wave_overhang_fan_speed_percent",
        category: "Filament, Multipliers & Cooling",
        title: "Wave Overhang Cooling Fan Speed",
        units: "%",
        default_value: "100%",
        summary: "Part cooling fan duty cycle during inside-out Wave Overhang extrusions.",
        details: "Emits M106 before wave overhang passes to prevent curling or sagging on unsupported perimeters.",
    },

    // --- Filament, Multipliers & Cooling ---
    ParameterDoc {
        key: "gcode.wall_print_order",
        category: "G-code General & Filament",
        title: "Wall Printing Order",
        units: "",
        default_value: "Inner -> Outer -> Backing (In-Out-In)",
        summary: "Sequence in which concentric perimeter loops are extruded on each layer.",
        details: "In-Out-In prints deep inner walls [n..2], then the visible outer wall [0] unconfined for maximum dimensional accuracy, and finally backing wall [1] to lock the outer wall in place. Outside-In prints [0..n] sequentially.",
    },
    ParameterDoc {
        key: "gcode.print_sequence_mode",
        category: "G-code General & Filament",
        title: "Multi-Object Print Sequence",
        units: "",
        default_value: "Adaptive Chunked",
        summary: "Controls how multiple objects on the same build plate are scheduled and interleaved.",
        details: "Adaptive Chunked prints each object in clearance-bounded height chunks calculated from the local nozzle-frame clearance envelope and gantry Z-clearance, leapfrogging neighbors to minimize travel hops while preventing collisions. By Layer synchronizes objects by elevation along up_bed = -gravity_bed in serpentine order with a shared purge tower. Sequential finishes objects one at a time low-to-high.",
    },
    ParameterDoc {
        key: "gcode.gantry_clearance_z_mm",
        category: "G-code General & Filament",
        title: "Gantry Z-Clearance Ceiling",
        units: "mm",
        default_value: "35.0 mm",
        summary: "Maximum height lead above the lowest unfinished neighbor before an X-gantry or crossbar could collide.",
        details: "Caps the safe chunk lead height in Adaptive Chunked mode and warns when Sequential packing exceeds crossbar height. Set to 0.0 for unlimited overhead clearance (e.g. a 6-axis robot arm without a gantry crossbar).",
    },
    ParameterDoc {
        key: "gcode.interleave_cooling_hop",
        category: "G-code General & Filament",
        title: "Early Hop for Layer Cooling",
        units: "bool",
        default_value: "true",
        summary: "In Adaptive Chunked mode, hop early to a neighboring object when a layer finishes faster than Target Layer Cooling Time.",
        details: "Replaces slow-down heat soaking with productive passive cooling by printing another part before returning, improving small-feature surface finish on multi-object plates.",
    },
    ParameterDoc {
        key: "gcode.max_chunk_height_mm",
        category: "G-code General & Filament",
        title: "Max Chunk Height Limit",
        units: "mm",
        default_value: "0.0 mm (Auto)",
        summary: "Optional manual height ceiling per continuous chunk in Adaptive Chunked mode.",
        details: "When > 0.0, limits how many vertical millimeters are printed continuously on one object before switching to another eligible object. Leave at 0.0 to maximize chunk size within the toolhead and gantry clearance envelope.",
    },
    ParameterDoc {
        key: "gcode.emit_exclude_object",
        category: "G-code General & Filament",
        title: "Emit Klipper EXCLUDE_OBJECT Commands",
        units: "bool",
        default_value: "true",
        summary: "Emits Klipper EXCLUDE_OBJECT_DEFINE, EXCLUDE_OBJECT_START, and EXCLUDE_OBJECT_END macros.",
        details: "Allows cancelling individual failed parts mid-print in Mainsail/Fluidd/KlipperScreen using the convex-hull footprint polygon.",
    },
    ParameterDoc {
        key: "gcode.emit_thumbnails",
        category: "G-code General & Filament",
        title: "Embed Moonraker 3D Preview Thumbnails",
        units: "bool",
        default_value: "true",
        summary: "Renders 32x32 and 300x300 isometric 3D toolpath PNG thumbnails into the G-code header.",
        details: "Formatted as PrusaSlicer/Moonraker `; thumbnail begin WxH LEN` base64 blocks so Mainsail, Fluidd, and KlipperScreen display a 3D preview of the non-planar toolpaths.",
    },
    ParameterDoc {
        key: "gcode.filament_type",
        category: "Filament, Multipliers & Cooling",
        title: "Filament Material Type",
        units: "",
        default_value: "PLA",
        summary: "Material identifier written to Moonraker G-code metadata (e.g. PLA, PETG, ABS, ASA, TPU, PA-CF).",
        details: "Used by Moonraker, Mainsail, Fluidd, and Spoolman to match filament spools and display material badges.",
    },
    ParameterDoc {
        key: "gcode.filament_diameter_mm",
        category: "Filament, Multipliers & Cooling",
        title: "Filament Diameter",
        units: "mm",
        default_value: "1.75 mm",
        summary: "Nominal diameter of the raw feedstock filament entering the extruder.",
        details: "Determines the cross-sectional area A_fil = π*(D_fil/2)² used to convert volumetric extrusion into E-axis stepper distance.",
    },
    ParameterDoc {
        key: "gcode.filament_density_g_cm3",
        category: "Filament, Multipliers & Cooling",
        title: "Filament Density",
        units: "g/cm³",
        default_value: "1.24 g/cm³",
        summary: "Bulk mass density of the filament material in grams per cubic centimeter.",
        details: "Used to compute total part weight in grams for the UI and Moonraker metadata (typical values: PLA 1.24, PETG 1.27, ABS 1.04, ASA 1.07, TPU 1.21).",
    },
    ParameterDoc {
        key: "gcode.extrusion_multiplier",
        category: "Filament, Multipliers & Cooling",
        title: "Global Extrusion Multiplier",
        units: "ratio (×)",
        default_value: "1.00×",
        summary: "Global volumetric flow scaling factor applied to all extruding moves.",
        details: "Use to calibrate slight over- or under-extrusion for specific filament batches (e.g. 0.95-0.98 for moisture-sensitive or foaming filaments).",
    },
    ParameterDoc {
        key: "gcode.first_layer_flow_multiplier",
        category: "Filament, Multipliers & Cooling",
        title: "First-Layer Flow Multiplier",
        units: "ratio (×)",
        default_value: "1.02×",
        summary: "Additional flow multiplier applied on the first layer (layer_index == 0).",
        details: "Slightly increasing first-layer flow (e.g. 1.02-1.05×) helps fill micro-texture on textured PEI plates for reliable bed adhesion.",
    },
    ParameterDoc {
        key: "gcode.fan_speed_percent",
        category: "Filament, Multipliers & Cooling",
        title: "Part Cooling Fan Speed",
        units: "%",
        default_value: "100%",
        summary: "Steady-state part cooling fan duty cycle (M106 S0..255) after the initial fan-disabled layers.",
        details: "Crucial for non-planar overhangs and bridges. Typically 100% for PLA, 30-50% for PETG, and 0-20% for ABS/ASA inside an enclosure.",
    },
    ParameterDoc {
        key: "gcode.first_layer_fan_speed_percent",
        category: "Filament, Multipliers & Cooling",
        title: "First-Layer Fan Speed",
        units: "%",
        default_value: "0%",
        summary: "Part cooling fan speed applied during the initial `Disable Fan First Layers` count.",
        details: "Usually kept at 0% (emits M107) on the first layer so the polymer bonds to the heated bed without thermal shock or warping.",
    },
    ParameterDoc {
        key: "gcode.disable_fan_first_layers",
        category: "Filament, Multipliers & Cooling",
        title: "Use First-Layer Fan Speed for First N Layers",
        units: "layers",
        default_value: "1 layer",
        summary: "Number of initial layers that use `First-Layer Fan Speed` before ramping to `Part Cooling Fan Speed`.",
        details: "Setting to 1-3 layers prevents base-corner lifting before full cooling kicks in.",
    },
    ParameterDoc {
        key: "gcode.enable_dynamic_fan_speed",
        category: "Filament, Multipliers & Cooling",
        title: "Dynamic Volumetric & Airflow-Residence Fan Matching",
        units: "% / s",
        default_value: "true (20%..100%, τ_layer = 10 s)",
        summary: "Automatically modulates part cooling fan speed around `Part Cooling Fan Speed` based on volumetric extrusion rate Q, residence time within the nozzle cooling airflow jet, layer return time, and overhang curl risk.",
        details: "Lowers fan duty cycle toward `Min Fan %` on slow, low-flow internal moves to maximize inter-layer polymer fusion, and boosts fan duty cycle toward `Max Fan %` (with a 0.35 s rotor spin-up lead time) when local volumetric heat flux in the 12 mm duct footprint is high, when layer return time is below `Target Layer Cooling Time`, or around curled overhang corners.",
    },

    // --- Bed Adhesion Brim & Lever-Arm / Curled-Corner Speed Governor ---
    ParameterDoc {
        key: "gcode.brim_width_mm",
        category: "Speeds, Accelerations & Kinematics",
        title: "First-Layer Brim & Auto Lever-Arm Brim",
        units: "mm",
        default_value: "Auto (0.0 mm explicit, 0.10 mm gap)",
        summary: "Generates outward concentric first-layer brim loops around the part and support footprints to prevent bed detachment.",
        details: "When `Brim Width > 0`, generates fixed-width concentric loops separated from the part by `Brim Gap` for easy peel-off. When `Brim Width == 0` and `Auto Brim` is enabled, automatically synthesizes a proportional brim (up to 8 mm) whenever the part's height-to-base-width lever ratio exceeds 2.2.",
    },
    ParameterDoc {
        key: "gcode.enable_lever_arm_slowdown",
        category: "Speeds, Accelerations & Kinematics",
        title: "Automatic Lever-Arm & Curled-Corner Speed/Accel Governor",
        units: "ratio / ×",
        default_value: "true (Λ_ref = 2.0, min = 0.28×)",
        summary: "Automatically computes the overturning torque lever arm relative to the bed contact footprint and local island width, slowing down speed and acceleration on tall cantilevers and curled overhang corners.",
        details: "Evaluates the ratio Λ = (h_up + 1.35 * d_cantilever) / W_base,min and local slender-prong aspect ratio, combined with a 3 mm window-smoothed corner-curl risk detector. Progressively throttles both print speed and toolhead acceleration down to `Min Speed Fraction` so nozzle drag and cornering inertia never snap tall parts off the bed or break slender prongs.",
    },

    // --- Speeds, Accelerations & Stepper Kinematics ---
    ParameterDoc {
        key: "gcode.wall_speeds_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Outer & Inner Wall Speeds",
        units: "mm/s",
        default_value: "65 / 100 mm/s",
        summary: "Target linear feedrates for visible outer perimeters and structural inner perimeters.",
        details: "Moderate outer wall speeds minimize ringing and gloss variations; inner walls can run faster while remaining capped by Max Volumetric Flow.",
    },
    ParameterDoc {
        key: "gcode.infill_speeds_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Solid & Sparse Infill Speeds",
        units: "mm/s",
        default_value: "130 / 160 mm/s",
        summary: "Target linear feedrates for dense 3D shell infill and interior sparse infill.",
        details: "Automatically throttled if `width × height × speed` would exceed `Max Volumetric Flow (mm³/s)`.",
    },
    ParameterDoc {
        key: "gcode.gap_fill_speed_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Gap Fill Speed",
        units: "mm/s",
        default_value: "60 mm/s",
        summary: "Target linear feedrate for narrow medial-axis gap-fill beads.",
        details: "Kept conservative because gap-fill paths often have rapidly varying width and high curvature.",
    },
    ParameterDoc {
        key: "gcode.first_layer_and_travel_speed_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "First-Layer & Rapid Travel Speeds",
        units: "mm/s",
        default_value: "45 / 250 mm/s",
        summary: "Feedrate for all extruding moves on the first layer and non-extruding rapid G0 moves.",
        details: "Slower first-layer speeds ensure consistent melt wetting on the build plate; high travel speeds minimize ooze time during non-extruding hops.",
    },
    ParameterDoc {
        key: "gcode.z_hop_speed_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Nozzle Clearance Lift (Z-Hop) Speed",
        units: "mm/s",
        default_value: "25 mm/s",
        summary: "Feedrate for clearance lifts along the local nozzle axis (`z_nozzle`) before/after travels.",
        details: "In Manifold2, clearance hops lift along the local nozzle axis (Rule 1), not hardcoded +Z. Keep within leadscrew/z-belt torque limits.",
    },
    ParameterDoc {
        key: "gcode.accelerations_mms2",
        category: "Speeds, Accelerations & Kinematics",
        title: "Feature Accelerations (Outer Wall / Inner Wall / Infill / Travel)",
        units: "mm/s²",
        default_value: "2500 / 4500 / 6500 / 9000 mm/s²",
        summary: "Per-feature acceleration limits emitted via deadband-compacted `SET_VELOCITY_LIMIT ACCEL=...`.",
        details: "Lower outer-wall acceleration preserves surface finish below input-shaper vibration thresholds, while higher inner-wall, infill, and travel accelerations reduce print time.",
    },
    ParameterDoc {
        key: "gcode.square_corner_velocity_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Square Corner Velocity (SCV)",
        units: "mm/s",
        default_value: "5.0 mm/s",
        summary: "Klipper instantaneous junction velocity at a 90° corner.",
        details: "Controls both the chained lookahead planner's junction speeds and the centripetal junction smoothing arc radius R_eff used for corner over-extrusion compensation.",
    },
    ParameterDoc {
        key: "gcode.minimum_cruise_ratio",
        category: "Speeds, Accelerations & Kinematics",
        title: "Minimum Cruise Ratio",
        units: "0.0 .. 0.90",
        default_value: "0.50",
        summary: "Klipper `minimum_cruise_ratio` enforcing a minimum constant-speed fraction on short back-to-back moves.",
        details: "Prevents pure triangular velocity profiles on dense non-planar polylines that would otherwise excite high-frequency resonance.",
    },
    ParameterDoc {
        key: "gcode.max_volumetric_flow_mm3s",
        category: "Speeds, Accelerations & Kinematics",
        title: "Maximum Hotend Volumetric Flow",
        units: "mm³/s",
        default_value: "18.0 mm³/s",
        summary: "Hard ceiling on volumetric extrusion rate Q = width × height × speed.",
        details: "Because non-planar layers vary continuously in both thickness (h) and Arachne width (w), the planner dynamically caps segment speed to `Q_max / (w × h)` so the hotend melt zone is never outrun.",
    },
    ParameterDoc {
        key: "gcode.use_stepper_dynamics",
        category: "Speeds, Accelerations & Kinematics",
        title: "Stepper Back-EMF Torque Roll-off",
        units: "bool",
        default_value: "true",
        summary: "Models high-speed stepper motor back-EMF torque drop (`a_eff(v) = a_0 * (1 - v / v_max_stepper)`).",
        details: "Prevents skipped steps during fast travels and high-flow infills by replacing constant acceleration with exponential velocity-dependent acceleration envelopes.",
    },
    ParameterDoc {
        key: "gcode.max_stepper_speed_mms",
        category: "Speeds, Accelerations & Kinematics",
        title: "Stepper Pull-Out Velocity (v_max_stepper)",
        units: "mm/s",
        default_value: "400 mm/s",
        summary: "Asymptotic stepper velocity where back-EMF reduces available acceleration torque to zero.",
        details: "Used when `Stepper Back-EMF Torque Roll-off` is enabled to bound reachable peak speeds on long segments.",
    },
    ParameterDoc {
        key: "gcode.z_travel_penalty",
        category: "Speeds, Accelerations & Kinematics",
        title: "Z-Axis Travel Distance Penalty",
        units: "weight",
        default_value: "4.0×",
        summary: "Penalty multiplier applied to vertical ΔZ displacements during nearest-neighbor path ordering and seam placement.",
        details: "Discourages unnecessary up-and-down non-planar jumps across curved layers when ordering islands and infill lines.",
    },

    // --- Seams, 3D Scarf Joint, Wipe & Retraction ---
    ParameterDoc {
        key: "gcode.enable_scarf_joint",
        category: "Seams, Scarf Joint & Retraction",
        title: "3D Conformal Scarf Joint",
        units: "bool",
        default_value: "true",
        summary: "Replaces abrupt loop start/stop seams with a 3D helical ramp along the local nozzle axis (`z_nozzle`).",
        details: "Ramps bead height and flow linearly over `Scarf Length (mm)` at the start and end of closed loops so the overlap blends seamlessly.",
    },
    ParameterDoc {
        key: "gcode.scarf_length_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Scarf Joint Ramp Length",
        units: "mm",
        default_value: "8.0 mm",
        summary: "Arc length along the closed perimeter over which the 3D scarf joint ramps from `Scarf Start Height Ratio` to 100%.",
        details: "Longer ramps (6-12 mm) make outer-wall seams virtually invisible on smooth non-planar surfaces.",
    },
    ParameterDoc {
        key: "gcode.scarf_start_height_ratio",
        category: "Seams, Scarf Joint & Retraction",
        title: "Scarf Start Height Ratio",
        units: "0.02 .. 0.50",
        default_value: "0.12",
        summary: "Initial fraction of full layer height at the leading tip of the scarf ramp.",
        details: "Starts the scarf wedge at `h_start = ratio × h_layer` and finishes the loop at `(1 - ratio) × h_layer` so the two wedges sum to 100% height.",
    },
    ParameterDoc {
        key: "gcode.seam_gap_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Loop Seam Coast Gap",
        units: "mm",
        default_value: "0.06 mm",
        summary: "Arc length trimmed from the end of a closed loop before the seam to prevent overlap bulges.",
        details: "Compensates for residual nozzle pressure at loop closure.",
    },
    ParameterDoc {
        key: "gcode.pre_retract_taper_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Pre-Retract Flow Taper Length",
        units: "mm",
        default_value: "1.0 mm",
        summary: "Distance before the end of an extrusion chain over which flow tapers slightly to bleed melt pressure.",
        details: "Reduces stringing and end-of-path blobs before a retraction + wipe.",
    },
    ParameterDoc {
        key: "gcode.wipe_length_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Post-Extrusion Wipe Distance",
        units: "mm",
        default_value: "1.5 mm",
        summary: "Non-extruding wipe travel distance along the path before lifting the nozzle.",
        details: "On closed loops, wipes forward across the seam; on open paths, wipes backward along the just-printed trace so the nozzle never protrudes outside the part.",
    },
    ParameterDoc {
        key: "gcode.retract_length_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Nominal Retraction Length",
        units: "mm",
        default_value: "0.80 mm",
        summary: "Baseline filament pullback distance before travel moves exceeding `Min Travel for Retract`.",
        details: "Adapted dynamically based on residual melt-zone pressure (`K_pa × Q`). Typical values: 0.4-1.0 mm for direct-drive, 3.0-6.0 mm for Bowden.",
    },
    ParameterDoc {
        key: "gcode.retract_speed_mms",
        category: "Seams, Scarf Joint & Retraction",
        title: "Retract & Unretract Speed",
        units: "mm/s",
        default_value: "45 mm/s",
        summary: "Extruder feedrate used for G1 E-retract and E+unretract moves.",
        details: "Fast enough to break filament strands cleanly without grinding the filament drive gear.",
    },
    ParameterDoc {
        key: "gcode.min_travel_for_retract_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Minimum Travel Distance for Retraction",
        units: "mm",
        default_value: "1.50 mm",
        summary: "Shortest non-extruding travel move that triggers a retraction and nozzle clearance hop.",
        details: "Suppresses redundant retractions between adjacent walls or tightly spaced infill lines.",
    },
    ParameterDoc {
        key: "gcode.z_hop_mm",
        category: "Seams, Scarf Joint & Retraction",
        title: "Nozzle Clearance Hop Height",
        units: "mm",
        default_value: "0.40 mm",
        summary: "Distance lifted along the local nozzle axis (`z_nozzle`) during retracted travel moves.",
        details: "Essential for non-planar printing so the nozzle clears curved crests between islands.",
    },
    ParameterDoc {
        key: "gcode.ooze_relaxation",
        category: "Seams, Scarf Joint & Retraction",
        title: "Thermal Ooze & Die-Swell Unretract Relaxation",
        units: "mm / s",
        default_value: "-0.02 mm / τ = 1.50 s",
        summary: "Adjusts unretract prime length as an exponential function of travel duration (`1 - exp(-t / τ)`).",
        details: "Short hops slightly under-prime to avoid viscoelastic swell blobs; long travels decay toward full prime as melt pressure relaxes.",
    },
    ParameterDoc {
        key: "gcode.tool_change_time_s",
        category: "Seams, Scarf Joint & Retraction",
        title: "Toolchange Time",
        units: "s",
        default_value: "15.0 s",
        summary: "Estimated duration of each physical toolchange or MMU/AMS filament swap (`T{id}`) added to print time estimates.",
        details: "Added to total print time and Moonraker metadata (`; estimated printing time`) every time the planner emits a `T{id}` tool switch between multi-colour 3MF filament slots or support extruders. Typical values: 3-10 s for multi-toolhead changers (Prusa XL, StealthChanger), 15-45 s for MMU / ERCF / AMS single-nozzle filament multiplexers.",
    },
    ParameterDoc {
        key: "gcode.tool_change_hop_before",
        category: "Seams, Scarf Joint & Retraction",
        title: "Hop Before Toolchange",
        units: "bool",
        default_value: "true",
        summary: "Lifts the outgoing tool above the highest so-far printed material (`h_clear` along `up_bed`) before emitting `T{id}`.",
        details: "Prevents the outgoing nozzle or toolchanger dock motion from dragging across already-printed non-planar crests when departing for a toolchange. Disable if your firmware toolchange macro already executes its own safe Z-hop.",
    },
    ParameterDoc {
        key: "gcode.tool_change_approach_after",
        category: "Seams, Scarf Joint & Retraction",
        title: "Approach Above Target After Toolchange",
        units: "bool",
        default_value: "true",
        summary: "Emits a travel move to the elevated approach position directly above the next path start (at the same `h_clear` height as a toolchange hop) after `T{id}`, then descends vertically.",
        details: "Ensures the incoming tool approaches from above the highest so-far printed material before descending to the extrusion start point. Disable if your toolchanger macro returns the new tool directly to the previous position and you prefer an ordinary travel move when both hop and approach are off.",
    },

    // --- Non-Newtonian Rheology, Die Swell & Transient Flow ---
    ParameterDoc {
        key: "gcode.enable_flat_nozzle_comp",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "Flat-Nozzle Annular Slope Clearance",
        units: "bool",
        default_value: "true",
        summary: "Elevates the nozzle tip along `z_nozzle` on sloped outer walls (`Δz = R_flat * sin(α) * (1 - cos(α))`).",
        details: "Prevents the flat brass land surrounding the nozzle orifice from gouging the uphill side of a sloped conformal layer.",
    },
    ParameterDoc {
        key: "gcode.pa_low_high_s",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "Shear-Thinning Pressure Advance (k_low / k_high)",
        units: "s",
        default_value: "0.042 s / 0.024 s",
        summary: "Pressure Advance time constants at low and high reference volumetric flow rates.",
        details: "Polymer melts are shear-thinning (power-law index n < 1): effective PA decreases at higher volumetric flows. Manifold2 interpolates k(Q) via a power law between Q_low and Q_high.",
    },
    ParameterDoc {
        key: "gcode.pa_ref_flows_mm3s",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "PA Reference Flow Rates (Q_low / Q_high)",
        units: "mm³/s",
        default_value: "2.0 / 14.0 mm³/s",
        summary: "Low and high volumetric flow calibration anchor points for power-law Pressure Advance and Die Swell.",
        details: "Defines the flow range `[Q_low, Q_high]` over which `k_low..k_high` and the low/high-flow die-swell multipliers are calibrated.",
    },
    ParameterDoc {
        key: "gcode.swell_multipliers",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "Low-Flow & High-Flow Die-Swell Extrusion Multipliers",
        units: "ratio (×)",
        default_value: "0.971× (low) / 0.909× (high)",
        summary: "Reciprocal viscoelastic die-swell extrusion multipliers (`1 / swell_low` and `1 / swell_high`) at `Q_low` and `Q_high`.",
        details: "Viscoelastic polymer melts expand radially exiting the nozzle orifice (die swell increases with shear rate). Expressing die swell as reciprocal extrusion multipliers (< 1.0×) scales down flow and insets outer walls at high shear rates to prevent over-extrusion.",
    },
    ParameterDoc {
        key: "gcode.pa_flow_table",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "Multi-Point PA Flow Table (Q → k)",
        units: "mm³/s → s",
        default_value: "Off (2-point power-law fit)",
        summary: "Optional piecewise-linear lookup table of `(flow_mm3s, pa_s)` knots overriding the 2-point power-law PA fit.",
        details: "Captures non-monotonic / U-shaped PA curves where shear-thinning lowers `k` at mid flow and melt-core cooling pushes `k` back up near the hotend's volumetric limit. Values outside the table clamp to the first and last knot.",
    },
    ParameterDoc {
        key: "gcode.enable_dynamic_pa",
        category: "Printer Motion & Firmware",
        title: "Emit Dynamic Pressure Advance Commands (SET_PRESSURE_ADVANCE / M572)",
        units: "bool",
        default_value: "true",
        summary: "Emits deadband-compacted `SET_PRESSURE_ADVANCE ADVANCE=...` (Klipper) or `M572` (Prusa / RRF) updates as segment volumetric flow changes.",
        details: "Automatically adapts firmware Pressure Advance across slow outer walls, variable-thickness non-planar layers, and high-flow infill.",
    },
    ParameterDoc {
        key: "gcode.enable_slicer_pa_subdivision",
        category: "Printer Motion & Firmware",
        title: "Slicer-Side Trapezoidal PA Subdivision",
        units: "bool",
        default_value: "false",
        summary: "Subdivides each segment into entry-accel, cruise, and exit-decel sub-segments with pre-compensated E values (`ADVANCE=0`).",
        details: "Useful for multi-axis controllers or firmwares without native nonlinear PA; disables firmware PA (`SET_PRESSURE_ADVANCE ADVANCE=0.0000` / `M572 S0`) when active.",
    },
    ParameterDoc {
        key: "gcode.corner_flow_comp",
        category: "Printer Motion & Firmware",
        title: "Klipper SCV Corner Flow Compensation",
        units: "bool / ratio",
        default_value: "true (ratio 0.85)",
        summary: "Deducts both geometric inner-corner diamond overlap and Klipper SCV centripetal shortcut volume at corners.",
        details: "Eliminates corner bulging on sharp perimeter turns by reducing extrusion on the segments immediately entering and exiting each corner.",
    },
    ParameterDoc {
        key: "gcode.transient_pressure_comp",
        category: "Rheology, Die Swell & Dynamic PA",
        title: "Melt-Zone Transient Pressure Compensation",
        units: "bool / exp γ / τ_melt (s) / min×",
        default_value: "true (exp 0.35, τ 0.25 s, min 0.72×)",
        summary: "First-order lag model of nozzle melt-chamber pressure across variable-width/height segments.",
        details: "When stepping down from high-flow to low-flow segments (such as infill-to-wall transitions or non-planar conformal layer pinching), temporarily throttles extrusion (`>= Min Multiplier`) with time constant `τ_melt` (`transient_pressure_tau_s`) and exponent `γ` (`transient_pressure_exponent`) while stored melt-zone pressure discharges.",
    },

    // --- Start & End G-code Templates ---
    ParameterDoc {
        key: "gcode.bed_temperature_celsius",
        category: "Start & End G-code Templates",
        title: "Heated Bed Temperature",
        units: "°C",
        default_value: "60 °C",
        summary: "Target build plate temperature substituted into `{bed_temp}` (`M140`/`M190`) and Moonraker metadata.",
        details: "Typical values: 55-65 °C for PLA, 70-85 °C for PETG, 95-110 °C for ABS/ASA.",
    },
    ParameterDoc {
        key: "gcode.templates",
        category: "Start & End G-code Templates",
        title: "Start & End G-code Templates",
        units: "G-code",
        default_value: "Standard Klipper M140/M104/G28/M190/M109",
        summary: "Customizable start and end G-code blocks with `{bed_temp}`, `{nozzle_temp}`, `{tool_id}`, and bounding-box placeholders.",
        details: "Supports `{tool_id}`, `{nozzle_temp}`, `{bed_temp}`, `{nozzle_diameter}`, `{bbox_min_x..z}`, `{bbox_max_x..z}`, `{bbox_width_x}`, `{bbox_depth_y}`, `{bbox_center_x..y}`, and `{layer_count}`.",
    },

    // --- Machine Tools & Multi-Axis Kinematics ---
    ParameterDoc {
        key: "tools.nozzle_diameter_mm",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Tool Nozzle Orifice Diameter",
        units: "mm",
        default_value: "0.40 mm",
        summary: "Orifice diameter of the active extrusion tool.",
        details: "Sets baseline extrusion widths, minimum path length presets, and flat-nozzle land radius (`R_flat = D_nozzle`).",
    },
    ParameterDoc {
        key: "tools.temperature_celsius",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Tool Hotend Temperature",
        units: "°C",
        default_value: "215 °C",
        summary: "Target hotend temperature for the selected tool (`{nozzle_temp}`).",
        details: "Emitted via `M104`/`M109` in the start G-code and recorded in Moonraker metadata.",
    },
    ParameterDoc {
        key: "tools.rotational_axes",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "5/6-Axis Rotational Toolhead & Max Tilt Angle",
        units: "bool / deg (°)",
        default_value: "true / 45.0°",
        summary: "Indicates whether the toolhead can tilt its nozzle axis (`z_nozzle`) away from the bed normal up to `Max Angle`.",
        details: "Follows AGENTS.md Rule 1: all tool clearance profiles and non-planar offsets are evaluated in the local orthonormal nozzle frame `(x_nozzle, y_nozzle, z_nozzle)`.",
    },
    ParameterDoc {
        key: "tools.clearance_profile_xz",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Nozzle Clearance Profile (Piecewise XZ / Circular Cone / Rectilinear XY Cone)",
        units: "mm / deg (°)",
        default_value: "Piecewise XZ (5-point profile)",
        summary: "Collision clearance envelope of the nozzle tip, heater block, and fan shroud in the local nozzle frame.",
        details: "Supports three modes in the local nozzle frame `(x_nozzle, y_nozzle, z_nozzle)` (`Z >= 0` up along `nozzle_axis`): (1) `PiecewiseXZ` multi-point revolved `(X_radius, Z_height)` table, (2) `ParametricCone` straight-sided circular cone (`cone_tip_radius_mm`, `cone_half_angle_deg`, `cone_height_mm`), and (3) `RectilinearCone` 4-sided rectangular pyramid (`rect_tip_half_width_x/y_mm`, `rect_half_angle_x/y_deg`, `rect_height_mm`) for asymmetric rectangular fan shrouds and heater blocks.",
    },
    ParameterDoc {
        key: "machine.bed_tilt_deg",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "5-Axis Build Plate Tilt (Rx / Ry)",
        units: "deg (°)",
        default_value: "0.0° / 0.0°",
        summary: "Tilts the build plate relative to world gravity, updating the bed-coordinate gravity vector `g_bed`.",
        details: "Follows AGENTS.md Rule 2: overhang fields and gravity-aware calculations always query `g_bed` rather than assuming gravity is `(0, 0, -1)`.",
    },
    ParameterDoc {
        key: "gcode.gcode_dialect",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Firmware G-code Dialect (Klipper / Prusa / RepRapFirmware)",
        units: "mode",
        default_value: "Klipper",
        summary: "Selects firmware-specific commands for dynamic Pressure Advance, acceleration limits, tool heating, and object cancellation.",
        details: "Klipper emits `SET_PRESSURE_ADVANCE ADVANCE=...`, `SET_VELOCITY_LIMIT ACCEL=...`, and `EXCLUDE_OBJECT_*`. Prusa (Buddy / Marlin 2) emits `M572 S{pa}`, `M204 P{print_accel} T{travel_accel}`, `M104`/`M109` tool temperatures, and `M486` cancel-object blocks. RepRapFirmware (RRF / Duet) emits `M572 D{tool} S{pa}`, `M204 P{print_accel} T{travel_accel}`, `M568`/`M116`, and `M486`.",
    },
    ParameterDoc {
        key: "machine.kinematics_mode",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Multi-Axis Kinematics Mode (3-Axis / 5-Axis B+C)",
        units: "mode",
        default_value: "3-Axis (X Y Z)",
        summary: "Enables 5-axis `B` (polar tilt) and `C` (azimuthal rotation) rotary G-code emission (`G0`/`G1 X Y Z B C E F`).",
        details: "Maps the per-vertex conformal nozzle axis `(nx, ny, nz)` in bed-centered coordinates to `B` and `C` rotary angles with zenith singularity locking at `B = 0°`, continuous `C` unwrapping, and nozzle-axis retraction hops.",
    },
    ParameterDoc {
        key: "machine.five_axis_bc_limits",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "5-Axis B/C Angular Range, Continuous C & Sign Conventions",
        units: "deg (°) / bool",
        default_value: "B [0°..60°], Continuous C = true",
        summary: "Configures B-axis tilt limits, continuous vs. bounded C rotation, axis inversions, and C zero-reference offset.",
        details: "Supports unilateral (`0..B_max`) or bilateral (`-B_max..+B_max`) B tilt, slip-ring continuous C unwrapping, and trunnion bed-tilt gravity coupling (`bed_tilts_with_b`).",
    },
    ParameterDoc {
        key: "machine.five_axis_bc_dynamics",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "5-Axis B/C Rotary Speed, Acceleration & Orientation Smoothing",
        units: "deg/s, deg/s², mm",
        default_value: "B: 60°/s (300°/s²), C: 120°/s (600°/s²), Smooth: 2.5 mm",
        summary: "Bounds 5-axis segment traversal time by rotary axis rate/acceleration limits and smooths facet normal jitter.",
        details: "Couples rotary motion into the velocity lookahead planner so volumetric extrusion rate `Q`, dynamic Pressure Advance (`M572`), and melt-zone pressure compensation accurately reflect rotary-limited slowdowns.",
    },
    ParameterDoc {
        key: "machine.orientation_relaxation",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "Infill & Inner-Wall Orientation Relaxation",
        units: "bool / % / deg (°)",
        default_value: "On / 100% / 18°",
        summary: "Blends inner walls and internal (non-outer-surface) infill toward the layer average orientation, then applies a projected geodesic taut-string pass to minimize rotary motion.",
        details: "Outer walls, exposed outer-surface solid infill (first layer, top/bottom skins, outermost conformal skin, and surface-normal-oriented paths), bridges, and wave overhangs are never relaxed. Inner walls fade inward progressively with `wall_index`, buried solid infill ramps in past `1.25×` layer height depth, and every relaxed vertex stays within both the active tool's clearance slope budget and the bed-safe tilt envelope.",
    },
    ParameterDoc {
        key: "machine.maxwell_coupling",
        category: "Machine Tools & Multi-Axis Kinematics",
        title: "3-Point Maxwell Tilting Bed Limits",
        units: "mm, mm/s, mm/s², deg",
        default_value: "Trident 300, 50 mm/s Z, 500 mm/s² Z, ±24° Igus ECLM",
        summary: "Models a 3-leadscrew Maxwell bed (bed-pinned spherical joints on radial linear rails) where Z speed/accel limits translate into bed-position-dependent angular rates.",
        details: "Evaluates all 3 Z actuator strokes, radial rail carriage windows, and spherical bearing cone limits across every segment, throttling linear speed, acceleration, and lookahead junctions whenever any screw or rail reaches its physical envelope.",
    },

    // --- Print Bed & Auto-Arrangement ---
    ParameterDoc {
        key: "bed.geometry",
        category: "Print Bed & Arrangement",
        title: "Print Bed Shape & Dimensions (Width X / Depth Y / Max Z)",
        units: "mm",
        default_value: "Rectangular 256 × 256 × 256 mm",
        summary: "Physical build volume dimensions and shape (Rectangular or Circular Delta).",
        details: "Used for viewport grid rendering, spiral auto-arrangement bounds, and front-left vs. center G-code coordinate origin translation.",
    },
    ParameterDoc {
        key: "gcode.gcode_origin_at_bed_center",
        category: "Print Bed & Arrangement",
        title: "G-code Origin at Bed Center (0, 0)",
        units: "bool",
        default_value: "false (Front-Left for Rectangular)",
        summary: "Controls whether exported G-code places `(X0, Y0)` at the bed center or at the front-left corner.",
        details: "Standard Cartesian/CoreXY printers (Voron, Bambu, Prusa) home `(0, 0)` at the front-left corner (`[0..W, 0..D]`), whereas Delta printers place `(0, 0)` at the bed center.",
    },
    ParameterDoc {
        key: "arrangement.margins_mm",
        category: "Print Bed & Arrangement",
        title: "Auto-Arrangement Part Clearance & Bed Margin",
        units: "mm",
        default_value: "4.0 mm clearance / 5.0 mm margin",
        summary: "Minimum XY gap between convex hull shadows and safety margin from the build plate edge during convex-hull nesting.",
        details: "Auto-arrangement uses exact 2D convex-hull No-Fit Polygons (NFP) expanded by `Part Clearance`, searches multiple placement orderings with local compaction, and centers the resulting arrangement's bounding box on the bed. Increase `Part Clearance` when printing tall parts sequentially.",
    },
    ParameterDoc {
        key: "arrangement.allow_90_deg_rotations",
        category: "Print Bed & Arrangement",
        title: "Allow 90° Z-Rotations in Auto-Arrange",
        units: "bool",
        default_value: "true",
        summary: "Permits auto-arrangement to test 0°, 90°, 180°, and 270° Z-rotations per part for tighter convex-hull nesting.",
        details: "When enabled, each object can rotate in 90° increments around the bed +Z axis so diagonal edges and complementary shapes nest tightly inside pockets and align with rectangular or circular beds.",
    },

    // --- Network Printing (Moonraker / PrusaLink) ---
    ParameterDoc {
        key: "network.protocol",
        category: "Network Printing (Moonraker / PrusaLink)",
        title: "Printer Network Protocol (Moonraker vs PrusaLink)",
        units: "protocol",
        default_value: "Moonraker (or PrusaLink on Prusa presets)",
        summary: "Selects between Klipper's Moonraker REST API and Prusa's PrusaLink v1 REST API.",
        details: "Moonraker uses `/server/info`, `/printer/objects/query`, and `POST /server/files/upload`. PrusaLink v1 (used on Prusa CORE One, MK4/S, XL, and MINI+ Buddy boards) uses `/api/v1/info`, `/api/v1/status`, `/api/v1/job`, `/api/v1/storage`, and `PUT /api/v1/files/{storage}/{filename}` (`Print-After-Upload: ?1`, `Overwrite: ?1`) authenticated via RFC 2617/7616 HTTP Digest Auth (`maker` + password) or `X-Api-Key`.",
    },
    ParameterDoc {
        key: "network.printer_uri",
        category: "Network Printing (Moonraker / PrusaLink)",
        title: "Printer URI & Web UI URI",
        units: "URL",
        default_value: "http://printer.local:7125 or http://prusa-core-one.local",
        summary: "Base HTTP/HTTPS endpoint for printer API calls, status polling, and G-code uploads, plus optional Web UI URL override.",
        details: "Point `Printer URI` to your Moonraker server (e.g. `http://192.168.1.50:7125`) or PrusaLink IP/hostname (e.g. `http://192.168.1.80` or `http://prusa-core-one.local`). Clicking `Open Web UI` launches `Web UI URI` (or `Printer URI` with `:7125` stripped for Moonraker) in your system browser.",
    },
    ParameterDoc {
        key: "network.credentials",
        category: "Network Printing (Moonraker / PrusaLink)",
        title: "PrusaLink Username & Password (HTTP Digest Auth)",
        units: "credentials",
        default_value: "maker / (from printer screen)",
        summary: "HTTP Digest / Basic authentication credentials for PrusaLink on Prusa Buddy firmware.",
        details: "On Prusa CORE One, MK4/S, and XL printers, find your local PrusaLink credentials on the printer screen under `Settings -> Network -> PrusaLink` (default username is `maker`). Password is never sent in cleartext when the printer requests HTTP Digest challenge-response authentication.",
    },
    ParameterDoc {
        key: "network.api_key",
        category: "Network Printing (Moonraker / PrusaLink)",
        title: "API Key (X-Api-Key)",
        units: "token",
        default_value: "(optional)",
        summary: "Optional API key sent in the `X-Api-Key` HTTP header.",
        details: "Used when Moonraker `[authorization]` requires API key authentication or on PrusaLink setups configured for `X-Api-Key` access.",
    },
    ParameterDoc {
        key: "network.tls_certs",
        category: "Network Printing (Moonraker / Klipper)",
        title: "Custom CA Certificate & mTLS Client Certificate (PEM)",
        units: "PEM file paths",
        default_value: "(optional)",
        summary: "Optional custom Root/CA certificate PEM for verifying private HTTPS servers and Client Certificate + Key PEMs for mutual TLS (mTLS).",
        details: "Allows connecting securely to Moonraker instances behind an HTTPS reverse proxy requiring client certificate authentication (mTLS) or signed by a private Certificate Authority.",
    },

    // --- Optical Colour Mixing (CMYKW & Arbitrary Filaments) ---
    ParameterDoc {
        key: "tool.transmission_distance_mm",
        category: "Optical Colour Mixing & Lithophanes",
        title: "Filament Transmission Distance (TD)",
        units: "mm",
        default_value: "Auto (~2.5 mm opaque, 0.6 mm black, 4.0 mm lithophane white)",
        summary: "HueForge-standard 99% optical opacity thickness (TD in mm) calibrating the Kubelka-Munk scattering/absorption model for this filament.",
        details: "A filament's TD is the printed thickness (typically 0.4–12.0 mm) required to block ~99% of transmitted light. Leave on `Auto` to estimate TD from filament material and sRGB lightness, or enter a measured HueForge/manufacturer TD (e.g. Bambu CMYK PLA: Cyan 3.5 mm, Magenta 3.0 mm, Yellow 6.0 mm, Lithophane White 5.0 mm; Blending Black ~0.6 mm).",
    },
    ParameterDoc {
        key: "slicing.color_mixing.enabled",
        category: "Optical Colour Mixing & Lithophanes",
        title: "Enable Optical Colour Approximation (CMYKW & Arbitrary Filaments)",
        units: "bool",
        default_value: "false",
        summary: "Approximates full-colour/textured or painted 3MF surface colours using any 2+ loaded filaments via Kubelka-Munk optical stacking, adjacent layers, and short extrusions.",
        details: "Generalises CMYKW colour printing to arbitrary user filament palettes. Evaluates associative Redheffer star-product reflectance & transmittance across outer/inner shell slabs in perceptual Oklab space, using each tool's actual filament colour and Transmission Distance (TD) and local non-planar bead thickness.",
    },
    ParameterDoc {
        key: "slicing.color_mixing.lighting_mode",
        category: "Optical Colour Mixing & Lithophanes",
        title: "Optical Lighting Mode (Front-Lit vs. Back-Lit Lithophane)",
        units: "enum",
        default_value: "Front-Lit (Reflective 3D Object)",
        summary: "Selects whether the Kubelka-Munk optical solver optimises diffuse front reflectance, back-lit lithophane transmittance, or a 50/50 blend.",
        details: "Because `OpticalSlab::stack_over` propagates both diffuse reflectance `R` and diffuse transmittance `T`, switching to `Back-Lit (Transmissive Lithophane)` optimises transmitted colour under D65 backlighting using the exact same filament colours and TDs.",
    },
    ParameterDoc {
        key: "slicing.color_mixing.optical_shell_layers",
        category: "Optical Colour Mixing & Lithophanes",
        title: "Optical Shell Slabs & Adjacent-Layer Mixing",
        units: "1–6 slabs",
        default_value: "3 slabs, Adjacent Layers = true",
        summary: "Number of concentric shell wall depths (`OuterWall` + `InnerWall`s) stacked over the core backing filament, plus adjacent-layer phase dithering.",
        details: "Subsurface light transport through semi-translucent outer slabs over lighter/darker inner slabs produces rich intermediate hues without mid-perimeter tool switches. Enabling `Adjacent Layers` alternates top-vs-second-best optical stacks between neighbouring layers for vertical halftoning.",
    },
    ParameterDoc {
        key: "slicing.color_mixing.min_short_extrusion_mm",
        category: "Optical Colour Mixing & Lithophanes",
        title: "Short-Extrusion Along-Path Dithering & Minimum Run Length",
        units: "mm",
        default_value: "4.0 mm (Short Extrusions = true)",
        summary: "Subdivides shell perimeters into short extrusion runs with Oklab error diffusion while coalescing runs shorter than this length to limit tool changes.",
        details: "Shorter values (e.g. `2.0–4.0 mm`) give finer lateral colour detail and smoother horizontal halftones on multi-toolhead / fast-changer machines; larger values (e.g. `6.0–15.0 mm`) or higher `Tool-Switch Hysteresis` sharply reduce tool swaps on single-nozzle filament changers.",
    },
];

/// Looks up the structured documentation entry for `key` in [`PARAMETER_DOCS`].
pub fn lookup_parameter_doc(key: &str) -> Option<&'static ParameterDoc> {
    PARAMETER_DOCS.iter().find(|doc| doc.key == key)
}

/// Generates a complete Markdown reference document from [`PARAMETER_DOCS`], grouped by category.
pub fn generate_parameter_docs_markdown() -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str("# Manifold2 Parameter Reference\n\n");
    let mut current_category = "";
    for doc in PARAMETER_DOCS {
        if doc.category != current_category {
            current_category = doc.category;
            out.push_str(&format!("## {current_category}\n\n"));
        }
        out.push_str(&format!("### {} (`{}`)\n", doc.title, doc.key));
        if !doc.units.is_empty() {
            out.push_str(&format!(
                "- **Default**: `{}` ({})\n",
                doc.default_value, doc.units
            ));
        } else {
            out.push_str(&format!("- **Default**: `{}`\n", doc.default_value));
        }
        out.push_str(&format!("- **Summary**: {}\n", doc.summary));
        out.push_str(&format!("- **Details**: {}\n\n", doc.details));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nozzle_frame_right_handed_orthonormal_basis() {
        // Default vertical nozzle (+Z opposite to nozzle discharge) moving along +X
        let frame = NozzleFrame::from_nozzle_and_travel(Vec3::Z, Vec3::X);
        assert!((frame.nozzle_axis - Vec3::Z).length() < 1e-6);
        assert!((frame.travel_axis - Vec3::X).length() < 1e-6);
        assert!((frame.lateral_axis - Vec3::Y).length() < 1e-6);

        // Verify right-hand rule: travel_axis × lateral_axis == nozzle_axis
        let cross = frame.travel_axis.cross(frame.lateral_axis);
        assert!((cross - frame.nozzle_axis).length() < 1e-6);

        // Tilted 6-axis robot nozzle with non-orthogonal travel direction
        let tilted_nozzle = Vec3::new(0.3, -0.4, 0.8660254).normalize();
        let raw_travel = Vec3::new(1.0, 0.5, 0.2);
        let tilted_frame = NozzleFrame::from_nozzle_and_travel(tilted_nozzle, raw_travel);

        assert!((tilted_frame.nozzle_axis.length() - 1.0).abs() < 1e-6);
        assert!((tilted_frame.travel_axis.length() - 1.0).abs() < 1e-6);
        assert!((tilted_frame.lateral_axis.length() - 1.0).abs() < 1e-6);
        assert!(tilted_frame.nozzle_axis.dot(tilted_frame.travel_axis).abs() < 1e-6);
        assert!(tilted_frame.nozzle_axis.dot(tilted_frame.lateral_axis).abs() < 1e-6);
        assert!(tilted_frame.travel_axis.dot(tilted_frame.lateral_axis).abs() < 1e-6);
        assert!(
            (tilted_frame.travel_axis.cross(tilted_frame.lateral_axis) - tilted_frame.nozzle_axis)
                .length()
                < 1e-5
        );
    }

    #[test]
    fn test_gravity_bed_tilt_and_tool_clearance_profile() {
        let mut config = SlicerConfig::default();
        assert_eq!(config.query_gravity_bed(Vec3::ZERO), -Vec3::Z);

        // Tilt bed by 30 degrees around X axis
        config.machine.bed_tilt_rx_deg = 30.0;
        config.machine.update_gravity_from_bed_tilt();
        let g = config.query_gravity_bed(Vec3::ZERO);
        assert!((g.length() - 1.0).abs() < 1e-6);
        assert!(g.y.abs() > 0.45 && g.z < -0.80);

        // Verify tool clearance profile interpolation in nozzle frame
        let tool = config.active_tool().unwrap();
        assert!((tool.nozzle_diameter_mm - 0.40).abs() < 1e-6);
        assert!((tool.temperature_celsius - 215.0).abs() < 1e-6);
        let r0 = tool.clearance_radius_at_z(0.0).unwrap();
        let r1 = tool.clearance_radius_at_z(1.0).unwrap();
        let r2 = tool.clearance_radius_at_z(2.0).unwrap();
        assert!(r0 < r1 && r1 < r2);

        // Verify variable layer height sanitization and TOML roundtrip
        config.slicing.layer_height = LayerHeightConfig {
            target_mm: 0.20,
            min_mm: 0.08,
            max_mm: 0.32,
            first_layer_mm: 0.24,
            top_layer_mm: 0.16,
        };
        let toml_str = config.to_toml_string().unwrap();
        let decoded = SlicerConfig::from_toml_str(&toml_str).unwrap();
        assert_eq!(decoded.tools.len(), 2);
        assert_eq!(decoded.slicing.layer_height, config.slicing.layer_height);
    }

    #[test]
    fn test_parameter_docs_catalog_and_markdown_export() {
        assert!(!PARAMETER_DOCS.is_empty());
        for (i, doc) in PARAMETER_DOCS.iter().enumerate() {
            assert!(!doc.key.is_empty());
            assert!(!doc.title.is_empty());
            assert!(!doc.summary.is_empty());
            assert!(!doc.details.is_empty());
            for other in &PARAMETER_DOCS[..i] {
                assert_ne!(
                    doc.key, other.key,
                    "Duplicate ParameterDoc key: {}",
                    doc.key
                );
            }
        }
        assert!(lookup_parameter_doc("gcode.swell_multipliers").is_some());
        assert!(lookup_parameter_doc("gcode.fan_speed_percent").is_some());
        assert!(lookup_parameter_doc("eikonal.auto_voxel_size").is_some());
        assert!(lookup_parameter_doc("eikonal.enable_multi_resolution_grid").is_some());
        assert!(lookup_parameter_doc("eikonal.coarse_grid_ratio").is_some());
        assert!(lookup_parameter_doc("slicing.enable_auto_conformal_skin").is_some());
        assert!(lookup_parameter_doc("slicing.conformal_skin_layers").is_some());
        assert!(lookup_parameter_doc("slicing.conformal_skin_min_oblique_deg").is_some());
        assert!(lookup_parameter_doc("slicing.conformal_skin_max_slope_deg").is_some());
        assert!(lookup_parameter_doc("slicing.one_perimeter_on_conformal_patches").is_some());
        assert!(lookup_parameter_doc("slicing.enable_top_surface_lofting").is_some());
        let md = generate_parameter_docs_markdown();
        assert!(md.starts_with("# Manifold2 Parameter Reference"));
        assert!(md.contains("gcode.swell_multipliers"));
    }

    #[test]
    fn test_auto_fine_voxel_size_scaling_with_nozzle_and_layer_height() {
        // Standard 0.40 mm nozzle + 0.20 mm target layer height => 0.25 mm fine voxel size
        let v_std = compute_auto_fine_voxel_size_mm(0.40, 0.20);
        assert!((v_std - 0.25).abs() < 1.0e-5, "Expected 0.25 mm, got {v_std}");

        // 0.60 mm nozzle + 0.30 mm target layer height => 0.375 * 0.60 + 0.15 = 0.375 -> 0.38 mm
        let v_06 = compute_auto_fine_voxel_size_mm(0.60, 0.30);
        assert!((v_06 - 0.38).abs() < 1.0e-5, "Expected 0.38 mm, got {v_06}");

        // 0.80 mm nozzle + 0.40 mm target layer height => 0.375 * 0.80 + 0.20 = 0.50 mm
        let v_08 = compute_auto_fine_voxel_size_mm(0.80, 0.40);
        assert!((v_08 - 0.50).abs() < 1.0e-5, "Expected 0.50 mm, got {v_08}");

        let mut cfg = SlicerConfig::default();
        assert!(cfg.eikonal.auto_voxel_size);
        assert!(cfg.eikonal.enable_multi_resolution_grid);
        assert_eq!(cfg.eikonal.coarse_grid_ratio, 4);
        assert!((cfg.eikonal.voxel_size_mm - 0.25).abs() < 1.0e-5);
        cfg.active_tool_index = 1; // T1 - 0.6mm High-Flow
        cfg.slicing.layer_height.target_mm = 0.30;
        cfg.sync_auto_voxel_size();
        assert!((cfg.eikonal.voxel_size_mm - 0.38).abs() < 1.0e-5);
    }

    #[test]
    fn test_gcode_origin_scene_pos_and_offset() {
        let mut cfg = SlicerConfig::default();
        // Default: 256x256 Rectangular bed with G-code origin at front-left corner
        assert_eq!(cfg.bed.shape, BedShape::Rectangular);
        assert!(!cfg.gcode.gcode_origin_at_bed_center);
        assert_eq!(
            cfg.gcode_origin_scene_pos(),
            Vec3::new(-128.0, -128.0, 0.0)
        );
        assert_eq!(
            cfg.scene_to_gcode_offset(),
            Vec3::new(128.0, 128.0, 0.0)
        );

        // Rectangular bed with G-code origin at bed center
        cfg.gcode.gcode_origin_at_bed_center = true;
        assert_eq!(cfg.gcode_origin_scene_pos(), Vec3::ZERO);
        assert_eq!(cfg.scene_to_gcode_offset(), Vec3::ZERO);

        // Circular bed always has G-code origin at bed center
        cfg.gcode.gcode_origin_at_bed_center = false;
        cfg.bed.shape = BedShape::Circular;
        assert_eq!(cfg.gcode_origin_scene_pos(), Vec3::ZERO);
        assert_eq!(cfg.scene_to_gcode_offset(), Vec3::ZERO);
    }

    #[test]
    fn test_parametric_and_rectilinear_cone_clearance_modes() {
        let mut tool = ToolConfig::default();
        assert_eq!(tool.clearance_mode, ClearanceProfileMode::PiecewiseXZ);

        // 1. Parametric Circular Cone: tip r0 = 0.5 mm, half-angle = 45 deg, height = 40 mm
        tool.clearance_mode = ClearanceProfileMode::ParametricCone;
        tool.cone_tip_radius_mm = 0.5;
        tool.cone_half_angle_deg = 45.0;
        tool.cone_height_mm = 40.0;
        let (ax, ay) = tool.max_layer_slope_xy_deg();
        assert!((ax - 45.0).abs() < 1.0e-4);
        assert!((ay - 45.0).abs() < 1.0e-4);
        let (wx10, wy10) = tool.clearance_half_widths_xy_at_z(10.0).unwrap();
        assert!((wx10 - 10.5).abs() < 1.0e-4);
        assert!((wy10 - 10.5).abs() < 1.0e-4);

        // 2. Rectilinear (XY) Pyramid Cone: asymmetric X (30 deg) vs. Y (60 deg)
        tool.clearance_mode = ClearanceProfileMode::RectilinearCone;
        tool.rect_tip_half_width_x_mm = 0.6;
        tool.rect_tip_half_width_y_mm = 0.8;
        tool.rect_half_angle_x_deg = 30.0; // max slope X = 60 deg
        tool.rect_half_angle_y_deg = 60.0; // max slope Y = 30 deg
        tool.rect_height_mm = 45.0;
        let (rx_deg, ry_deg) = tool.max_layer_slope_xy_deg();
        assert!((rx_deg - 60.0).abs() < 1.0e-4);
        assert!((ry_deg - 30.0).abs() < 1.0e-4);
        let (wx, wy) = tool.clearance_half_widths_xy_at_z(10.0).unwrap();
        assert!((wx - (0.6 + 10.0 * 30.0_f32.to_radians().tan())).abs() < 1.0e-4);
        assert!((wy - (0.8 + 10.0 * 60.0_f32.to_radians().tan())).abs() < 1.0e-4);
        assert!((tool.clearance_radius_at_z(10.0).unwrap() - wy).abs() < 1.0e-4);

        let ffi_spec = tool.to_ffi_tool_spec();
        assert_eq!(ffi_spec.clearance_mode, 2);
        assert!((ffi_spec.rect_half_angle_x_deg - 30.0).abs() < 1.0e-4);
        assert!((ffi_spec.rect_half_angle_y_deg - 60.0).abs() < 1.0e-4);
    }

    #[test]
    fn test_tool_min_bed_clearance_height_and_max_safe_tilt_inverse() {
        // Default PiecewiseXZ tool: [(tip, 0), (2.5, 2), (9, 6), (22, 18), (28, 45)]
        let mut tool = ToolConfig::default();
        assert_eq!(tool.clearance_mode, ClearanceProfileMode::PiecewiseXZ);
        assert_eq!(tool.min_bed_clearance_height_mm(0.0), 0.0);
        // At 30 deg, z=0 tip flat is skipped and all z>0 stages satisfy r*sin(30) - z*cos(30) <= 0.
        assert_eq!(tool.min_bed_clearance_height_mm(30.0_f32.to_radians()), 0.0);
        let h45 = tool.min_bed_clearance_height_mm(45.0_f32.to_radians());
        let expected_h45 = 22.0 * 45.0_f32.to_radians().sin() - 18.0 * 45.0_f32.to_radians().cos();
        assert!((h45 - expected_h45).abs() < 1.0e-3, "h45={h45}, expected={expected_h45}");
        let h60 = tool.min_bed_clearance_height_mm(60.0_f32.to_radians());
        let expected_h60 = 22.0 * 60.0_f32.to_radians().sin() - 18.0 * 60.0_f32.to_radians().cos();
        assert!((h60 - expected_h60).abs() < 1.0e-3, "h60={h60}, expected={expected_h60}");

        // Exact inverse property across all 3 ClearanceProfileMode variants
        for mode in [
            ClearanceProfileMode::PiecewiseXZ,
            ClearanceProfileMode::ParametricCone,
            ClearanceProfileMode::RectilinearCone,
        ] {
            tool.clearance_mode = mode;
            for deg in [15.0_f32, 30.0, 45.0, 60.0, 75.0] {
                let gamma = deg.to_radians();
                let h = tool.min_bed_clearance_height_mm(gamma);
                if h > 1.0e-4 {
                    let recovered = tool.max_bed_safe_tilt_rad(h, 85.0_f32.to_radians());
                    assert!(
                        (recovered - gamma).abs() < 1.0e-4,
                        "mode={mode:?}, deg={deg}: h={h}, recovered={} deg",
                        recovered.to_degrees()
                    );
                }
            }
        }
    }

    #[test]
    fn test_order_field_mode_roundtrip() {
        assert_eq!(OrderFieldMode::default(), OrderFieldMode::ConstrainedNonPlanar);
        for mode in OrderFieldMode::ALL {
            assert_eq!(OrderFieldMode::from_u8(mode.as_u8()), mode);
            let json = serde_json::to_string(&mode).unwrap();
            let decoded: OrderFieldMode = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, mode);
        }
    }

    #[test]
    fn test_five_axis_bc_ik_fk_roundtrip_zenith_unwrapping_and_bilateral_b() {
        let mut mcfg = MachineKinematicsConfig {
            kinematics_mode: FiveAxisKinematicsMode::FiveAxisBC,
            b_min_deg: 0.0,
            b_max_deg: 75.0,
            c_continuous: true,
            invert_b: false,
            invert_c: false,
            c_zero_offset_deg: 0.0,
            ..Default::default()
        };
        mcfg.sanitize();

        // 1. Roundtrip IK -> FK across all 4 quadrants and multiple polar tilts
        for &tilt_deg in &[5.0f32, 18.0, 35.0, 60.0] {
            for &az_deg in &[-165.0f32, -90.0, -30.0, 0.0, 45.0, 120.0, 179.0] {
                let b_rad = tilt_deg.to_radians();
                let c_rad = az_deg.to_radians();
                let u_in = Vec3::new(
                    b_rad.sin() * c_rad.cos(),
                    b_rad.sin() * c_rad.sin(),
                    b_rad.cos(),
                )
                .normalize();
                let (b_out, c_out, u_clamped) = mcfg.nozzle_axis_to_bc_deg(u_in, 0.0, 0.0, 75.0);
                assert!((u_clamped - u_in).length() < 1.0e-5);
                let u_fk = mcfg.bc_deg_to_nozzle_axis(b_out, c_out);
                assert!(
                    (u_fk - u_in).length() < 1.0e-4,
                    "IK->FK mismatch at tilt={tilt_deg}, az={az_deg}: got {u_fk:?}, expected {u_in:?}"
                );
            }
        }

        // 2. Zenith singularity lock: when B < 0.25 deg, C must remain locked at prev_c_deg
        let (b_zenith, c_zenith, _) = mcfg.nozzle_axis_to_bc_deg(Vec3::Z, 12.0, 137.5, 60.0);
        assert!(b_zenith.abs() < 1.0e-5);
        assert!(
            (c_zenith - 137.5).abs() < 1.0e-5,
            "Expected C locked at 137.5 deg at zenith, got {c_zenith}"
        );

        // 3. Continuous C unwrapping across +-180 deg seam (full 720 deg loop)
        let mut prev_b = 20.0f32;
        let mut prev_c = 0.0f32;
        for step in 1..=72 {
            let target_c_deg = (step as f32) * 10.0; // 10 deg .. 720 deg
            let u = mcfg.bc_deg_to_nozzle_axis(20.0, target_c_deg);
            let (b_next, c_next, _) = mcfg.nozzle_axis_to_bc_deg(u, prev_b, prev_c, 60.0);
            assert!((b_next - 20.0).abs() < 1.0e-3);
            assert!(
                (c_next - target_c_deg).abs() < 1.0e-2,
                "Continuous C unwrap failed at step {step}: got {c_next}, expected {target_c_deg}"
            );
            prev_b = b_next;
            prev_c = c_next;
        }

        // 4. Bounded C mode (c_continuous = false) wraps to [-180, 180]
        mcfg.c_continuous = false;
        let u_wrap = mcfg.bc_deg_to_nozzle_axis(25.0, -170.0);
        let (_, c_bounded, _) = mcfg.nozzle_axis_to_bc_deg(u_wrap, 25.0, 175.0, 60.0);
        assert!(
            (-180.0..=180.0).contains(&c_bounded) && (c_bounded - (-170.0)).abs() < 1.0e-3,
            "Bounded C should wrap into [-180, 180], got {c_bounded}"
        );

        // 5. Bilateral B range (b_min_deg = -60, b_max_deg = 60): selects (-B, C~0) when prev_b < 0 and prev_c ~ 0
        mcfg.c_continuous = true;
        mcfg.b_min_deg = -60.0;
        mcfg.b_max_deg = 60.0;
        // Vector tilted toward -X: u = (-sin(20), 0, cos(20)) -> (+20 deg, 180 deg) OR (-20 deg, 0 deg)
        let u_neg_x = Vec3::new(-20.0_f32.to_radians().sin(), 0.0, 20.0_f32.to_radians().cos());
        let (b_bi, c_bi, _) = mcfg.nozzle_axis_to_bc_deg(u_neg_x, -15.0, 2.0, 60.0);
        assert!(
            (b_bi - (-20.0)).abs() < 1.0e-3 && c_bi.abs() < 1.0e-3,
            "Expected bilateral posture (-20 deg, 0 deg) instead of 180 deg C flip, got B={b_bi}, C={c_bi}"
        );

        // 6. Dynamic gravity coupling in bed coordinates when bed_tilts_with_b = true (AGENTS.md Rule 2)
        mcfg.bed_tilts_with_b = true;
        let g_tilted = mcfg.gravity_bed_at_bc(30.0, 0.0);
        assert!((g_tilted.length() - 1.0).abs() < 1.0e-5);
        assert!(
            g_tilted.x.abs() > 0.45 && (g_tilted.z - (-30.0_f32.to_radians().cos())).abs() < 1.0e-4,
            "Expected tilted gravity vector in bed frame, got {g_tilted:?}"
        );
    }

    #[test]
    fn test_five_axis_tilting_bed_ab_ik_fk_and_gravity_tracking() {
        let mut mcfg = MachineKinematicsConfig {
            kinematics_mode: FiveAxisKinematicsMode::FiveAxisTiltingBedAB,
            a_min_deg: -45.0,
            a_max_deg: 45.0,
            b_min_deg: -45.0,
            b_max_deg: 45.0,
            invert_a: false,
            invert_b: false,
            ..Default::default()
        };
        mcfg.sanitize();
        assert!(mcfg.gravity_couples_to_bed_tilt());
        assert_eq!(mcfg.kinematics_mode.rotary_axis_letters(), ("A", "B"));

        for &a_in in &[-30.0f32, -15.0, 0.0, 12.5, 28.0] {
            for &b_in in &[-25.0f32, -10.0, 0.0, 18.0, 32.0] {
                let u_fk = mcfg.ab_deg_to_nozzle_axis(a_in, b_in);
                let (a_out, b_out, u_clamped) = mcfg.nozzle_axis_to_bc_deg(u_fk, 0.0, 0.0, 60.0);
                assert!(
                    (a_out - a_in).abs() < 1.0e-3 && (b_out - b_in).abs() < 1.0e-3,
                    "AB IK->FK mismatch: in=({a_in}, {b_in}), out=({a_out}, {b_out})"
                );
                assert!((u_clamped - u_fk).length() < 1.0e-4);

                // Verify gravity dynamically tracks -(nozzle_axis_bed) as the bed tilts (AGENTS.md Rule 2)
                let g_bed = mcfg.gravity_bed_at_bc(a_out, b_out);
                assert!(
                    (g_bed + u_fk).length() < 1.0e-4,
                    "Expected gravity_bed = -u_fk in tilting-bed frame, got g={g_bed:?}, u={u_fk:?}"
                );
            }
        }
    }

    #[test]
    fn test_maxwell_trident_250_300_derived_angular_rates_match_cad() {
        let mut mc250 = MaxwellCouplingConfig::voron_trident_250();
        mc250.max_z_speed_mms = 100.0;

        // Verify flat home rail carriage positions match Trident 250 CAD (55.3 mm front, 82.2 mm rear)
        let flat250 = mc250.solve_pose(Vec3::ZERO, 0.0, 0.0);
        assert!(flat250.all_limits_ok());
        assert!((flat250.rail_pos_mm[0] - 55.3).abs() < 0.2);
        assert!((flat250.rail_pos_mm[1] - 55.3).abs() < 0.2);
        assert!((flat250.rail_pos_mm[2] - 82.2).abs() < 0.2);
        for &z in &flat250.actuator_z_mm {
            assert!(z.abs() < 1.0e-4);
        }

        // Verify pure pitch/roll & 360-deg center vs worst-corner rates match CAD analysis
        let sum250 = mc250.derived_angular_rate_summary(254.0, 254.0);
        assert!(
            (sum250.pure_pitch_center_deg_s - 47.7).abs() < 0.5,
            "Expected ~47.7 deg/s center pitch, got {:.2}",
            sum250.pure_pitch_center_deg_s
        );
        assert!(
            (sum250.pure_roll_center_deg_s - 47.7).abs() < 0.5,
            "Expected ~47.7 deg/s center roll, got {:.2}",
            sum250.pure_roll_center_deg_s
        );
        assert!(
            (sum250.center_min_deg_s - 39.0).abs() < 0.7,
            "Expected ~39.0 deg/s 360-deg center floor, got {:.2}",
            sum250.center_min_deg_s
        );
        assert!(
            sum250.corner_min_deg_s < 0.5 * sum250.center_min_deg_s,
            "Worst corner ({:.1}) must be under half of center rate ({:.1})",
            sum250.corner_min_deg_s,
            sum250.center_min_deg_s
        );
        assert!(
            (sum250.corner_min_deg_s - 17.7).abs() < 0.7,
            "Expected ~17.7 deg/s worst corner rate, got {:.2}",
            sum250.corner_min_deg_s
        );

        // Verify ±24° pure poses remain within 100mm MGN9 rail margins on both 250 and 300
        let mc300 = MaxwellCouplingConfig::voron_trident_300();
        for (label, mc) in [("250", &mc250), ("300", &mc300)] {
            for (rx, ry) in [(24.0, 0.0), (-24.0, 0.0), (0.0, 24.0), (0.0, -24.0)] {
                let pose = mc.solve_pose(Vec3::ZERO, rx, ry);
                assert!(
                    pose.bearing_ok && pose.rails_ok,
                    "Trident {label} pose ({rx}, {ry}) should clear bearing & rail limits: {pose:?}"
                );
                assert!(
                    pose.min_rail_margin_mm > 2.0,
                    "Trident {label} pose ({rx}, {ry}) min rail margin too small: {:.2}",
                    pose.min_rail_margin_mm
                );
            }
        }
    }

    #[test]
    fn test_maxwell_clamp_enforces_bearing_rail_and_z_stroke_limits() {
        let mut mcfg = MachineKinematicsConfig {
            kinematics_mode: FiveAxisKinematicsMode::FiveAxisTiltingBedAB,
            bed_tilt_rate_model: BedTiltRateModel::ThreePointMaxwell,
            maxwell_coupling: MaxwellCouplingConfig::voron_trident_250(),
            ..Default::default()
        };

        // 1. Compound bearing cone clamp (~35 deg -> <= 24 deg)
        let (a1, b1, sol1, flags1) = mcfg.clamp_ab_to_maxwell_limits(Vec3::ZERO, 28.0, 22.0);
        assert!(flags1.bearing_clamped);
        assert!(sol1.all_limits_ok());
        assert!(sol1.compound_tilt_deg <= 24.01);
        assert!(a1.abs() < 28.0 && b1.abs() < 22.0);

        // 2. Z-stroke limit near bottom of travel (z = 195 mm vs 204.75 mm max Z down)
        let (a2, b2, sol2, flags2) =
            mcfg.clamp_ab_to_maxwell_limits(Vec3::new(0.0, 0.0, 195.0), 0.0, 20.0);
        assert!(flags2.z_stroke_clamped);
        assert!(!flags2.z_stroke_unreachable);
        assert!(sol2.z_stroke_ok);
        assert!(b2.abs() < 20.0 && a2.abs() < 0.01);
        for &z in &sol2.actuator_z_mm {
            assert!(z >= -mcfg.maxwell_coupling.z_actuator_down_max_mm - 0.01);
        }

        // 3. Rail stroke tightening triggers rail clamp while keeping rails_ok
        mcfg.maxwell_coupling.rail_stroke_max_mm = [60.0, 60.0, 88.0];
        let (_a3, b3, sol3, flags3) = mcfg.clamp_ab_to_maxwell_limits(Vec3::ZERO, 0.0, 22.0);
        assert!(flags3.rail_clamped);
        assert!(sol3.rails_ok);
        assert!(b3.abs() < 22.0);

        // 4. Out-of-stroke height flags unreachable cleanly
        let (a4, b4, _sol4, flags4) =
            mcfg.clamp_ab_to_maxwell_limits(Vec3::new(0.0, 0.0, 220.0), 10.0, 10.0);
        assert!(flags4.z_stroke_unreachable);
        assert_eq!((a4, b4), (0.0, 0.0));
    }

    #[test]
    fn test_orientation_relaxation_defaults_and_sanitize() {
        let mcfg = MachineKinematicsConfig::default();
        assert!(mcfg.relax_infill_orientation);
        assert!((mcfg.orientation_relaxation_strength - 1.0).abs() < 1.0e-5);
        assert!((mcfg.orientation_relaxation_max_dev_deg - 18.0).abs() < 1.0e-5);

        // Backward-compatible serde deserialization when fields are absent
        let decoded: MachineKinematicsConfig = serde_json::from_str("{}").unwrap();
        assert!(decoded.relax_infill_orientation);
        assert!((decoded.orientation_relaxation_strength - 1.0).abs() < 1.0e-5);
        assert!((decoded.orientation_relaxation_max_dev_deg - 18.0).abs() < 1.0e-5);

        let mut clamped = MachineKinematicsConfig {
            orientation_relaxation_strength: 2.5,
            orientation_relaxation_max_dev_deg: 90.0,
            ..Default::default()
        };
        clamped.sanitize();
        assert!((clamped.orientation_relaxation_strength - 1.0).abs() < 1.0e-5);
        assert!((clamped.orientation_relaxation_max_dev_deg - 45.0).abs() < 1.0e-5);

        clamped.orientation_relaxation_strength = -0.5;
        clamped.orientation_relaxation_max_dev_deg = -10.0;
        clamped.sanitize();
        assert_eq!(clamped.orientation_relaxation_strength, 0.0);
        assert_eq!(clamped.orientation_relaxation_max_dev_deg, 0.0);
    }

    #[test]
    fn test_pa_flow_table_defaults_sanitize_and_tool_effective_override() {
        let mut cfg = SlicerConfig::default();
        assert!(!cfg.gcode.use_pa_flow_table);
        assert!(cfg.gcode.pa_flow_table.is_empty());

        cfg.gcode.pa_flow_table = vec![
            PaFlowPoint::new(26.0, 0.030),
            PaFlowPoint::new(4.0, 0.038),
            PaFlowPoint::new(14.0, 0.025),
            PaFlowPoint::new(14.02, 0.024), // duplicate within 0.05 mm3/s -> replaces prior
            PaFlowPoint::new(f32::NAN, 0.020),
            PaFlowPoint::new(200.0, 0.9),   // clamped to (120.0, 0.5)
        ];
        cfg.gcode.sanitize();
        assert_eq!(cfg.gcode.pa_flow_table.len(), 4);
        assert!((cfg.gcode.pa_flow_table[0].flow_mm3s - 4.0).abs() < 1.0e-4);
        assert!((cfg.gcode.pa_flow_table[1].flow_mm3s - 14.02).abs() < 1.0e-4);
        assert!((cfg.gcode.pa_flow_table[1].pa_s - 0.024).abs() < 1.0e-4);
        assert!((cfg.gcode.pa_flow_table[2].flow_mm3s - 26.0).abs() < 1.0e-4);
        assert!((cfg.gcode.pa_flow_table[3].flow_mm3s - 120.0).abs() < 1.0e-4);
        assert!((cfg.gcode.pa_flow_table[3].pa_s - 0.5).abs() < 1.0e-4);

        let mut tool = ToolConfig::standard_tool(1, "T1", 0.40, 220.0);
        assert!(!tool.has_custom_filament_config());
        tool.use_pa_flow_table = true;
        tool.pa_flow_table = vec![
            PaFlowPoint::new(4.0, 0.040),
            PaFlowPoint::new(16.0, 0.022),
            PaFlowPoint::new(28.0, 0.031),
        ];
        assert!(tool.has_custom_filament_config());
        let eff = tool.effective_gcode_config(&GcodeProcessConfig::default());
        assert!(eff.use_pa_flow_table);
        assert_eq!(eff.pa_flow_table.len(), 3);
    }
}
