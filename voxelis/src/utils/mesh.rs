use std::collections::HashMap;

#[cfg(feature = "trace_greedy_timings")]
use std::time::{Duration, Instant};

use glam::{IVec3, UVec2, UVec3, Vec3};

use crate::{
    BlockId, Lod, MaxDepth, TraversalDepth, VoxInterner, VoxelTrait,
    spatial::{VoxOpsChunkConfig, VoxOpsChunkLocalContainer, VoxOpsConfig, VoxOpsState},
    utils::common::get_at_depth,
    world::VoxChunk,
};

pub const CUBE_VERTS: [Vec3; 8] = [
    Vec3::new(0.0, 1.0, 0.0),
    Vec3::new(1.0, 1.0, 0.0),
    Vec3::new(1.0, 1.0, 1.0),
    Vec3::new(0.0, 1.0, 1.0),
    Vec3::new(0.0, 0.0, 0.0),
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(1.0, 0.0, 1.0),
    Vec3::new(0.0, 0.0, 1.0),
];

pub const VEC_RIGHT: Vec3 = Vec3::X;
pub const VEC_LEFT: Vec3 = Vec3::NEG_X;
pub const VEC_UP: Vec3 = Vec3::Y;
pub const VEC_DOWN: Vec3 = Vec3::NEG_Y;
pub const VEC_FORWARD: Vec3 = Vec3::NEG_Z;
pub const VEC_BACK: Vec3 = Vec3::Z;
pub const CUBE_NORMALS: [Vec3; 6] = [VEC_UP, VEC_RIGHT, VEC_DOWN, VEC_LEFT, VEC_FORWARD, VEC_BACK];

pub const VERTS_YZ_POS: [usize; 4] = [2, 5, 6, 1];
pub const VERTS_YZ_NEG: [usize; 4] = [0, 7, 4, 3];
pub const VERTS_XZ_POS: [usize; 4] = [0, 2, 3, 1];
pub const VERTS_XZ_NEG: [usize; 4] = [7, 5, 4, 6];
pub const VERTS_XY_POS: [usize; 4] = [3, 6, 7, 2];
pub const VERTS_XY_NEG: [usize; 4] = [1, 4, 5, 0];
pub const IJK_YZ: [usize; 3] = [2, 1, 0];
pub const IJK_XZ: [usize; 3] = [0, 2, 1];
pub const IJK_XY: [usize; 3] = [0, 1, 2];
pub const NORMAL_YZ_POS: usize = 1;
pub const NORMAL_YZ_NEG: usize = 3;
pub const NORMAL_XZ_POS: usize = 0;
pub const NORMAL_XZ_NEG: usize = 2;
pub const NORMAL_XY_POS: usize = 5;
pub const NORMAL_XY_NEG: usize = 4;

pub const MAX_VOXELS_PER_AXIS: usize = 64;
pub const PLANE_SIZE: usize = MAX_VOXELS_PER_AXIS * MAX_VOXELS_PER_AXIS;
pub const PLANE_SIZE_ALL_AXES: usize = PLANE_SIZE * 3;
pub const VOLUME_SIZE: usize = PLANE_SIZE * MAX_VOXELS_PER_AXIS;

#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum ExternalPlane {
    YZPos,
    YZNeg,
    XZPos,
    XZNeg,
    XYPos,
    XYNeg,
}

pub const PLANE_YZ_OFFSET: usize = 0;
pub const PLANE_XZ_OFFSET: usize = PLANE_SIZE;
pub const PLANE_XY_OFFSET: usize = PLANE_SIZE * 2;

struct PlaneData {
    pub plane: Plane,
    pub offset: usize,
    pub global_active_idx: usize,
    pub pos: ExternalPlane,
    pub neg: ExternalPlane,
}

const PLANES: [PlaneData; 3] = [
    PlaneData {
        plane: Plane::YZ,
        offset: PLANE_YZ_OFFSET,
        global_active_idx: 0,
        pos: ExternalPlane::YZPos,
        neg: ExternalPlane::YZNeg,
    },
    PlaneData {
        plane: Plane::XZ,
        offset: PLANE_XZ_OFFSET,
        global_active_idx: 2,
        pos: ExternalPlane::XZPos,
        neg: ExternalPlane::XZNeg,
    },
    PlaneData {
        plane: Plane::XY,
        offset: PLANE_XY_OFFSET,
        global_active_idx: 4,
        pos: ExternalPlane::XYPos,
        neg: ExternalPlane::XYNeg,
    },
];

#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum Dir {
    Pos,
    Neg,
}

#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum Plane {
    XY,
    XZ,
    YZ,
}

pub struct AxisOccupancy {
    pub active: u64,
    pub min: usize,
    pub max: usize,
}

impl AxisOccupancy {
    pub fn new(active: u64) -> Self {
        if active == 0 {
            Self {
                active,
                min: 0,
                max: 0,
            }
        } else {
            let min = active.trailing_zeros() as usize;
            let max = (64 - active.leading_zeros()) as usize;

            Self { active, min, max }
        }
    }
}

#[derive(Default)]
pub struct MeshData {
    pub vertices: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

#[cfg(feature = "trace_greedy_timings")]
#[derive(Default, Debug)]
pub struct GreedyTimings {
    pub builder_default: Duration,
    pub filling_external: Duration,
    pub generate_occupancy_masks: Duration,
    pub build_occupancy_masks: Duration,
    pub enclosed: Duration,
    pub prep: Duration,
    pub phase_1: Duration,
    pub phase_2: Duration,
    pub phase_3: Duration,
    pub bevy_mesh: Duration,
    pub total_mesh_arrays: Duration,
    pub total: Duration,
}

pub type ExternalOccupancyMasks = [u64; MAX_VOXELS_PER_AXIS];

pub struct OccupancyData {
    pub global: Vec<u64>,
    pub global_active: [AxisOccupancy; 6],
    pub external: Vec<u64>,
    pub external_exists: [bool; 6],
    pub per_material: Vec<Vec<u64>>,
    pub materials: Vec<(usize, usize)>,
}

pub struct OccupancyDataBuilder {
    /// Global occupancy masks for all axes.
    pub global: Vec<u64>,
    pub global_active: [u64; 6],
    /// External occupancy masks for each axis - front, back, top, bottom, left, right.
    pub external: Vec<u64>,
    /// Flags indicating if there are any voxels on the external sides.
    pub external_exists: [bool; 6],
    /// Per material occupancy masks for each axis.
    pub per_material: HashMap<usize, Vec<u64>>,
    /// Materials with their counts.
    pub materials: HashMap<usize, usize>,
}

impl MeshData {
    pub fn clear(&mut self) {
        #[cfg(feature = "tracy")]
        let _span = tracy_client::span!("MeshData::clear");

        self.vertices.clear();
        self.normals.clear();
        self.indices.clear();
    }
}

struct SliceData {
    global_offset: Vec3,
    voxel_size: f32,
    min_row: usize,
    max_row: usize,
    plane: Plane,
    dir: Dir,
}

#[cfg(feature = "trace_greedy_timings")]
impl GreedyTimings {
    pub fn reset(&mut self) {
        self.builder_default = Duration::ZERO;
        self.filling_external = Duration::ZERO;
        self.generate_occupancy_masks = Duration::ZERO;
        self.build_occupancy_masks = Duration::ZERO;
        self.enclosed = Duration::ZERO;
        self.prep = Duration::ZERO;
        self.phase_1 = Duration::ZERO;
        self.phase_2 = Duration::ZERO;
        self.phase_3 = Duration::ZERO;
        self.bevy_mesh = Duration::ZERO;
        self.total_mesh_arrays = Duration::ZERO;
        self.total = Duration::ZERO;
    }

    pub fn sum(&mut self) {
        self.total = self.builder_default
            + self.filling_external
            + self.generate_occupancy_masks
            + self.build_occupancy_masks
            + self.enclosed
            + self.prep
            + self.phase_1
            + self.phase_2
            + self.phase_3
            + self.bevy_mesh
            + self.total_mesh_arrays;
    }
}

impl Default for OccupancyDataBuilder {
    fn default() -> Self {
        #[cfg(feature = "tracy")]
        let _span = tracy_client::span!("OccupancyDataBuilder::default");

        Self {
            global: vec![0u64; PLANE_SIZE_ALL_AXES],
            global_active: [0u64; 6],
            external: vec![0u64; MAX_VOXELS_PER_AXIS * 6],
            external_exists: [false; 6],
            per_material: HashMap::new(),
            materials: HashMap::new(),
        }
    }
}

impl OccupancyDataBuilder {
    pub fn build(mut self) -> OccupancyData {
        #[cfg(feature = "tracy")]
        let _span = tracy_client::span!("OccupancyDataBuilder::build");

        let mut materials = self.materials.into_iter().collect::<Vec<_>>();
        materials.sort_by(|a, b| a.0.cmp(&b.0));

        let mut per_material = Vec::with_capacity(materials.len());

        for (material_id, _) in &materials {
            per_material.push(self.per_material.remove(material_id).unwrap());
        }

        OccupancyData {
            global: self.global,
            global_active: self.global_active.map(AxisOccupancy::new),
            external: self.external,
            external_exists: self.external_exists,
            per_material,
            materials,
        }
    }

    pub fn fill_external_side(&mut self, external_plane: ExternalPlane) {
        #[cfg(feature = "tracy")]
        let _span = tracy_client::span!("OccupancyDataBuilder::fill_external_side");

        let start = external_plane as usize * MAX_VOXELS_PER_AXIS;
        let end = start + MAX_VOXELS_PER_AXIS;
        self.external[start..end].fill(u64::MAX);
    }

    pub fn clear_external_side(&mut self, external_plane: ExternalPlane) {
        #[cfg(feature = "tracy")]
        let _span = tracy_client::span!("OccupancyDataBuilder::clear_external_side");

        let start = external_plane as usize * MAX_VOXELS_PER_AXIS;
        let end = start + MAX_VOXELS_PER_AXIS;
        self.external[start..end].fill(0);
    }
}

#[inline(always)]
pub const fn extract_plane_dir(external_plane: ExternalPlane) -> (Plane, Dir) {
    match external_plane {
        ExternalPlane::YZPos => (Plane::YZ, Dir::Pos),
        ExternalPlane::YZNeg => (Plane::YZ, Dir::Neg),
        ExternalPlane::XZPos => (Plane::XZ, Dir::Pos),
        ExternalPlane::XZNeg => (Plane::XZ, Dir::Neg),
        ExternalPlane::XYPos => (Plane::XY, Dir::Pos),
        ExternalPlane::XYNeg => (Plane::XY, Dir::Neg),
    }
}

pub fn generate_external_occupancy_mask<T: VoxelTrait>(
    interner: &VoxInterner<T>,
    builder: &mut OccupancyDataBuilder,
    root_id: &BlockId,
    max_depth: MaxDepth,
    external_plane: ExternalPlane,
    offset: UVec2,
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("generate_external_occupancy_mask");

    let max_depth = max_depth.max();
    let voxels_per_axis = 1 << max_depth;

    let start_col = offset.x as usize;
    let start_row = offset.y as usize;

    let (plane, dir) = extract_plane_dir(external_plane);

    let offset_start = external_plane as usize * MAX_VOXELS_PER_AXIS;
    let offset_end = offset_start + MAX_VOXELS_PER_AXIS;

    let external_plane = &mut builder.external[offset_start..offset_end];

    let depth = TraversalDepth::new(0, max_depth);

    let pos_vox = match dir {
        Dir::Pos => 0,
        Dir::Neg => (voxels_per_axis - 1) as i32,
    };

    if !root_id.is_empty() {
        if root_id.is_branch() {
            let mut pos = IVec3::default();

            match plane {
                Plane::YZ => {
                    pos.x = pos_vox;

                    for y in 0..voxels_per_axis {
                        pos.y = y as i32;
                        let row = start_row + y;

                        for z in 0..voxels_per_axis {
                            pos.z = z as i32;

                            if get_at_depth(interner, *root_id, &pos, &depth).is_some() {
                                external_plane[row] |= 1u64 << (start_col + z);
                            }
                        }
                    }
                }
                Plane::XZ => {
                    pos.y = pos_vox;

                    for z in 0..voxels_per_axis {
                        pos.z = z as i32;
                        let row = start_row + z;

                        for x in 0..voxels_per_axis {
                            pos.x = x as i32;

                            if get_at_depth(interner, *root_id, &pos, &depth).is_some() {
                                external_plane[row] |= 1u64 << (start_col + x);
                            }
                        }
                    }
                }
                Plane::XY => {
                    pos.z = pos_vox;

                    for y in 0..voxels_per_axis {
                        pos.y = y as i32;
                        let row = start_row + y;

                        for x in 0..voxels_per_axis {
                            pos.x = x as i32;

                            if get_at_depth(interner, *root_id, &pos, &depth).is_some() {
                                external_plane[row] |= 1u64 << (start_col + x);
                            }
                        }
                    }
                }
            }
        } else {
            let bit_mask = if voxels_per_axis == 64 {
                u64::MAX
            } else {
                ((1u64 << voxels_per_axis) - 1) << start_col
            };

            for r in 0..voxels_per_axis {
                let row = start_row + r;
                external_plane[row] |= bit_mask;
            }
        }
    }
}

#[derive(Default)]
struct ActiveAxes {
    x: u64,
    y: u64,
    z: u64,
}

#[inline(always)]
fn fill_region_into_slices(
    global: &mut [u64],
    occupancy_per_axis: &mut [u64],
    active: &mut ActiveAxes,
    material_count: &mut usize,
    region_offset: UVec3,
    side: u32,
) {
    let side = side as usize;
    let start_x = region_offset.x as usize;
    let start_y = region_offset.y as usize;
    let start_z = region_offset.z as usize;

    if side == 1 {
        *material_count += 1;

        let x_mask = 1u64 << start_x;
        let y_mask = 1u64 << start_y;
        let z_mask = 1u64 << start_z;

        active.x |= x_mask;
        active.y |= y_mask;
        active.z |= z_mask;

        let index_y = PLANE_XZ_OFFSET + start_z * MAX_VOXELS_PER_AXIS + start_x;
        global[index_y] |= y_mask;
        occupancy_per_axis[index_y] |= y_mask;

        let index_z = PLANE_XY_OFFSET + start_y * MAX_VOXELS_PER_AXIS + start_x;
        global[index_z] |= z_mask;
        occupancy_per_axis[index_z] |= z_mask;

        let index_x = PLANE_YZ_OFFSET + start_y * MAX_VOXELS_PER_AXIS + start_z;
        global[index_x] |= x_mask;
        occupancy_per_axis[index_x] |= x_mask;
        return;
    }

    let volume = side * side * side;
    *material_count += volume;

    if side != MAX_VOXELS_PER_AXIS {
        let run_mask = (1u64 << side) - 1;

        let x_mask = run_mask << start_x;
        let y_mask = run_mask << start_y;
        let z_mask = run_mask << start_z;

        active.x |= x_mask;
        active.y |= y_mask;
        active.z |= z_mask;

        for i in 0..side {
            let z = start_z + i;
            let y = start_y + i;

            let index_base_y = PLANE_XZ_OFFSET + z * MAX_VOXELS_PER_AXIS + start_x;
            let index_base_z = PLANE_XY_OFFSET + y * MAX_VOXELS_PER_AXIS + start_x;
            let index_base_x = PLANE_YZ_OFFSET + y * MAX_VOXELS_PER_AXIS + start_z;

            for j in 0..side {
                let index_y = index_base_y + j;
                global[index_y] |= y_mask;
                occupancy_per_axis[index_y] |= y_mask;

                let index_z = index_base_z + j;
                global[index_z] |= z_mask;
                occupancy_per_axis[index_z] |= z_mask;

                let index_x = index_base_x + j;
                global[index_x] |= x_mask;
                occupancy_per_axis[index_x] |= x_mask;
            }
        }
    } else {
        occupancy_per_axis.fill(u64::MAX);
        global.fill(u64::MAX);

        active.x = u64::MAX;
        active.y = u64::MAX;
        active.z = u64::MAX;
    }
}

fn fill_masks_for_region(
    builder: &mut OccupancyDataBuilder,
    region_offset: UVec3,
    side: u32,
    material_id: usize,
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("fill_masks_for_region");

    let side_usize = side as usize;
    let volume = side_usize * side_usize * side_usize;

    if side_usize == MAX_VOXELS_PER_AXIS {
        use std::collections::hash_map::Entry;

        *builder.materials.entry(material_id).or_insert(0) += volume;
        match builder.per_material.entry(material_id) {
            Entry::Occupied(mut e) => {
                e.get_mut().fill(u64::MAX);
            }
            Entry::Vacant(e) => {
                e.insert(vec![u64::MAX; PLANE_SIZE_ALL_AXES]);
            }
        }
        builder.global.fill(u64::MAX);
        builder.global_active = [u64::MAX; 6];
        return;
    }

    let material_count = builder.materials.entry(material_id).or_insert(0);
    let occupancy_per_axis = builder
        .per_material
        .entry(material_id)
        .or_insert_with(|| vec![0; PLANE_SIZE_ALL_AXES]);

    let mut active = ActiveAxes::default();

    fill_region_into_slices(
        &mut builder.global,
        occupancy_per_axis,
        &mut active,
        material_count,
        region_offset,
        side,
    );

    builder.global_active[0] |= active.y;
    builder.global_active[1] |= active.z;
    builder.global_active[2] |= active.z;
    builder.global_active[3] |= active.x;
    builder.global_active[4] |= active.y;
    builder.global_active[5] |= active.x;
}

pub fn generate_occupancy_masks<T: VoxelTrait>(
    interner: &VoxInterner<T>,
    builder: &mut OccupancyDataBuilder,
    root_id: &BlockId,
    max_depth: MaxDepth,
    offset: UVec3,
    #[cfg(feature = "trace_greedy_timings")] timings: &mut GreedyTimings,
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("generate_occupancy_masks");

    #[cfg(feature = "trace_greedy_timings")]
    let now = std::time::Instant::now();

    if root_id.is_empty() {
        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.generate_occupancy_masks = now.elapsed();
        }

        return;
    }

    let default_t = T::default();

    let max_depth = max_depth.max() as u32;

    if !root_id.is_branch() || max_depth == 0 {
        let value = *interner.get_value(root_id);
        if value != default_t {
            let material_id = value.material_id();
            let voxels_per_axis = 1 << max_depth;
            fill_masks_for_region(builder, offset, voxels_per_axis, material_id);
        }

        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.generate_occupancy_masks = now.elapsed();
        }

        return;
    }

    let mut stack = [(BlockId::EMPTY, UVec3::ZERO, 0u32); 64];
    stack[0] = (*root_id, UVec3::ZERO, 0);
    let mut stack_len = 1usize;

    let mut active = ActiveAxes::default();
    // Keep per-material occupancy buffers in a small local table so multi-material
    // chunks never thrash HashMap::remove/insert across neighboring leaves.
    let mut cached_mats: Vec<(usize, Vec<u64>, usize)> = Vec::new();
    let mut last_mat_idx: usize = 0;

    #[inline(always)]
    fn get_or_load_mat<'a>(
        builder: &mut OccupancyDataBuilder,
        cached_mats: &'a mut Vec<(usize, Vec<u64>, usize)>,
        last_mat_idx: &mut usize,
        material_id: usize,
    ) -> (&'a mut [u64], &'a mut usize) {
        if *last_mat_idx < cached_mats.len() && cached_mats[*last_mat_idx].0 == material_id {
            let entry = &mut cached_mats[*last_mat_idx];
            return (&mut entry.1, &mut entry.2);
        }
        for i in 0..cached_mats.len() {
            if cached_mats[i].0 == material_id {
                *last_mat_idx = i;
                let entry = &mut cached_mats[i];
                return (&mut entry.1, &mut entry.2);
            }
        }
        let next_vec = builder
            .per_material
            .remove(&material_id)
            .unwrap_or_else(|| vec![0u64; PLANE_SIZE_ALL_AXES]);
        let next_count = builder.materials.remove(&material_id).unwrap_or(0);
        *last_mat_idx = cached_mats.len();
        cached_mats.push((material_id, next_vec, next_count));
        let entry = &mut cached_mats[*last_mat_idx];
        (&mut entry.1, &mut entry.2)
    }

    while stack_len > 0 {
        stack_len -= 1;
        let (node_id, pos, depth) = stack[stack_len];

        let next_depth = depth + 1;
        let child_cube_half_side = 1u32 << (max_depth - next_depth);
        let childs = interner.get_children_ref(&node_id);
        let mut child_mask = node_id.mask();

        if next_depth < max_depth {
            while child_mask != 0 {
                let i = child_mask.trailing_zeros() as usize;
                child_mask &= child_mask - 1;

                let child_id = childs[i];
                if child_id.is_empty() {
                    continue;
                }

                let idx = i as u32;
                let child_pos = UVec3::new(
                    pos.x + (idx & 1) * child_cube_half_side,
                    pos.y + ((idx & 2) >> 1) * child_cube_half_side,
                    pos.z + ((idx & 4) >> 2) * child_cube_half_side,
                );

                if child_id.is_branch() {
                    stack[stack_len] = (child_id, child_pos, next_depth);
                    stack_len += 1;
                } else {
                    let value = *interner.get_value(&child_id);
                    if value != default_t {
                        let material_id = value.material_id();
                        let (occ_vec, count) = get_or_load_mat(
                            builder,
                            &mut cached_mats,
                            &mut last_mat_idx,
                            material_id,
                        );
                        fill_region_into_slices(
                            &mut builder.global,
                            occ_vec,
                            &mut active,
                            count,
                            offset + child_pos,
                            child_cube_half_side,
                        );
                    }
                }
            }
        } else {
            while child_mask != 0 {
                let i = child_mask.trailing_zeros() as usize;
                child_mask &= child_mask - 1;

                let child_id = childs[i];
                if child_id.is_empty() {
                    continue;
                }

                let value = *interner.get_value(&child_id);
                if value != default_t {
                    let idx = i as u32;
                    let global_pos = UVec3::new(
                        offset.x + pos.x + (idx & 1),
                        offset.y + pos.y + ((idx & 2) >> 1),
                        offset.z + pos.z + ((idx & 4) >> 2),
                    );
                    let material_id = value.material_id();
                    let (occ_vec, count) =
                        get_or_load_mat(builder, &mut cached_mats, &mut last_mat_idx, material_id);
                    fill_region_into_slices(
                        &mut builder.global,
                        occ_vec,
                        &mut active,
                        count,
                        global_pos,
                        1,
                    );
                }
            }
        }
    }

    for (mat_id, mat_vec, mat_count) in cached_mats {
        builder.per_material.insert(mat_id, mat_vec);
        builder.materials.insert(mat_id, mat_count);
    }

    builder.global_active[0] |= active.y;
    builder.global_active[1] |= active.z;
    builder.global_active[2] |= active.z;
    builder.global_active[3] |= active.x;
    builder.global_active[4] |= active.y;
    builder.global_active[5] |= active.x;

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.generate_occupancy_masks = now.elapsed();
    }
}

/// In-place 64x64 bit-matrix transpose (`out[s]` bit `c` == `in[c]` bit `s`).
///
/// Uses the standard 6-stage butterfly block-swap (shifts 32, 16, 8, 4, 2, 1).
/// For shift `s`, mask `M_s` has bit `i` set iff `(i / s) % 2 == 0`, so each
/// stage exchanges the bit at position `log2(s)` between the row index and the
/// column bit index across all 64x64 entries.
#[inline(never)]
fn transpose_bit_matrix_64(a: &mut [u64; MAX_VOXELS_PER_AXIS]) {
    // Stage 0: swap 32x32 off-diagonal bit blocks
    for k in 0..32 {
        let t = ((a[k] >> 32) ^ a[k + 32]) & 0x0000_0000_FFFF_FFFF;
        a[k + 32] ^= t;
        a[k] ^= t << 32;
    }
    // Stage 1: swap 16x16 off-diagonal bit blocks
    for base in (0..64).step_by(32) {
        for k in 0..16 {
            let t = ((a[base + k] >> 16) ^ a[base + k + 16]) & 0x0000_FFFF_0000_FFFF;
            a[base + k + 16] ^= t;
            a[base + k] ^= t << 16;
        }
    }
    // Stage 2: swap 8x8 off-diagonal bit blocks
    for base in (0..64).step_by(16) {
        for k in 0..8 {
            let t = ((a[base + k] >> 8) ^ a[base + k + 8]) & 0x00FF_00FF_00FF_00FF;
            a[base + k + 8] ^= t;
            a[base + k] ^= t << 8;
        }
    }
    // Stage 3: swap 4x4 off-diagonal bit blocks
    for base in (0..64).step_by(8) {
        for k in 0..4 {
            let t = ((a[base + k] >> 4) ^ a[base + k + 4]) & 0x0F0F_0F0F_0F0F_0F0F;
            a[base + k + 4] ^= t;
            a[base + k] ^= t << 4;
        }
    }
    // Stage 4: swap 2x2 off-diagonal bit blocks
    for base in (0..64).step_by(4) {
        for k in 0..2 {
            let t = ((a[base + k] >> 2) ^ a[base + k + 2]) & 0x3333_3333_3333_3333;
            a[base + k + 2] ^= t;
            a[base + k] ^= t << 2;
        }
    }
    // Stage 5: swap 1x1 off-diagonal bit blocks
    for base in (0..64).step_by(2) {
        let t = ((a[base] >> 1) ^ a[base + 1]) & 0x5555_5555_5555_5555;
        a[base + 1] ^= t;
        a[base] ^= t << 1;
    }
}

/// Minimum number of multi-face columns (`>= 2` faces) in a row before switching
/// from sparse per-bit scatter to a 64x64 butterfly bit-matrix transpose.
const ROW_TRANSPOSE_MULTI_COLS_THRESHOLD: u32 = 12;

struct SliceFaceScratch {
    faces: [[u64; MAX_VOXELS_PER_AXIS]; MAX_VOXELS_PER_AXIS],
    counts: [u16; MAX_VOXELS_PER_AXIS],
    active_rows: [u64; MAX_VOXELS_PER_AXIS],
    active_depth: u64,
}

struct RowMultiScratch {
    masks: [u64; MAX_VOXELS_PER_AXIS],
    or_mask: u64,
    cols_mask: u64,
    count: u32,
}

impl SliceFaceScratch {
    const ZERO: Self = Self {
        faces: [[0u64; MAX_VOXELS_PER_AXIS]; MAX_VOXELS_PER_AXIS],
        counts: [0u16; MAX_VOXELS_PER_AXIS],
        active_rows: [0u64; MAX_VOXELS_PER_AXIS],
        active_depth: 0,
    };

    #[inline(always)]
    fn scatter_column(&mut self, mut mask: u64, row: usize, col_bit: u64, row_bit: u64) {
        while mask != 0 {
            let slice = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.faces[slice][row] |= col_bit;
            self.counts[slice] += 1;
            self.active_rows[slice] |= row_bit;
        }
    }

    #[inline(always)]
    fn record_column(
        &mut self,
        multi: &mut RowMultiScratch,
        mask: u64,
        row: usize,
        col: usize,
        col_bit: u64,
        row_bit: u64,
    ) {
        if mask == 0 {
            return;
        }
        if (mask & (mask - 1)) == 0 {
            self.active_depth |= mask;
            let slice = mask.trailing_zeros() as usize;
            self.faces[slice][row] |= col_bit;
            self.counts[slice] += 1;
            self.active_rows[slice] |= row_bit;
        } else {
            if multi.count == 0 {
                multi.masks = [0u64; MAX_VOXELS_PER_AXIS];
            }
            multi.masks[col] = mask;
            multi.or_mask |= mask;
            multi.cols_mask |= col_bit;
            multi.count += 1;
        }
    }

    #[inline(always)]
    fn commit_row_multi(&mut self, multi: &mut RowMultiScratch, row: usize, row_bit: u64) {
        if multi.count == 0 {
            return;
        }
        let mut row_or = multi.or_mask;
        self.active_depth |= row_or;

        if multi.count >= ROW_TRANSPOSE_MULTI_COLS_THRESHOLD {
            transpose_bit_matrix_64(&mut multi.masks);
            while row_or != 0 {
                let slice = row_or.trailing_zeros() as usize;
                row_or &= row_or - 1;
                let bits = multi.masks[slice];
                debug_assert_eq!(self.faces[slice][row] & bits, 0);
                self.faces[slice][row] |= bits;
                self.counts[slice] += bits.count_ones() as u16;
                self.active_rows[slice] |= row_bit;
            }
        } else {
            let mut cols = multi.cols_mask;
            while cols != 0 {
                let col = cols.trailing_zeros() as usize;
                cols &= cols - 1;
                self.scatter_column(multi.masks[col], row, 1u64 << col, row_bit);
            }
        }
    }

    #[inline(always)]
    fn flush_slices(
        &mut self,
        mesh_data: &mut MeshData,
        offset: Vec3,
        voxel_size: f32,
        plane: Plane,
        dir: Dir,
    ) {
        let mut active_depth = self.active_depth;
        self.active_depth = 0;
        while active_depth != 0 {
            let slice = active_depth.trailing_zeros() as usize;
            active_depth &= active_depth - 1;

            let faces_total = self.counts[slice] as usize;
            let active_rows = self.active_rows[slice];
            self.counts[slice] = 0;
            self.active_rows[slice] = 0;

            let slice_data = SliceData {
                global_offset: offset,
                voxel_size,
                min_row: active_rows.trailing_zeros() as usize,
                max_row: (64 - active_rows.leading_zeros()) as usize,
                plane,
                dir,
            };

            generate_greedy_faces_for_slice(
                mesh_data,
                &slice_data,
                slice as f32,
                faces_total,
                &mut self.faces[slice],
            );
        }
    }
}

impl RowMultiScratch {
    const ZERO: Self = Self {
        masks: [0u64; MAX_VOXELS_PER_AXIS],
        or_mask: 0,
        cols_mask: 0,
        count: 0,
    };

    #[inline(always)]
    fn reset_counters(&mut self) {
        self.or_mask = 0;
        self.cols_mask = 0;
        self.count = 0;
    }
}

#[inline(never)]
fn generate_greedy_mesh_single_material(
    occupancy_data: &OccupancyData,
    mesh_data: &mut MeshData,
    max_voxels_per_axis_min_one: usize,
    offset: Vec3,
    voxel_size: f32,
    #[cfg(feature = "trace_greedy_timings")] timings: &mut GreedyTimings,
) {
    #[cfg(feature = "trace_greedy_timings")]
    let now = Instant::now();

    let mut slices_pos = SliceFaceScratch::ZERO;
    let mut slices_neg = SliceFaceScratch::ZERO;
    let mut row_pos = RowMultiScratch::ZERO;
    let mut row_neg = RowMultiScratch::ZERO;

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.prep = now.elapsed();
    }

    let occupancy_per_material = &occupancy_data.per_material[0];

    for plane_data in &PLANES {
        let external_pos_start = plane_data.pos as usize * MAX_VOXELS_PER_AXIS;
        let external_pos =
            &occupancy_data.external[external_pos_start..external_pos_start + MAX_VOXELS_PER_AXIS];

        let external_neg_start = plane_data.neg as usize * MAX_VOXELS_PER_AXIS;
        let external_neg =
            &occupancy_data.external[external_neg_start..external_neg_start + MAX_VOXELS_PER_AXIS];

        let active_rows = occupancy_data.global_active[plane_data.global_active_idx].active;
        let active_cols = occupancy_data.global_active[plane_data.global_active_idx + 1].active;
        if active_rows == 0 || active_cols == 0 {
            continue;
        }

        let global_plane =
            &occupancy_data.global[plane_data.offset..plane_data.offset + PLANE_SIZE];
        let mat_plane = &occupancy_per_material[plane_data.offset..plane_data.offset + PLANE_SIZE];

        #[cfg(feature = "trace_greedy_timings")]
        let now = Instant::now();

        let mut rows = active_rows;
        while rows != 0 {
            let row = rows.trailing_zeros() as usize;
            rows &= rows - 1;

            let row_bit = 1u64 << row;
            let base_idx = row * MAX_VOXELS_PER_AXIS;
            let ext_pos_row = external_pos[row];
            let ext_neg_row = external_neg[row];

            row_pos.reset_counters();
            row_neg.reset_counters();

            let mut cols = active_cols;
            while cols != 0 {
                let col = cols.trailing_zeros() as usize;
                cols &= cols - 1;

                let idx = base_idx + col;
                let mask = global_plane[idx];
                if mask == 0 {
                    continue;
                }

                let mat_mask = mat_plane[idx];
                let mut global_mask_pos = !(mask >> 1) & mask;
                let mut global_mask_neg = !(mask << 1) & mask;

                global_mask_pos &= !(((ext_pos_row >> col) & 1) << max_voxels_per_axis_min_one);
                global_mask_neg &= !((ext_neg_row >> col) & 1);

                let m_pos = mat_mask & global_mask_pos;
                let m_neg = mat_mask & global_mask_neg;
                let col_bit = 1u64 << col;

                slices_pos.record_column(&mut row_pos, m_pos, row, col, col_bit, row_bit);
                slices_neg.record_column(&mut row_neg, m_neg, row, col, col_bit, row_bit);
            }

            slices_pos.commit_row_multi(&mut row_pos, row, row_bit);
            slices_neg.commit_row_multi(&mut row_neg, row, row_bit);
        }

        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.phase_1 += now.elapsed();
        }

        #[cfg(feature = "trace_greedy_timings")]
        let now = Instant::now();

        slices_pos.flush_slices(mesh_data, offset, voxel_size, plane_data.plane, Dir::Pos);
        slices_neg.flush_slices(mesh_data, offset, voxel_size, plane_data.plane, Dir::Neg);

        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.phase_3 += now.elapsed();
        }
    }
}

#[inline(never)]
fn generate_greedy_mesh_multi_material(
    occupancy_data: &OccupancyData,
    mesh_data: &mut MeshData,
    max_voxels_per_axis_min_one: usize,
    offset: Vec3,
    voxel_size: f32,
    #[cfg(feature = "trace_greedy_timings")] timings: &mut GreedyTimings,
) {
    #[cfg(feature = "trace_greedy_timings")]
    let now = Instant::now();

    let materials_len = occupancy_data.materials.len();
    let mut slices_pos = SliceFaceScratch::ZERO;
    let mut slices_neg = SliceFaceScratch::ZERO;
    let mut row_pos = RowMultiScratch::ZERO;
    let mut row_neg = RowMultiScratch::ZERO;
    let mut global_face_masks_pos = [const { 0u64 }; PLANE_SIZE];
    let mut global_face_masks_neg = [const { 0u64 }; PLANE_SIZE];

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.prep = now.elapsed();
    }

    // we iterate over all planes first, to not process global occupancy masks for each material separately
    for plane_data in &PLANES {
        let external_pos_start = plane_data.pos as usize * MAX_VOXELS_PER_AXIS;
        let external_pos =
            &occupancy_data.external[external_pos_start..external_pos_start + MAX_VOXELS_PER_AXIS];

        let external_neg_start = plane_data.neg as usize * MAX_VOXELS_PER_AXIS;
        let external_neg =
            &occupancy_data.external[external_neg_start..external_neg_start + MAX_VOXELS_PER_AXIS];

        let active_rows = occupancy_data.global_active[plane_data.global_active_idx].active;
        let active_cols = occupancy_data.global_active[plane_data.global_active_idx + 1].active;
        if active_rows == 0 || active_cols == 0 {
            continue;
        }

        let global_plane =
            &occupancy_data.global[plane_data.offset..plane_data.offset + PLANE_SIZE];

        #[cfg(feature = "trace_greedy_timings")]
        let now = Instant::now();

        // process global occupancy masks for the plane
        let mut rows = active_rows;
        while rows != 0 {
            let row = rows.trailing_zeros() as usize;
            rows &= rows - 1;

            let base_idx = row * MAX_VOXELS_PER_AXIS;
            let ext_pos_row = external_pos[row];
            let ext_neg_row = external_neg[row];

            let mut cols = active_cols;
            while cols != 0 {
                let col = cols.trailing_zeros() as usize;
                cols &= cols - 1;

                let idx = base_idx + col;
                let mask = global_plane[idx];

                let mut global_mask_pos = !(mask >> 1) & mask;
                let mut global_mask_neg = !(mask << 1) & mask;

                global_mask_pos &= !(((ext_pos_row >> col) & 1) << max_voxels_per_axis_min_one);
                global_mask_neg &= !((ext_neg_row >> col) & 1);

                global_face_masks_pos[idx] = global_mask_pos;
                global_face_masks_neg[idx] = global_mask_neg;
            }
        }

        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.phase_1 += now.elapsed();
        }

        #[cfg(feature = "trace_greedy_timings")]
        let now = Instant::now();

        // generate greedy faces per material and direction of the plane
        for material_idx in 0..materials_len {
            let mat_plane = &occupancy_data.per_material[material_idx]
                [plane_data.offset..plane_data.offset + PLANE_SIZE];

            let mut rows = active_rows;
            while rows != 0 {
                let row = rows.trailing_zeros() as usize;
                rows &= rows - 1;

                let row_bit = 1u64 << row;
                let base_idx = row * MAX_VOXELS_PER_AXIS;

                row_pos.reset_counters();
                row_neg.reset_counters();

                let mut cols = active_cols;
                while cols != 0 {
                    let col = cols.trailing_zeros() as usize;
                    cols &= cols - 1;

                    let idx = base_idx + col;
                    let mask = mat_plane[idx];
                    if mask == 0 {
                        continue;
                    }

                    let m_pos = mask & global_face_masks_pos[idx];
                    let m_neg = mask & global_face_masks_neg[idx];
                    let col_bit = 1u64 << col;

                    slices_pos.record_column(&mut row_pos, m_pos, row, col, col_bit, row_bit);
                    slices_neg.record_column(&mut row_neg, m_neg, row, col, col_bit, row_bit);
                }

                slices_pos.commit_row_multi(&mut row_pos, row, row_bit);
                slices_neg.commit_row_multi(&mut row_neg, row, row_bit);
            }

            slices_pos.flush_slices(mesh_data, offset, voxel_size, plane_data.plane, Dir::Pos);
            slices_neg.flush_slices(mesh_data, offset, voxel_size, plane_data.plane, Dir::Neg);
        }

        #[cfg(feature = "trace_greedy_timings")]
        {
            timings.phase_3 += now.elapsed();
        }
    }
}

// This function generates greedy mesh arrays from occupancy data.
// It can process simultaneosly multiple chunks with same size
// -     1 ( 1x 1x 1) chunks of 64x64x64 voxels
// -     8 ( 2x 2x 2) chunks of 32x32x32 voxels
// -    64 ( 4x 4x 4) chunks of 16x16x16 voxels
// -   512 ( 8x 8x 8) chunks of  8x 8x 8 voxels
// -  4096 (16x16x16) chunks of  4x 4x 4 voxels
// - 32768 (32x32x32) chunks of  2x 2x 2 voxels
pub fn generate_greedy_mesh_arrays(
    occupancy_data: &OccupancyData,
    mesh_data: &mut MeshData,
    max_depth: MaxDepth,
    offset: Vec3,
    voxel_size: f32,
    #[cfg(feature = "trace_greedy_timings")] timings: &mut GreedyTimings,
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("generate_greedy_mesh_arrays");

    #[cfg(feature = "trace_greedy_timings")]
    let now = std::time::Instant::now();

    let enclosed = occupancy_data.external.iter().all(|&mask| mask == u64::MAX);

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.enclosed = now.elapsed();
    }

    if enclosed {
        return;
    }

    let materials_len = occupancy_data.materials.len();
    if materials_len == 0 {
        return;
    }

    let max_voxels_per_axis_min_one = (1usize << max_depth.as_usize()) - 1;

    if materials_len == 1 {
        generate_greedy_mesh_single_material(
            occupancy_data,
            mesh_data,
            max_voxels_per_axis_min_one,
            offset,
            voxel_size,
            #[cfg(feature = "trace_greedy_timings")]
            timings,
        );
    } else {
        generate_greedy_mesh_multi_material(
            occupancy_data,
            mesh_data,
            max_voxels_per_axis_min_one,
            offset,
            voxel_size,
            #[cfg(feature = "trace_greedy_timings")]
            timings,
        );
    }
}

#[inline(never)]
fn generate_greedy_faces_for_slice(
    mesh_data: &mut MeshData,
    slice_data: &SliceData,
    slice: f32,
    faces_total: usize,
    faces: &mut [u64; MAX_VOXELS_PER_AXIS],
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("generate_greedy_faces_for_slice");

    let (v_ids, ijk_ids, normal_id) = match (slice_data.plane, slice_data.dir) {
        (Plane::YZ, Dir::Pos) => (VERTS_YZ_POS, IJK_YZ, NORMAL_YZ_POS),
        (Plane::YZ, Dir::Neg) => (VERTS_YZ_NEG, IJK_YZ, NORMAL_YZ_NEG),
        (Plane::XZ, Dir::Pos) => (VERTS_XZ_POS, IJK_XZ, NORMAL_XZ_POS),
        (Plane::XZ, Dir::Neg) => (VERTS_XZ_NEG, IJK_XZ, NORMAL_XZ_NEG),
        (Plane::XY, Dir::Pos) => (VERTS_XY_POS, IJK_XY, NORMAL_XY_POS),
        (Plane::XY, Dir::Neg) => (VERTS_XY_NEG, IJK_XY, NORMAL_XY_NEG),
    };
    let normal = &CUBE_NORMALS[normal_id];
    let mut faces_left = faces_total;

    'main: for start_row in slice_data.min_row..slice_data.max_row {
        let mut available = faces[start_row];
        if available == 0 {
            continue;
        }
        faces[start_row] = 0;

        while available != 0 {
            let start_col = available.trailing_zeros() as usize;
            let width_mask = find_contiguous_bits(available, start_col);
            let width = width_mask.count_ones() as usize;

            let mut height = 1;

            for row in start_row + 1..slice_data.max_row {
                if (faces[row] & width_mask) == width_mask {
                    height += 1;
                    faces[row] &= !width_mask;
                } else {
                    break;
                }
            }

            let ijk_scale = [
                slice_data.voxel_size * width as f32,
                slice_data.voxel_size * height as f32,
                slice_data.voxel_size,
            ];
            let ijk_offset = [
                slice_data.voxel_size * start_col as f32,
                slice_data.voxel_size * start_row as f32,
                slice_data.voxel_size * slice,
            ];

            let scale = Vec3::new(
                ijk_scale[ijk_ids[0]],
                ijk_scale[ijk_ids[1]],
                ijk_scale[ijk_ids[2]],
            );
            let offset = Vec3::new(
                ijk_offset[ijk_ids[0]],
                ijk_offset[ijk_ids[1]],
                ijk_offset[ijk_ids[2]],
            );

            let v0 = CUBE_VERTS[v_ids[0]] * scale + offset + slice_data.global_offset;
            let v1 = CUBE_VERTS[v_ids[1]] * scale + offset + slice_data.global_offset;
            let v2 = CUBE_VERTS[v_ids[2]] * scale + offset + slice_data.global_offset;
            let v3 = CUBE_VERTS[v_ids[3]] * scale + offset + slice_data.global_offset;

            add_quad(mesh_data, [v0, v1, v2, v3], normal);

            available &= !width_mask;
            faces_left -= width * height;

            if faces_left == 0 {
                break 'main;
            }
        }
    }

    debug_assert!(faces.iter().all(|&row| row == 0));
}

#[inline(always)]
pub fn add_quad(mesh_data: &mut MeshData, quad: [Vec3; 4], normal: &Vec3) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("add_quad");

    let index = mesh_data.vertices.len() as u32;

    mesh_data.vertices.extend(quad);
    mesh_data.normals.extend([normal, normal, normal, normal]);
    mesh_data
        .indices
        .extend([index + 2, index + 1, index, index + 3, index, index + 1]);
}

#[inline(always)]
const fn find_contiguous_bits(mask: u64, start: usize) -> u64 {
    // if the mask is all ones, return it as is
    if mask == u64::MAX {
        return !0u64 << start;
    }

    // find all bits from start to the first gap
    let shifted = mask >> start;
    let inverted = !shifted;
    let first_zero = inverted.trailing_zeros() as u64;

    // mask of bits from start to start+width
    ((1u64 << first_zero) - 1) << start
}

pub fn generate_greedy_mesh_arrays_stride<
    T: VoxelTrait,
    C: VoxOpsChunkLocalContainer<T> + VoxOpsConfig + VoxOpsChunkConfig,
>(
    container: &C,
    store: &VoxInterner<T>,
    lod: Lod,
    mesh_data: &mut MeshData,
) {
    let mut offset = Vec3::new(0.0, 0.0, 0.0);

    let chunk_size = container.chunk_size();
    let voxels_per_axis = container.voxels_per_axis(lod);
    let max_depth = container.max_depth(lod);
    let voxel_size = container.voxel_size(lod);

    let mesh_max_depth = MaxDepth::new(6);

    let stride = (64 / voxels_per_axis) as i32;

    let chunks_size = container.chunk_dimensions().as_ivec3();

    for y in (0..chunks_size.y).step_by(stride as usize) {
        for z in (0..chunks_size.z).step_by(stride as usize) {
            for x in (0..chunks_size.x).step_by(stride as usize) {
                let chunk_pos = IVec3::new(x, y, z);

                offset.x = chunk_pos.x as f32 * chunk_size;
                offset.y = chunk_pos.y as f32 * chunk_size;
                offset.z = chunk_pos.z as f32 * chunk_size;

                let mut builder = OccupancyDataBuilder::default();

                #[cfg(feature = "trace_greedy_timings")]
                let mut timings = GreedyTimings::default();

                let mut got_something = false;

                let temp_y = y - 1;
                if temp_y >= 0 {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new((x + j) as u32, temp_y as u32, (z + i) as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::XZNeg,
                                UVec2::new(j as u32 * voxels_per_axis, i as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                let temp_y = y + stride;
                if temp_y < chunks_size.y {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new((x + j) as u32, temp_y as u32, (z + i) as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::XZPos,
                                UVec2::new(j as u32 * voxels_per_axis, i as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                let temp_x = x - 1;
                if temp_x >= 0 {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new(temp_x as u32, (y + j) as u32, (z + i) as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::YZNeg,
                                UVec2::new(i as u32 * voxels_per_axis, j as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                let temp_x = x + stride;
                if temp_x < chunks_size.x {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new(temp_x as u32, (y + j) as u32, (z + i) as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::YZPos,
                                UVec2::new(i as u32 * voxels_per_axis, j as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                let temp_z = z - 1;
                if temp_z >= 0 {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new((x + j) as u32, (y + i) as u32, temp_z as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::XYNeg,
                                UVec2::new(j as u32 * voxels_per_axis, i as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                let temp_z = z + stride;
                if temp_z < chunks_size.z {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new((x + j) as u32, (y + i) as u32, temp_z as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            generate_external_occupancy_mask(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                ExternalPlane::XYPos,
                                UVec2::new(j as u32 * voxels_per_axis, i as u32 * voxels_per_axis),
                            );
                        }
                    }
                }

                for k in 0..stride {
                    for i in 0..stride {
                        for j in 0..stride {
                            let local_position =
                                UVec3::new((x + j) as u32, (y + k) as u32, (z + i) as u32);
                            let chunk = if let Some(chunk) = container.local_chunk(local_position) {
                                chunk
                            } else {
                                continue;
                            };

                            if chunk.is_empty() {
                                continue;
                            }

                            got_something = true;

                            generate_occupancy_masks(
                                store,
                                &mut builder,
                                &chunk.get_root_id(),
                                max_depth,
                                UVec3::new(
                                    j as u32 * voxels_per_axis,
                                    k as u32 * voxels_per_axis,
                                    i as u32 * voxels_per_axis,
                                ),
                                #[cfg(feature = "trace_greedy_timings")]
                                &mut timings,
                            );
                        }
                    }
                }

                if !got_something {
                    continue;
                }

                let occupancy_data = builder.build();

                generate_greedy_mesh_arrays(
                    &occupancy_data,
                    mesh_data,
                    mesh_max_depth,
                    offset,
                    voxel_size,
                    #[cfg(feature = "trace_greedy_timings")]
                    &mut timings,
                );
            }
        }
    }
}

// debug version, to be removed later
pub fn chunk_generate_greedy_mesh_arrays_ext<T: VoxelTrait>(
    chunk: &VoxChunk<T>,
    interner: &VoxInterner<T>,
    mesh_data: &mut MeshData,
    offset: Vec3,
    lod: Lod,
    clear_external_planes: [bool; 6],
    #[cfg(feature = "trace_greedy_timings")] timings: &mut GreedyTimings,
) {
    #[cfg(feature = "tracy")]
    let _span = tracy_client::span!("chunk_generate_greedy_mesh_arrays_ext");

    let voxel_size = chunk.voxel_size(lod);

    #[cfg(feature = "trace_greedy_timings")]
    let timing_builder_default = Instant::now();

    let mut builder = OccupancyDataBuilder::default();

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.builder_default = timing_builder_default.elapsed();
    }

    const EXTERNAL_PLANES: [ExternalPlane; 6] = [
        ExternalPlane::YZPos,
        ExternalPlane::YZNeg,
        ExternalPlane::XZPos,
        ExternalPlane::XZNeg,
        ExternalPlane::XYPos,
        ExternalPlane::XYNeg,
    ];

    #[cfg(feature = "trace_greedy_timings")]
    let timing_filling_external = Instant::now();

    for external_plane in EXTERNAL_PLANES {
        if clear_external_planes[external_plane as usize] {
            builder.fill_external_side(external_plane);
        }
    }

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.filling_external = timing_filling_external.elapsed();
    }

    let max_depth = chunk.max_depth(lod);

    generate_occupancy_masks(
        interner,
        &mut builder,
        &chunk.get_root_id(),
        max_depth,
        UVec3::ZERO,
        #[cfg(feature = "trace_greedy_timings")]
        timings,
    );

    #[cfg(feature = "trace_greedy_timings")]
    let timing_build_occupancy_masks = Instant::now();

    let occupancy_data = builder.build();

    #[cfg(feature = "trace_greedy_timings")]
    {
        timings.build_occupancy_masks = timing_build_occupancy_masks.elapsed();
    }

    generate_greedy_mesh_arrays(
        &occupancy_data,
        mesh_data,
        max_depth,
        offset,
        voxel_size,
        #[cfg(feature = "trace_greedy_timings")]
        timings,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        spatial::{VoxOpsBatch, VoxOpsBulkWrite, VoxOpsMesh, VoxOpsRead, VoxOpsWrite},
        utils::shapes::{
            generate_checkerboard_batch, generate_corners_batch, generate_diagonal_batch,
            generate_hollow_cube_batch, generate_perlin_3d_batch, generate_sparse_fill_batch,
            generate_sphere_batch, generate_terrain_batch, generate_terrain_batch_3_mats,
        },
    };

    fn naive_transpose_64(src: &[u64; MAX_VOXELS_PER_AXIS]) -> [u64; MAX_VOXELS_PER_AXIS] {
        let mut dst = [0u64; MAX_VOXELS_PER_AXIS];
        for s in 0..MAX_VOXELS_PER_AXIS {
            let mut acc = 0u64;
            for c in 0..MAX_VOXELS_PER_AXIS {
                if ((src[c] >> s) & 1) != 0 {
                    acc |= 1u64 << c;
                }
            }
            dst[s] = acc;
        }
        dst
    }

    fn reference_greedy_mesh_arrays(
        occupancy_data: &OccupancyData,
        mesh_data: &mut MeshData,
        max_depth: MaxDepth,
        offset: Vec3,
        voxel_size: f32,
    ) {
        if occupancy_data.external.iter().all(|&mask| mask == u64::MAX) {
            return;
        }

        let materials_len = occupancy_data.materials.len();
        let max_voxels_per_axis = 1usize << max_depth.as_usize();
        let max_voxels_per_axis_min_one = max_voxels_per_axis - 1;

        let mut global_face_masks_pos = [0u64; PLANE_SIZE];
        let mut global_face_masks_neg = [0u64; PLANE_SIZE];
        let mut material_face_masks_pos = [0u64; PLANE_SIZE];
        let mut material_face_masks_neg = [0u64; PLANE_SIZE];

        for plane_data in &PLANES {
            let external_pos_start = plane_data.pos as usize * MAX_VOXELS_PER_AXIS;
            let external_pos = &occupancy_data.external
                [external_pos_start..external_pos_start + MAX_VOXELS_PER_AXIS];
            let external_neg_start = plane_data.neg as usize * MAX_VOXELS_PER_AXIS;
            let external_neg = &occupancy_data.external
                [external_neg_start..external_neg_start + MAX_VOXELS_PER_AXIS];

            let active_rows = &occupancy_data.global_active[plane_data.global_active_idx];
            let active_cols = &occupancy_data.global_active[plane_data.global_active_idx + 1];

            for row in active_rows.min..active_rows.max {
                if ((active_rows.active >> row) & 1) == 0 {
                    continue;
                }
                let base_idx = row * MAX_VOXELS_PER_AXIS;
                for col in active_cols.min..active_cols.max {
                    if ((active_cols.active >> col) & 1) == 0 {
                        continue;
                    }
                    let idx = base_idx + col;
                    let mask = occupancy_data.global[plane_data.offset + idx];
                    let mut g_pos = !(mask >> 1) & mask;
                    let mut g_neg = !(mask << 1) & mask;
                    g_pos &= !(((external_pos[row] >> col) & 1) << max_voxels_per_axis_min_one);
                    g_neg &= !((external_neg[row] >> col) & 1);
                    global_face_masks_pos[idx] = g_pos;
                    global_face_masks_neg[idx] = g_neg;
                }
            }

            for material_idx in 0..materials_len {
                let occ_mat = &occupancy_data.per_material[material_idx];
                let mut active_row_pos = 0u64;
                let mut active_col_pos = 0u64;
                let mut active_depth_pos = 0u64;
                let mut count_pos = 0usize;

                let mut active_row_neg = 0u64;
                let mut active_col_neg = 0u64;
                let mut active_depth_neg = 0u64;
                let mut count_neg = 0usize;

                for row in active_rows.min..active_rows.max {
                    let base_idx = row * MAX_VOXELS_PER_AXIS;
                    for col in active_cols.min..active_cols.max {
                        let idx = base_idx + col;
                        let mask = occ_mat[plane_data.offset + idx];

                        let m_pos = mask & global_face_masks_pos[idx];
                        active_depth_pos |= m_pos;
                        material_face_masks_pos[idx] = m_pos;
                        count_pos += m_pos.count_ones() as usize;
                        let pa = (m_pos != 0) as u64;
                        active_row_pos |= pa << row;
                        active_col_pos |= pa << col;

                        let m_neg = mask & global_face_masks_neg[idx];
                        active_depth_neg |= m_neg;
                        material_face_masks_neg[idx] = m_neg;
                        count_neg += m_neg.count_ones() as usize;
                        let na = (m_neg != 0) as u64;
                        active_row_neg |= na << row;
                        active_col_neg |= na << col;
                    }
                }

                for (dir, masks, total, a_row, a_col, a_depth) in [
                    (
                        Dir::Pos,
                        &material_face_masks_pos,
                        count_pos,
                        AxisOccupancy::new(active_row_pos),
                        AxisOccupancy::new(active_col_pos),
                        AxisOccupancy::new(active_depth_pos),
                    ),
                    (
                        Dir::Neg,
                        &material_face_masks_neg,
                        count_neg,
                        AxisOccupancy::new(active_row_neg),
                        AxisOccupancy::new(active_col_neg),
                        AxisOccupancy::new(active_depth_neg),
                    ),
                ] {
                    if total == 0 {
                        continue;
                    }
                    let mut faces_left = total;
                    let slice_data = SliceData {
                        global_offset: offset,
                        voxel_size,
                        min_row: a_row.min,
                        max_row: a_row.max,
                        plane: plane_data.plane,
                        dir,
                    };
                    for slice in a_depth.min..a_depth.max {
                        if ((a_depth.active >> slice) & 1) == 0 {
                            continue;
                        }
                        let cur_left = faces_left;
                        let mut faces = [0u64; MAX_VOXELS_PER_AXIS];
                        for row in a_row.min..a_row.max {
                            if ((a_row.active >> row) & 1) == 0 {
                                continue;
                            }
                            let base_idx = row * MAX_VOXELS_PER_AXIS;
                            for col in a_col.min..a_col.max {
                                if ((a_col.active >> col) & 1) == 0 {
                                    continue;
                                }
                                if ((masks[base_idx + col] >> slice) & 1) != 0 {
                                    faces[row] |= 1u64 << col;
                                    faces_left -= 1;
                                }
                            }
                        }
                        let faces_total = cur_left - faces_left;
                        generate_greedy_faces_for_slice(
                            mesh_data,
                            &slice_data,
                            slice as f32,
                            faces_total,
                            &mut faces,
                        );
                        if faces_left == 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    fn assert_mesh_bit_eq(a: &MeshData, b: &MeshData) {
        assert_eq!(a.vertices.len(), b.vertices.len());
        assert_eq!(a.normals.len(), b.normals.len());
        assert_eq!(a.indices, b.indices);
        for (va, vb) in a.vertices.iter().zip(b.vertices.iter()) {
            assert_eq!(va.x.to_bits(), vb.x.to_bits());
            assert_eq!(va.y.to_bits(), vb.y.to_bits());
            assert_eq!(va.z.to_bits(), vb.z.to_bits());
        }
        for (na, nb) in a.normals.iter().zip(b.normals.iter()) {
            assert_eq!(na.x.to_bits(), nb.x.to_bits());
            assert_eq!(na.y.to_bits(), nb.y.to_bits());
            assert_eq!(na.z.to_bits(), nb.z.to_bits());
        }
    }

    fn assert_independent_exposed_face_area(
        chunk: &VoxChunk<i32>,
        interner: &VoxInterner<i32>,
        mesh: &MeshData,
        external_mask: [bool; 6],
    ) {
        let lod = Lod::new(0);
        let n = chunk.voxels_per_axis(lod) as i32;
        let voxel_size = chunk.voxel_size(lod) as f64;
        let mut grid = vec![0i32; (n * n * n) as usize];
        for y in 0..n {
            for z in 0..n {
                for x in 0..n {
                    if let Some(v) = chunk.get(interner, IVec3::new(x, y, z)) {
                        grid[((y * n + z) * n + x) as usize] = v;
                    }
                }
            }
        }
        let occ = |x: i32, y: i32, z: i32| -> bool {
            if x < 0 {
                return external_mask[ExternalPlane::YZNeg as usize];
            }
            if x >= n {
                return external_mask[ExternalPlane::YZPos as usize];
            }
            if y < 0 {
                return external_mask[ExternalPlane::XZNeg as usize];
            }
            if y >= n {
                return external_mask[ExternalPlane::XZPos as usize];
            }
            if z < 0 {
                return external_mask[ExternalPlane::XYNeg as usize];
            }
            if z >= n {
                return external_mask[ExternalPlane::XYPos as usize];
            }
            grid[((y * n + z) * n + x) as usize] != 0
        };
        let dirs = [
            (0, 1, 0),
            (1, 0, 0),
            (0, -1, 0),
            (-1, 0, 0),
            (0, 0, -1),
            (0, 0, 1),
        ];
        let mut expected = [0u64; 6];
        for y in 0..n {
            for z in 0..n {
                for x in 0..n {
                    if grid[((y * n + z) * n + x) as usize] != 0 {
                        for (d, (dx, dy, dz)) in dirs.iter().enumerate() {
                            if !occ(x + dx, y + dy, z + dz) {
                                expected[d] += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(mesh.vertices.len() % 4, 0);
        assert_eq!(mesh.normals.len(), mesh.vertices.len());
        assert_eq!(mesh.indices.len(), (mesh.vertices.len() / 4) * 6);
        let inv_cell_area = 1.0 / (voxel_size * voxel_size);
        let mut got = [0u64; 6];
        for q in 0..(mesh.vertices.len() / 4) {
            let base = q * 4;
            let v0 = mesh.vertices[base];
            let v1 = mesh.vertices[base + 1];
            let v2 = mesh.vertices[base + 2];
            let v3 = mesh.vertices[base + 3];
            let normal = mesh.normals[base];
            let d = CUBE_NORMALS.iter().position(|&cn| cn == normal).unwrap();
            let t1 = (v2 - v0).cross(v1 - v0).length() as f64 * 0.5;
            let t2 = (v3 - v0).cross(v1 - v0).length() as f64 * 0.5;
            got[d] += ((t1 + t2) * inv_cell_area).round() as u64;
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn test_transpose_bit_matrix_64_matches_naive() {
        let mut cases: Vec<[u64; 64]> = vec![
            [0u64; 64],
            [u64::MAX; 64],
            std::array::from_fn(|i| 1u64 << i),
            std::array::from_fn(|i| 1u64 << (63 - i)),
            std::array::from_fn(|i| {
                if i & 1 == 0 {
                    0x5555_5555_5555_5555
                } else {
                    0xAAAA_AAAA_AAAA_AAAA
                }
            }),
        ];

        // Single-bit patterns hitting every bit position across all 6 stages
        for bit in 0..64 {
            let mut single = [0u64; 64];
            single[bit] = 1u64 << ((bit * 7 + 3) & 63);
            cases.push(single);
        }

        // Deterministic PRNG patterns
        let mut state = 0x2027_0102_DEAD_BEEFu64;
        for _ in 0..64 {
            let arr = std::array::from_fn(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            });
            cases.push(arr);
        }

        for src in cases {
            let expected = naive_transpose_64(&src);
            let mut actual = src;
            transpose_bit_matrix_64(&mut actual);
            assert_eq!(actual, expected);
            // Involution check: transposing twice recovers original
            transpose_bit_matrix_64(&mut actual);
            assert_eq!(actual, src);
        }
    }

    #[test]
    fn test_greedy_mesh_shapes_parity_and_area() {
        let depths = [MaxDepth::new(4), MaxDepth::new(5)];
        for max_depth in depths {
            let size = 1u32 << max_depth.as_usize();
            let voxel_size = 1.28 / size as f32;

            type ShapeInit = Box<dyn Fn(&mut VoxChunk<i32>, &mut VoxInterner<i32>)>;
            let builders: Vec<(&str, ShapeInit)> = vec![
                ("empty", Box::new(|_, _| {})),
                ("uniform", Box::new(|c, i| c.fill(i, 1))),
                (
                    "corners_min",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_corners_batch(
                            &mut b,
                            [true, false, false, false, false, false, false, false],
                            false,
                        );
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "corners_all_unique",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_corners_batch(&mut b, [true; 8], true);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "checkerboard",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_checkerboard_batch(&mut b);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "sparse_fill",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_sparse_fill_batch(&mut b);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "hollow_cube",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_hollow_cube_batch(&mut b);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "diagonal",
                    Box::new(|c, i| {
                        let mut b = c.create_batch();
                        generate_diagonal_batch(&mut b);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "sphere",
                    Box::new(move |c, i| {
                        let mut b = c.create_batch();
                        let h = (size / 2) as i32;
                        generate_sphere_batch(&mut b, IVec3::new(h, h, h), h, 1);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "terrain_surface",
                    Box::new(move |c, i| {
                        let mut b = c.create_batch();
                        generate_terrain_batch(&mut b, voxel_size, 26.0, Vec3::ZERO, true);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "terrain_3_mats",
                    Box::new(move |c, i| {
                        let mut b = c.create_batch();
                        generate_terrain_batch_3_mats(&mut b, voxel_size, 26.0, Vec3::ZERO, false);
                        c.apply_batch(i, &b);
                    }),
                ),
                (
                    "perlin3d",
                    Box::new(move |c, i| {
                        let mut b = c.create_batch();
                        generate_perlin_3d_batch(&mut b, voxel_size, 183.0, Vec3::ZERO, 0.51);
                        c.apply_batch(i, &b);
                    }),
                ),
            ];

            for (_name, init) in builders {
                let mut chunk = VoxChunk::with_position(1.28, max_depth, 0, 0, 0);
                let mut interner = VoxInterner::<i32>::with_memory_budget(4 * 1024 * 1024);
                init(&mut chunk, &mut interner);

                #[cfg(feature = "trace_greedy_timings")]
                let mut timings = GreedyTimings::default();
                let mut builder = OccupancyDataBuilder::default();
                generate_occupancy_masks(
                    &interner,
                    &mut builder,
                    &chunk.get_root_id(),
                    max_depth,
                    UVec3::ZERO,
                    #[cfg(feature = "trace_greedy_timings")]
                    &mut timings,
                );
                let occ = builder.build();

                let mut got = MeshData::default();
                let mut expected = MeshData::default();
                chunk.generate_greedy_mesh_arrays(&interner, &mut got, Vec3::ZERO, Lod::new(0));
                reference_greedy_mesh_arrays(
                    &occ,
                    &mut expected,
                    max_depth,
                    Vec3::ZERO,
                    voxel_size,
                );

                assert_mesh_bit_eq(&got, &expected);
                assert_independent_exposed_face_area(&chunk, &interner, &got, [false; 6]);
            }
        }
    }

    #[test]
    fn test_greedy_mesh_mixed_single_and_transpose_threshold_rows() {
        // Construct rows that combine single-face columns with 11 (below threshold)
        // and 12 (at/above threshold) multi-face columns, across both 1-material
        // and 2-material chunks, so both sparse scatter and 64x64 transpose paths
        // and their disjoint OR merge are exercised.
        let max_depth = MaxDepth::new(5); // 32^3
        for two_materials in [false, true] {
            for multi_cols in [
                ROW_TRANSPOSE_MULTI_COLS_THRESHOLD as i32 - 1,
                ROW_TRANSPOSE_MULTI_COLS_THRESHOLD as i32,
                ROW_TRANSPOSE_MULTI_COLS_THRESHOLD as i32 + 4,
            ] {
                let mut chunk = VoxChunk::with_position(1.28, max_depth, 0, 0, 0);
                let mut interner = VoxInterner::<i32>::with_memory_budget(4 * 1024 * 1024);
                let mut batch = chunk.create_batch();

                // Single-face columns at z = 0..4 (solid run -> 1 pos face, 1 neg face)
                for z in 0..4 {
                    for x in 2..10 {
                        batch.just_set(IVec3::new(x, 3, z), 1);
                    }
                }
                // Multi-face columns at z = 4..4+multi_cols (alternating x -> multiple faces)
                for z in 4..(4 + multi_cols) {
                    for x in (0..24).step_by(2) {
                        let mat = if two_materials && ((x + z) % 4 == 0) {
                            2
                        } else {
                            1
                        };
                        batch.just_set(IVec3::new(x, 3, z), mat);
                    }
                }
                chunk.apply_batch(&mut interner, &batch);

                #[cfg(feature = "trace_greedy_timings")]
                let mut timings = GreedyTimings::default();
                let mut builder = OccupancyDataBuilder::default();
                generate_occupancy_masks(
                    &interner,
                    &mut builder,
                    &chunk.get_root_id(),
                    max_depth,
                    UVec3::ZERO,
                    #[cfg(feature = "trace_greedy_timings")]
                    &mut timings,
                );
                let occ = builder.build();

                let mut got = MeshData::default();
                let mut expected = MeshData::default();
                let voxel_size = chunk.voxel_size(Lod::new(0));
                generate_greedy_mesh_arrays(
                    &occ,
                    &mut got,
                    max_depth,
                    Vec3::ZERO,
                    voxel_size,
                    #[cfg(feature = "trace_greedy_timings")]
                    &mut timings,
                );
                reference_greedy_mesh_arrays(
                    &occ,
                    &mut expected,
                    max_depth,
                    Vec3::ZERO,
                    voxel_size,
                );

                assert_mesh_bit_eq(&got, &expected);
                assert_independent_exposed_face_area(&chunk, &interner, &got, [false; 6]);
            }
        }
    }

    #[test]
    fn test_greedy_mesh_uniform_64_and_external_culling() {
        let max_depth = MaxDepth::new(6);
        let mut chunk = VoxChunk::with_position(1.28, max_depth, 0, 0, 0);
        let mut interner = VoxInterner::<i32>::with_memory_budget(4 * 1024 * 1024);
        chunk.fill(&mut interner, 1);

        // Full 64^3 uniform chunk hits side == MAX_VOXELS_PER_AXIS fast path
        let mut mesh_open = MeshData::default();
        chunk.generate_greedy_mesh_arrays(&interner, &mut mesh_open, Vec3::ZERO, Lod::new(0));
        assert_eq!(mesh_open.vertices.len(), 24);
        assert_eq!(mesh_open.indices.len(), 36);

        // Partial external culling removes 3 of the 6 faces
        #[cfg(feature = "trace_greedy_timings")]
        let mut timings = GreedyTimings::default();
        let mut mesh_partial = MeshData::default();
        let ext = [true, false, true, false, true, false];
        chunk_generate_greedy_mesh_arrays_ext(
            &chunk,
            &interner,
            &mut mesh_partial,
            Vec3::ZERO,
            Lod::new(0),
            ext,
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        assert_eq!(mesh_partial.vertices.len(), 12);
        assert_eq!(mesh_partial.indices.len(), 18);

        // Fully enclosed chunk produces 0 geometry
        let mut mesh_enclosed = MeshData::default();
        chunk_generate_greedy_mesh_arrays_ext(
            &chunk,
            &interner,
            &mut mesh_enclosed,
            Vec3::ZERO,
            Lod::new(0),
            [true; 6],
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        assert!(mesh_enclosed.vertices.is_empty());
        assert!(mesh_enclosed.indices.is_empty());
    }

    #[test]
    fn test_generate_occupancy_masks_multi_offset_and_custom_single_material() {
        // Verify repeated generate_occupancy_masks calls into one builder accumulate cleanly
        let depth = MaxDepth::new(4); // 16^3 sub-chunks
        let mut interner = VoxInterner::<i32>::with_memory_budget(4 * 1024 * 1024);
        let mut c1 = VoxChunk::with_position(1.28, depth, 0, 0, 0);
        let mut c2 = VoxChunk::with_position(1.28, depth, 1, 0, 0);
        c1.set(&mut interner, IVec3::new(15, 0, 0), 1);
        c1.set(&mut interner, IVec3::new(14, 0, 0), 2);
        c2.set(&mut interner, IVec3::new(0, 0, 0), 1);

        #[cfg(feature = "trace_greedy_timings")]
        let mut timings = GreedyTimings::default();
        let mut builder = OccupancyDataBuilder::default();
        generate_occupancy_masks(
            &interner,
            &mut builder,
            &c1.get_root_id(),
            depth,
            UVec3::ZERO,
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        generate_occupancy_masks(
            &interner,
            &mut builder,
            &c2.get_root_id(),
            depth,
            UVec3::new(16, 0, 0),
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        let occ = builder.build();
        assert_eq!(occ.materials, vec![(1, 2), (2, 1)]);

        let mut got = MeshData::default();
        let mut expected = MeshData::default();
        generate_greedy_mesh_arrays(
            &occ,
            &mut got,
            MaxDepth::new(6),
            Vec3::ZERO,
            0.02,
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        reference_greedy_mesh_arrays(&occ, &mut expected, MaxDepth::new(6), Vec3::ZERO, 0.02);
        assert_mesh_bit_eq(&got, &expected);
        // Material 1 (x=15..=16) merges into 5 greedy quads (+X, +Y, -Y, +Z, -Z) and
        // material 2 (x=14) emits 5 quads (-X, +Y, -Y, +Z, -Z): 10 quads = 40 vertices.
        assert_eq!(got.vertices.len(), 40);

        // Verify single-material fast path still masks against global when per_material[0] != global
        let mut custom = OccupancyDataBuilder::default();
        custom.global[PLANE_YZ_OFFSET] = 0b11; // voxels at x=0 and x=1
        custom.global_active[0] = 1;
        custom.global_active[1] = 1;
        let mut mat_masks = vec![0u64; PLANE_SIZE_ALL_AXES];
        mat_masks[PLANE_YZ_OFFSET] = 0b01; // only x=0 belongs to material 1
        custom.per_material.insert(1, mat_masks);
        custom.materials.insert(1, 1);
        let custom_occ = custom.build();

        let mut got_custom = MeshData::default();
        let mut exp_custom = MeshData::default();
        generate_greedy_mesh_arrays(
            &custom_occ,
            &mut got_custom,
            MaxDepth::new(6),
            Vec3::ZERO,
            0.02,
            #[cfg(feature = "trace_greedy_timings")]
            &mut timings,
        );
        reference_greedy_mesh_arrays(
            &custom_occ,
            &mut exp_custom,
            MaxDepth::new(6),
            Vec3::ZERO,
            0.02,
        );
        assert_mesh_bit_eq(&got_custom, &exp_custom);
        assert_eq!(got_custom.vertices.len(), 4); // only -X face at x=0 (the +X face is occluded by x=1 in global)
    }
}
