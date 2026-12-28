#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include <openvdb/openvdb.h>

namespace manifold {

/// Result of an exact closest-point / signed-distance query against a triangle mesh BVH.
struct ExactSdfHit {
    /// Exact Euclidean signed distance (mm): < 0 inside, 0 on surface, > 0 outside.
    float signedDist = 0.0f;
    std::array<float, 3> closestPoint{0.0f, 0.0f, 0.0f};
    /// Unit outward surface normal (analytical SDF gradient away from surface, pseudonormal on surface).
    std::array<float, 3> outwardNormal{0.0f, 0.0f, 1.0f};
    /// Index into the welded triangle array (for exact attribute lookups).
    std::uint32_t triIdx = 0;
    bool valid = false;
};

/// Persistent, thread-safe, exact triangle-mesh BVH signed-distance engine using
/// Bærentzen & Aanæs angle-weighted vertex/edge/face pseudonormals (with multi-ray
/// odd-even raycast fallback for non-manifold or grazing queries).
class ExactMeshSdf {
public:
    static std::shared_ptr<ExactMeshSdf> build(
        const std::vector<openvdb::Vec3s>& points,
        const std::vector<openvdb::Vec3I>& triangles,
        const std::vector<std::uint8_t>& triFilamentSlots,
        const std::vector<std::uint32_t>& triColorsRgba,
        const std::vector<std::uint32_t>& sourceTriIndices);

    /// Exact signed distance + closest point + outward normal + triangle index.
    ExactSdfHit query(float px, float py, float pz) const;

    /// Fast wrapper returning only the exact signed distance (mm).
    float signedDistance(float px, float py, float pz) const;

    /// Closest intersection parameter t in [0, 1] along segment a -> b.
    bool intersectSegment(
        const std::array<float, 3>& a,
        const std::array<float, 3>& b,
        float& outT,
        std::uint32_t* outTriIdx = nullptr) const;

    /// Collects all distinct intersection parameters t in (1e-5, 1 - 1e-5) along segment a -> b,
    /// sorted ascending and deduplicated within 1e-5.
    void findAllSegmentHits(
        const std::array<float, 3>& a,
        const std::array<float, 3>& b,
        std::vector<float>& outSortedTs) const;

    bool empty() const noexcept { return !geom_ || geom_->nodes.empty(); }
    bool isWatertightManifold() const noexcept { return geom_ && geom_->isWatertightManifold; }
    bool hasMultiFilament() const noexcept { return hasMultiFilament_; }
    bool hasSurfaceColors() const noexcept { return hasSurfaceColors_; }
    std::uint8_t minFilamentSlot() const noexcept { return minFilamentSlot_; }
    std::uint8_t maxFilamentSlot() const noexcept { return maxFilamentSlot_; }
    std::size_t triangleCount() const noexcept { return geom_ ? geom_->triangles.size() : 0; }

    const std::array<float, 3>& boundsMin() const noexcept { return geom_->boundsMin; }
    const std::array<float, 3>& boundsMax() const noexcept { return geom_->boundsMax; }

    std::uint8_t filamentSlotForTriangle(std::uint32_t triIdx) const noexcept;
    std::uint32_t colorRgbaForTriangle(std::uint32_t triIdx) const noexcept;
    std::uint8_t closestFilamentSlot(float px, float py, float pz) const;

    /// Returns a copy sharing the immutable BVH/topology buffers with updated filament slots.
    std::shared_ptr<ExactMeshSdf> withUpdatedFilamentSlots(
        const std::vector<std::uint8_t>& origSlots) const;

    /// Returns a copy sharing the immutable BVH/topology buffers with updated packed RGBA colors.
    std::shared_ptr<ExactMeshSdf> withUpdatedColorsRgba(
        const std::vector<std::uint32_t>& origColors) const;

private:
    struct PrecomputedTri {
        float v0[3];
        float e1[3];
        float e2[3];
        std::uint32_t triIdx;
    };

    struct BvhNode {
        float min[3];
        float max[3];
        std::uint32_t leftOrFirst;
        std::uint32_t rightOrCount; // top bit 0x80000000u set => leaf (low 31 bits = prim count)
        bool isLeaf() const noexcept { return (rightOrCount & 0x80000000u) != 0u; }
        std::uint32_t leafCount() const noexcept { return rightOrCount & 0x7FFFFFFFu; }
    };
    static_assert(sizeof(BvhNode) == 32, "BvhNode must be 32 bytes");

    struct TriPrim {
        float min[3];
        float max[3];
        float cen[3];
        std::uint32_t triIdx;
    };

    struct GeomData {
        std::vector<openvdb::Vec3s> vertices;
        std::vector<openvdb::Vec3I> triangles;
        std::vector<std::uint32_t> sourceTriIndices;
        std::vector<std::array<float, 3>> triFaceNormals;
        std::vector<std::array<float, 3>> vertexPseudoNormals;
        std::vector<std::uint8_t> vertexIsManifold;
        std::vector<std::array<std::array<float, 3>, 3>> triEdgePseudoNormals;
        std::vector<PrecomputedTri> bvhTris;
        std::vector<BvhNode> nodes;
        std::array<float, 3> boundsMin{0.0f, 0.0f, 0.0f};
        std::array<float, 3> boundsMax{0.0f, 0.0f, 0.0f};
        bool isWatertightManifold = false;
    };

    std::shared_ptr<const GeomData> geom_;
    std::vector<std::uint8_t> triFilamentSlots_;
    std::vector<std::uint32_t> triColorsRgba_;
    bool hasMultiFilament_ = false;
    bool hasSurfaceColors_ = false;
    std::uint8_t minFilamentSlot_ = 0;
    std::uint8_t maxFilamentSlot_ = 0;

    friend struct ExactMeshSdfBuilder;

    bool isPointOutsideByRaycast(double px, double py, double pz) const;
    int raycastParity(
        double ox,
        double oy,
        double oz,
        double dx,
        double dy,
        double dz,
        bool& outAmbiguous) const;
    void recomputeAttributeFlags() noexcept;
};

} // namespace manifold
