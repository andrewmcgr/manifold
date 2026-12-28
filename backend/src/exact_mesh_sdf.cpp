#include "exact_mesh_sdf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

#include <tbb/task_group.h>

namespace manifold {

namespace {

constexpr std::uint32_t kLeafFlag = 0x80000000u;
constexpr std::uint32_t kMaxLeafPrims = 4u;
constexpr std::size_t kParallelBuildThreshold = 4096u;
constexpr double kDegenerateCrossSq = 1.0e-28; // |(v1-v0) x (v2-v0)| <= 1e-14

struct UndirectedEdgeKey {
    std::uint32_t u;
    std::uint32_t v;
    bool operator==(const UndirectedEdgeKey& o) const noexcept {
        return u == o.u && v == o.v;
    }
};

struct UndirectedEdgeKeyHash {
    std::size_t operator()(const UndirectedEdgeKey& k) const noexcept {
        std::uint64_t x = (static_cast<std::uint64_t>(k.u) << 32) | static_cast<std::uint64_t>(k.v);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

struct EdgeAdjacency {
    std::uint32_t forwardCount = 0;
    std::uint32_t reverseCount = 0;
    std::uint32_t firstTri = 0;
    std::uint32_t secondTri = 0;
    std::uint8_t firstEdgeLocal = 0;
    std::uint8_t secondEdgeLocal = 0;
    std::uint8_t totalInc = 0;
};

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline Vec3d operator+(const Vec3d& a, const Vec3d& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3d operator-(const Vec3d& a, const Vec3d& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3d operator*(const Vec3d& a, double s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}
inline double dot3d(const Vec3d& a, const Vec3d& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Vec3d cross3d(const Vec3d& a, const Vec3d& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}
inline double lenSq3d(const Vec3d& a) noexcept {
    return dot3d(a, a);
}
inline double len3d(const Vec3d& a) noexcept {
    return std::sqrt(lenSq3d(a));
}
inline Vec3d normalize3d(const Vec3d& a, const Vec3d& fallback) noexcept {
    const double l = len3d(a);
    if (l > 1.0e-12) {
        const double inv = 1.0 / l;
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return fallback;
}

inline float aabbPointDistSqF(
    const float bMin[3],
    const float bMax[3],
    float px,
    float py,
    float pz) noexcept
{
    float dSq = 0.0f;
    if (px < bMin[0]) { const float d = bMin[0] - px; dSq += d * d; }
    else if (px > bMax[0]) { const float d = px - bMax[0]; dSq += d * d; }
    if (py < bMin[1]) { const float d = bMin[1] - py; dSq += d * d; }
    else if (py > bMax[1]) { const float d = py - bMax[1]; dSq += d * d; }
    if (pz < bMin[2]) { const float d = bMin[2] - pz; dSq += d * d; }
    else if (pz > bMax[2]) { const float d = pz - bMax[2]; dSq += d * d; }
    return dSq;
}

inline float boxHalfAreaF(const float bMin[3], const float bMax[3]) noexcept {
    const float ex = std::max(0.0f, bMax[0] - bMin[0]);
    const float ey = std::max(0.0f, bMax[1] - bMin[1]);
    const float ez = std::max(0.0f, bMax[2] - bMin[2]);
    return ex * ey + ey * ez + ez * ex;
}

enum class VoronoiFeature : std::uint8_t {
    V0 = 0,
    V1 = 1,
    V2 = 2,
    E01 = 3,
    E12 = 4,
    E20 = 5,
    Face = 6,
};

struct ClosestTriResult {
    Vec3d pt;
    double distSq = 0.0;
    VoronoiFeature feature = VoronoiFeature::Face;
};

/// Exact double-precision closest point on triangle (Ericson, Real-Time Collision Detection §5.1.5)
/// returning the exact Voronoi feature for Bærentzen & Aanæs pseudonormal sign selection.
inline ClosestTriResult closestPointOnTriangleWithFeature(
    const Vec3d& p,
    const Vec3d& a,
    const Vec3d& e1, // b - a
    const Vec3d& e2) noexcept // c - a
{
    const Vec3d b = a + e1;
    const Vec3d c = a + e2;

    // Vertex region outside A
    const Vec3d ap = p - a;
    const double d1 = dot3d(e1, ap);
    const double d2 = dot3d(e2, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return {a, lenSq3d(p - a), VoronoiFeature::V0};
    }

    // Vertex region outside B
    const Vec3d bp = p - b;
    const double d3 = dot3d(e1, bp);
    const double d4 = dot3d(e2, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return {b, lenSq3d(p - b), VoronoiFeature::V1};
    }

    // Edge region of AB
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double v = (denom > 0.0) ? (d1 / denom) : 0.0;
        const Vec3d q = a + e1 * v;
        if (v <= 1.0e-12) {
            return {a, lenSq3d(p - a), VoronoiFeature::V0};
        }
        if (v >= 1.0 - 1.0e-12) {
            return {b, lenSq3d(p - b), VoronoiFeature::V1};
        }
        return {q, lenSq3d(p - q), VoronoiFeature::E01};
    }

    // Vertex region outside C
    const Vec3d cp = p - c;
    const double d5 = dot3d(e1, cp);
    const double d6 = dot3d(e2, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return {c, lenSq3d(p - c), VoronoiFeature::V2};
    }

    // Edge region of AC
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double w = (denom > 0.0) ? (d2 / denom) : 0.0;
        const Vec3d q = a + e2 * w;
        if (w <= 1.0e-12) {
            return {a, lenSq3d(p - a), VoronoiFeature::V0};
        }
        if (w >= 1.0 - 1.0e-12) {
            return {c, lenSq3d(p - c), VoronoiFeature::V2};
        }
        return {q, lenSq3d(p - q), VoronoiFeature::E20};
    }

    // Edge region of BC
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double w = (denom > 0.0) ? ((d4 - d3) / denom) : 0.0;
        const Vec3d q = b + (c - b) * w;
        if (w <= 1.0e-12) {
            return {b, lenSq3d(p - b), VoronoiFeature::V1};
        }
        if (w >= 1.0 - 1.0e-12) {
            return {c, lenSq3d(p - c), VoronoiFeature::V2};
        }
        return {q, lenSq3d(p - q), VoronoiFeature::E12};
    }

    // Interior face region
    const double sum = va + vb + vc;
    if (sum <= 0.0) {
        return {a, lenSq3d(p - a), VoronoiFeature::V0};
    }
    const double invSum = 1.0 / sum;
    const double v = vb * invSum;
    const double w = vc * invSum;
    const Vec3d q = a + e1 * v + e2 * w;

    constexpr double kBaryEdgeEps = 1.0e-12;
    const double u = 1.0 - v - w;
    VoronoiFeature feat = VoronoiFeature::Face;
    if (u <= kBaryEdgeEps && v <= kBaryEdgeEps) {
        feat = VoronoiFeature::V2;
    } else if (u <= kBaryEdgeEps && w <= kBaryEdgeEps) {
        feat = VoronoiFeature::V1;
    } else if (v <= kBaryEdgeEps && w <= kBaryEdgeEps) {
        feat = VoronoiFeature::V0;
    } else if (w <= kBaryEdgeEps) {
        feat = VoronoiFeature::E01;
    } else if (u <= kBaryEdgeEps) {
        feat = VoronoiFeature::E12;
    } else if (v <= kBaryEdgeEps) {
        feat = VoronoiFeature::E20;
    }
    return {q, lenSq3d(p - q), feat};
}

inline bool nodeOverlapsSegment(
    const float bMin[3],
    const float bMax[3],
    const Vec3d& a,
    const Vec3d& d,
    double tMaxLimit) noexcept
{
    double tMin = -1.0e-5;
    double tMax = tMaxLimit + 1.0e-5;
    const double o[3] = {a.x, a.y, a.z};
    const double dir[3] = {d.x, d.y, d.z};
    for (int k = 0; k < 3; ++k) {
        const double nMin = static_cast<double>(bMin[k]) - 1.0e-5;
        const double nMax = static_cast<double>(bMax[k]) + 1.0e-5;
        const double dk = dir[k];
        if (std::abs(dk) < 1.0e-14) {
            if (o[k] < nMin || o[k] > nMax) {
                return false;
            }
            continue;
        }
        const double invD = 1.0 / dk;
        double t0 = (nMin - o[k]) * invD;
        double t1 = (nMax - o[k]) * invD;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tMin = std::max(tMin, t0);
        tMax = std::min(tMax, t1);
        if (tMin > tMax) {
            return false;
        }
    }
    return true;
}

inline bool nodeOverlapsRay(
    const float bMin[3],
    const float bMax[3],
    const Vec3d& o,
    const Vec3d& invDir) noexcept
{
    double tMin = -1.0e-6;
    double tMax = std::numeric_limits<double>::infinity();
    const double op[3] = {o.x, o.y, o.z};
    const double id[3] = {invDir.x, invDir.y, invDir.z};
    for (int k = 0; k < 3; ++k) {
        const double nMin = static_cast<double>(bMin[k]) - 1.0e-6;
        const double nMax = static_cast<double>(bMax[k]) + 1.0e-6;
        double t0 = (nMin - op[k]) * id[k];
        double t1 = (nMax - op[k]) * id[k];
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tMin = std::max(tMin, t0);
        tMax = std::min(tMax, t1);
        if (tMin > tMax) {
            return false;
        }
    }
    return true;
}

} // namespace

struct ExactMeshSdfBuilder {
    struct TempNode {
        float min[3];
        float max[3];
        std::uint32_t begin = 0;
        std::uint32_t count = 0;
        std::unique_ptr<TempNode> left;
        std::unique_ptr<TempNode> right;
    };

    static std::unique_ptr<TempNode> buildTemp(
        std::vector<ExactMeshSdf::TriPrim>& prims,
        std::uint32_t begin,
        std::uint32_t end,
        int depth)
    {
        auto node = std::make_unique<TempNode>();
        float bMin[3] = {prims[begin].min[0], prims[begin].min[1], prims[begin].min[2]};
        float bMax[3] = {prims[begin].max[0], prims[begin].max[1], prims[begin].max[2]};
        float cMin[3] = {prims[begin].cen[0], prims[begin].cen[1], prims[begin].cen[2]};
        float cMax[3] = {prims[begin].cen[0], prims[begin].cen[1], prims[begin].cen[2]};
        for (std::uint32_t i = begin + 1; i < end; ++i) {
            for (int k = 0; k < 3; ++k) {
                bMin[k] = std::min(bMin[k], prims[i].min[k]);
                bMax[k] = std::max(bMax[k], prims[i].max[k]);
                cMin[k] = std::min(cMin[k], prims[i].cen[k]);
                cMax[k] = std::max(cMax[k], prims[i].cen[k]);
            }
        }
        for (int k = 0; k < 3; ++k) {
            node->min[k] = bMin[k];
            node->max[k] = bMax[k];
        }

        const std::uint32_t n = end - begin;
        if (n <= kMaxLeafPrims) {
            node->begin = begin;
            node->count = n;
            return node;
        }

        std::uint32_t mid = begin + n / 2u;
        bool partitionedBySah = false;
        if (n > 8u) {
            constexpr int kNumBins = 8;
            struct SahBin {
                float min[3] = {
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                float max[3] = {
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest()};
                std::uint32_t count = 0;
                void grow(const float pMin[3], const float pMax[3]) noexcept {
                    for (int k = 0; k < 3; ++k) {
                        min[k] = std::min(min[k], pMin[k]);
                        max[k] = std::max(max[k], pMax[k]);
                    }
                    ++count;
                }
            };

            float bestCost = std::numeric_limits<float>::max();
            int bestAxis = -1;
            float bestSplitPos = 0.0f;

            for (int a = 0; a < 3; ++a) {
                const float extent = cMax[a] - cMin[a];
                if (extent <= 1.0e-7f) {
                    continue;
                }
                SahBin bins[kNumBins];
                const float scale = static_cast<float>(kNumBins) / extent;
                for (std::uint32_t i = begin; i < end; ++i) {
                    int b = static_cast<int>((prims[i].cen[a] - cMin[a]) * scale);
                    b = std::clamp(b, 0, kNumBins - 1);
                    bins[b].grow(prims[i].min, prims[i].max);
                }

                float leftArea[kNumBins - 1];
                std::uint32_t leftCount[kNumBins - 1];
                float lMin[3] = {
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                float lMax[3] = {
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest()};
                std::uint32_t lCnt = 0;
                for (int b = 0; b < kNumBins - 1; ++b) {
                    if (bins[b].count > 0) {
                        for (int k = 0; k < 3; ++k) {
                            lMin[k] = std::min(lMin[k], bins[b].min[k]);
                            lMax[k] = std::max(lMax[k], bins[b].max[k]);
                        }
                        lCnt += bins[b].count;
                    }
                    leftArea[b] = (lCnt > 0) ? boxHalfAreaF(lMin, lMax) : 0.0f;
                    leftCount[b] = lCnt;
                }

                float rMin[3] = {
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                float rMax[3] = {
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest()};
                std::uint32_t rCnt = 0;
                for (int b = kNumBins - 2; b >= 0; --b) {
                    if (bins[b + 1].count > 0) {
                        for (int k = 0; k < 3; ++k) {
                            rMin[k] = std::min(rMin[k], bins[b + 1].min[k]);
                            rMax[k] = std::max(rMax[k], bins[b + 1].max[k]);
                        }
                        rCnt += bins[b + 1].count;
                    }
                    if (leftCount[b] > 0 && rCnt > 0) {
                        const float cost = leftArea[b] * static_cast<float>(leftCount[b]) +
                                           boxHalfAreaF(rMin, rMax) * static_cast<float>(rCnt);
                        if (cost < bestCost) {
                            bestCost = cost;
                            bestAxis = a;
                            bestSplitPos =
                                cMin[a] + (static_cast<float>(b + 1) / static_cast<float>(kNumBins)) * extent;
                        }
                    }
                }
            }

            if (bestAxis >= 0) {
                auto it = std::partition(
                    prims.begin() + begin,
                    prims.begin() + end,
                    [bestAxis, bestSplitPos](const ExactMeshSdf::TriPrim& p) {
                        return p.cen[bestAxis] < bestSplitPos;
                    });
                const std::uint32_t splitIdx = static_cast<std::uint32_t>(it - prims.begin());
                if (splitIdx > begin && splitIdx < end) {
                    mid = splitIdx;
                    partitionedBySah = true;
                }
            }
        }

        if (!partitionedBySah) {
            int axis = 0;
            const float ex = cMax[0] - cMin[0];
            const float ey = cMax[1] - cMin[1];
            const float ez = cMax[2] - cMin[2];
            if (ey > ex && ey >= ez) {
                axis = 1;
            } else if (ez > ex && ez > ey) {
                axis = 2;
            }

            mid = begin + n / 2u;
            std::nth_element(
                prims.begin() + begin,
                prims.begin() + mid,
                prims.begin() + end,
                [axis](const ExactMeshSdf::TriPrim& lhs, const ExactMeshSdf::TriPrim& rhs) {
                    return lhs.cen[axis] < rhs.cen[axis];
                });
        }

        if (n >= kParallelBuildThreshold && depth < 5) {
            std::unique_ptr<TempNode> leftNode;
            std::unique_ptr<TempNode> rightNode;
            tbb::task_group tg;
            tg.run([&]() { leftNode = buildTemp(prims, begin, mid, depth + 1); });
            rightNode = buildTemp(prims, mid, end, depth + 1);
            tg.wait();
            node->left = std::move(leftNode);
            node->right = std::move(rightNode);
        } else {
            node->left = buildTemp(prims, begin, mid, depth + 1);
            node->right = buildTemp(prims, mid, end, depth + 1);
        }
        return node;
    }

    static std::uint32_t flattenTemp(
        const TempNode& temp,
        std::vector<ExactMeshSdf::BvhNode>& outNodes)
    {
        const std::uint32_t idx = static_cast<std::uint32_t>(outNodes.size());
        outNodes.emplace_back();
        ExactMeshSdf::BvhNode dst{};
        for (int k = 0; k < 3; ++k) {
            dst.min[k] = temp.min[k];
            dst.max[k] = temp.max[k];
        }
        if (!temp.left && !temp.right) {
            dst.leftOrFirst = temp.begin;
            dst.rightOrCount = kLeafFlag | temp.count;
            outNodes[idx] = dst;
            return idx;
        }
        const std::uint32_t leftIdx = flattenTemp(*temp.left, outNodes);
        const std::uint32_t rightIdx = flattenTemp(*temp.right, outNodes);
        dst.leftOrFirst = leftIdx;
        dst.rightOrCount = rightIdx;
        outNodes[idx] = dst;
        return idx;
    }
};

std::shared_ptr<ExactMeshSdf> ExactMeshSdf::build(
    const std::vector<openvdb::Vec3s>& points,
    const std::vector<openvdb::Vec3I>& triangles,
    const std::vector<std::uint8_t>& triFilamentSlots,
    const std::vector<std::uint32_t>& triColorsRgba,
    const std::vector<std::uint32_t>& sourceTriIndices)
{
    auto sdf = std::make_shared<ExactMeshSdf>();
    auto geom = std::make_shared<GeomData>();
    geom->vertices = points;
    geom->triangles = triangles;
    geom->sourceTriIndices = sourceTriIndices;

    const std::size_t numVerts = points.size();
    const std::size_t numTris = triangles.size();
    if (numVerts == 0 || numTris == 0) {
        sdf->geom_ = std::move(geom);
        return sdf;
    }

    geom->boundsMin = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
    };
    geom->boundsMax = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
    };
    for (const auto& p : points) {
        geom->boundsMin[0] = std::min(geom->boundsMin[0], p.x());
        geom->boundsMin[1] = std::min(geom->boundsMin[1], p.y());
        geom->boundsMin[2] = std::min(geom->boundsMin[2], p.z());
        geom->boundsMax[0] = std::max(geom->boundsMax[0], p.x());
        geom->boundsMax[1] = std::max(geom->boundsMax[1], p.y());
        geom->boundsMax[2] = std::max(geom->boundsMax[2], p.z());
    }

    geom->triFaceNormals.assign(numTris, {0.0f, 0.0f, 0.0f});
    std::vector<Vec3d> vertAccum(numVerts, {0.0, 0.0, 0.0});
    geom->triEdgePseudoNormals.assign(
        numTris,
        std::array<std::array<float, 3>, 3>{{
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f},
        }});

    std::unordered_map<UndirectedEdgeKey, EdgeAdjacency, UndirectedEdgeKeyHash> edgeMap;
    edgeMap.reserve(numTris * 2);

    std::vector<TriPrim> prims;
    prims.reserve(numTris);

    for (std::size_t t = 0; t < numTris; ++t) {
        const openvdb::Vec3I& tri = triangles[t];
        if (tri[0] >= numVerts || tri[1] >= numVerts || tri[2] >= numVerts) {
            continue;
        }
        const openvdb::Vec3s& pf0 = points[tri[0]];
        const openvdb::Vec3s& pf1 = points[tri[1]];
        const openvdb::Vec3s& pf2 = points[tri[2]];
        const Vec3d v0{pf0.x(), pf0.y(), pf0.z()};
        const Vec3d v1{pf1.x(), pf1.y(), pf1.z()};
        const Vec3d v2{pf2.x(), pf2.y(), pf2.z()};
        const Vec3d e1 = v1 - v0;
        const Vec3d e2 = v2 - v0;
        const Vec3d cVec = cross3d(e1, e2);
        const double cLenSq = lenSq3d(cVec);
        if (cLenSq <= kDegenerateCrossSq) {
            continue;
        }
        const double invCLen = 1.0 / std::sqrt(cLenSq);
        const Vec3d nFace{cVec.x * invCLen, cVec.y * invCLen, cVec.z * invCLen};
        geom->triFaceNormals[t] = {
            static_cast<float>(nFace.x),
            static_cast<float>(nFace.y),
            static_cast<float>(nFace.z),
        };

        // Angle-weighted vertex pseudonormals (Bærentzen & Aanæs 2005)
        const Vec3d e01 = v1 - v0;
        const Vec3d e02 = v2 - v0;
        const Vec3d e12 = v2 - v1;
        const double a0 = std::atan2(len3d(cross3d(e01, e02)), dot3d(e01, e02));
        const double a1 = std::atan2(len3d(cross3d(e12, e01 * -1.0)), dot3d(e12, e01 * -1.0));
        const double a2 = std::atan2(len3d(cross3d(e02 * -1.0, e12 * -1.0)), dot3d(e02 * -1.0, e12 * -1.0));
        vertAccum[tri[0]] = vertAccum[tri[0]] + nFace * a0;
        vertAccum[tri[1]] = vertAccum[tri[1]] + nFace * a1;
        vertAccum[tri[2]] = vertAccum[tri[2]] + nFace * a2;

        // Track edge adjacency for edge pseudonormals and watertightness verification
        const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> edges{{
            {tri[0], tri[1]},
            {tri[1], tri[2]},
            {tri[2], tri[0]},
        }};
        for (std::uint8_t le = 0; le < 3; ++le) {
            const std::uint32_t a = edges[le].first;
            const std::uint32_t b = edges[le].second;
            const UndirectedEdgeKey key{std::min(a, b), std::max(a, b)};
            auto& adj = edgeMap[key];
            if (a < b) {
                ++adj.forwardCount;
            } else {
                ++adj.reverseCount;
            }
            if (adj.totalInc == 0) {
                adj.firstTri = static_cast<std::uint32_t>(t);
                adj.firstEdgeLocal = le;
            } else if (adj.totalInc == 1) {
                adj.secondTri = static_cast<std::uint32_t>(t);
                adj.secondEdgeLocal = le;
            }
            if (adj.totalInc < 255) {
                ++adj.totalInc;
            }
        }

        TriPrim prim{};
        for (int k = 0; k < 3; ++k) {
            const float lo = std::min({pf0[k], pf1[k], pf2[k]});
            const float hi = std::max({pf0[k], pf1[k], pf2[k]});
            prim.min[k] = lo;
            prim.max[k] = hi;
            prim.cen[k] = 0.5f * (lo + hi);
        }
        prim.triIdx = static_cast<std::uint32_t>(t);
        prims.push_back(prim);
    }

    geom->vertexPseudoNormals.assign(numVerts, {0.0f, 0.0f, 0.0f});
    for (std::size_t v = 0; v < numVerts; ++v) {
        const Vec3d nv = normalize3d(vertAccum[v], {0.0, 0.0, 0.0});
        geom->vertexPseudoNormals[v] = {
            static_cast<float>(nv.x),
            static_cast<float>(nv.y),
            static_cast<float>(nv.z),
        };
    }

    geom->vertexIsManifold.assign(numVerts, 1u);
    bool watertight = !edgeMap.empty();
    for (const auto& [ek, adj] : edgeMap) {
        if (adj.forwardCount == 1 && adj.reverseCount == 1 && adj.totalInc == 2) {
            const auto& nf0 = geom->triFaceNormals[adj.firstTri];
            const auto& nf1 = geom->triFaceNormals[adj.secondTri];
            const Vec3d sum{
                static_cast<double>(nf0[0]) + static_cast<double>(nf1[0]),
                static_cast<double>(nf0[1]) + static_cast<double>(nf1[1]),
                static_cast<double>(nf0[2]) + static_cast<double>(nf1[2]),
            };
            const double sLen = len3d(sum);
            if (sLen >= 1.0e-5) {
                const double inv = 1.0 / sLen;
                const std::array<float, 3> ne{
                    static_cast<float>(sum.x * inv),
                    static_cast<float>(sum.y * inv),
                    static_cast<float>(sum.z * inv),
                };
                geom->triEdgePseudoNormals[adj.firstTri][adj.firstEdgeLocal] = ne;
                geom->triEdgePseudoNormals[adj.secondTri][adj.secondEdgeLocal] = ne;
            }
        } else {
            watertight = false;
            if (ek.u < numVerts) geom->vertexIsManifold[ek.u] = 0u;
            if (ek.v < numVerts) geom->vertexIsManifold[ek.v] = 0u;
        }
    }
    geom->isWatertightManifold = watertight;

    if (!prims.empty()) {
        auto root = ExactMeshSdfBuilder::buildTemp(
            prims,
            0u,
            static_cast<std::uint32_t>(prims.size()),
            0);
        geom->nodes.reserve(2 * prims.size());
        ExactMeshSdfBuilder::flattenTemp(*root, geom->nodes);

        geom->bvhTris.resize(prims.size());
        for (std::size_t i = 0; i < prims.size(); ++i) {
            const std::uint32_t tIdx = prims[i].triIdx;
            const openvdb::Vec3I& tri = triangles[tIdx];
            const openvdb::Vec3s& p0 = points[tri[0]];
            const openvdb::Vec3s& p1 = points[tri[1]];
            const openvdb::Vec3s& p2 = points[tri[2]];
            PrecomputedTri pt{};
            pt.v0[0] = p0.x();
            pt.v0[1] = p0.y();
            pt.v0[2] = p0.z();
            pt.e1[0] = p1.x() - p0.x();
            pt.e1[1] = p1.y() - p0.y();
            pt.e1[2] = p1.z() - p0.z();
            pt.e2[0] = p2.x() - p0.x();
            pt.e2[1] = p2.y() - p0.y();
            pt.e2[2] = p2.z() - p0.z();
            pt.triIdx = tIdx;
            geom->bvhTris[i] = pt;
        }
    }

    sdf->geom_ = std::move(geom);
    sdf->triFilamentSlots_ = triFilamentSlots;
    sdf->triColorsRgba_ = triColorsRgba;
    sdf->recomputeAttributeFlags();
    return sdf;
}

void ExactMeshSdf::recomputeAttributeFlags() noexcept {
    hasMultiFilament_ = false;
    minFilamentSlot_ = 0;
    maxFilamentSlot_ = 0;
    if (!triFilamentSlots_.empty()) {
        std::uint8_t lo = triFilamentSlots_.front();
        std::uint8_t hi = lo;
        for (const std::uint8_t s : triFilamentSlots_) {
            if (s < lo) lo = s;
            if (s > hi) hi = s;
        }
        minFilamentSlot_ = lo;
        maxFilamentSlot_ = hi;
        hasMultiFilament_ = (lo != hi) || (lo != 0u);
    }

    hasSurfaceColors_ = false;
    for (const std::uint32_t rgba : triColorsRgba_) {
        if (rgba != 0u) {
            hasSurfaceColors_ = true;
            break;
        }
    }
}

int ExactMeshSdf::raycastParity(
    double ox,
    double oy,
    double oz,
    double dx,
    double dy,
    double dz,
    bool& outAmbiguous) const
{
    outAmbiguous = false;
    const Vec3d o{ox, oy, oz};
    const Vec3d d{dx, dy, dz};
    const Vec3d invD{
        (std::abs(dx) > 1.0e-15) ? (1.0 / dx) : 1.0e30,
        (std::abs(dy) > 1.0e-15) ? (1.0 / dy) : 1.0e30,
        (std::abs(dz) > 1.0e-15) ? (1.0 / dz) : 1.0e30,
    };

    const auto& nodes = geom_->nodes;
    const auto& bvhTris = geom_->bvhTris;
    int hits = 0;

    std::uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const BvhNode& node = nodes[stack[--sp]];
        if (!nodeOverlapsRay(node.min, node.max, o, invD)) {
            continue;
        }
        if (node.isLeaf()) {
            const std::uint32_t begin = node.leftOrFirst;
            const std::uint32_t count = node.leafCount();
            for (std::uint32_t i = 0; i < count; ++i) {
                const PrecomputedTri& pt = bvhTris[begin + i];
                const Vec3d v0{pt.v0[0], pt.v0[1], pt.v0[2]};
                const Vec3d e1{pt.e1[0], pt.e1[1], pt.e1[2]};
                const Vec3d e2{pt.e2[0], pt.e2[1], pt.e2[2]};
                const Vec3d pvec = cross3d(d, e2);
                const double det = dot3d(e1, pvec);
                if (std::abs(det) < 1.0e-14) {
                    continue;
                }
                const double invDet = 1.0 / det;
                const Vec3d tvec = o - v0;
                const double u = dot3d(tvec, pvec) * invDet;
                if (u < -1.0e-5 || u > 1.0 + 1.0e-5) {
                    continue;
                }
                const Vec3d qvec = cross3d(tvec, e1);
                const double v = dot3d(d, qvec) * invDet;
                if (v < -1.0e-5 || (u + v) > 1.0 + 1.0e-5) {
                    continue;
                }
                const double t = dot3d(e2, qvec) * invDet;
                if (t > 1.0e-8) {
                    if (u <= 1.0e-5 || v <= 1.0e-5 || (u + v) >= 1.0 - 1.0e-5) {
                        outAmbiguous = true;
                    }
                    ++hits;
                }
            }
        } else {
            if (sp + 2 <= 64) {
                stack[sp++] = node.rightOrCount;
                stack[sp++] = node.leftOrFirst;
            }
        }
    }
    return hits & 1;
}

bool ExactMeshSdf::isPointOutsideByRaycast(double px, double py, double pz) const {
    if (!geom_ || geom_->nodes.empty()) {
        return true;
    }
    static const std::array<Vec3d, 3> kDirs{{
        normalize3d({1.0, 0.3141592653589793, 0.2718281828459045}, {1.0, 0.0, 0.0}),
        normalize3d({-0.4142135623730951, 1.0, 0.6180339887498949}, {0.0, 1.0, 0.0}),
        normalize3d({0.5773502691896258, -0.7320508075688772, 1.0}, {0.0, 0.0, 1.0}),
    }};

    bool ambiguous = false;
    const int p0 = raycastParity(px, py, pz, kDirs[0].x, kDirs[0].y, kDirs[0].z, ambiguous);
    if (!ambiguous) {
        return p0 == 0;
    }
    bool amb1 = false;
    bool amb2 = false;
    const int p1 = raycastParity(px, py, pz, kDirs[1].x, kDirs[1].y, kDirs[1].z, amb1);
    const int p2 = raycastParity(px, py, pz, kDirs[2].x, kDirs[2].y, kDirs[2].z, amb2);
    return (p0 + p1 + p2) < 2;
}

ExactSdfHit ExactMeshSdf::query(float px, float py, float pz) const {
    ExactSdfHit out{};
    if (!geom_ || geom_->nodes.empty()) {
        return out;
    }

    const double qx = static_cast<double>(px);
    const double qy = static_cast<double>(py);
    const double qz = static_cast<double>(pz);
    const Vec3d q{qx, qy, qz};

    const auto& nodes = geom_->nodes;
    const auto& bvhTris = geom_->bvhTris;

    double bestDistSq = std::numeric_limits<double>::max();
    float bestDistSqF = std::numeric_limits<float>::max();
    Vec3d bestPt{};
    std::uint32_t bestTriIdx = 0;
    VoronoiFeature bestFeature = VoronoiFeature::Face;
    bool found = false;

    std::uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        const BvhNode& node = nodes[stack[--sp]];
        if (aabbPointDistSqF(node.min, node.max, px, py, pz) >= bestDistSqF) {
            continue;
        }
        if (node.isLeaf()) {
            const std::uint32_t begin = node.leftOrFirst;
            const std::uint32_t count = node.leafCount();
            for (std::uint32_t i = 0; i < count; ++i) {
                const PrecomputedTri& pt = bvhTris[begin + i];
                const Vec3d v0{pt.v0[0], pt.v0[1], pt.v0[2]};
                const Vec3d e1{pt.e1[0], pt.e1[1], pt.e1[2]};
                const Vec3d e2{pt.e2[0], pt.e2[1], pt.e2[2]};
                const ClosestTriResult res = closestPointOnTriangleWithFeature(q, v0, e1, e2);
                if (res.distSq < bestDistSq) {
                    bestDistSq = res.distSq;
                    bestDistSqF = static_cast<float>(bestDistSq) * (1.0f + 1.0e-5f) + 1.0e-12f;
                    bestPt = res.pt;
                    bestTriIdx = pt.triIdx;
                    bestFeature = res.feature;
                    found = true;
                }
            }
        } else {
            const std::uint32_t leftIdx = node.leftOrFirst;
            const std::uint32_t rightIdx = node.rightOrCount;
            const float dL = aabbPointDistSqF(nodes[leftIdx].min, nodes[leftIdx].max, px, py, pz);
            const float dR = aabbPointDistSqF(nodes[rightIdx].min, nodes[rightIdx].max, px, py, pz);
            // Push farther child first so closer child is popped first for tighter pruning.
            if (dL < dR) {
                if (dR < bestDistSqF && sp < 64) stack[sp++] = rightIdx;
                if (dL < bestDistSqF && sp < 64) stack[sp++] = leftIdx;
            } else {
                if (dL < bestDistSqF && sp < 64) stack[sp++] = leftIdx;
                if (dR < bestDistSqF && sp < 64) stack[sp++] = rightIdx;
            }
        }
    }

    if (!found) {
        return out;
    }

    const double dist = std::sqrt(std::max(0.0, bestDistSq));
    const openvdb::Vec3I& tri = geom_->triangles[bestTriIdx];
    std::array<float, 3> nPseudoF = geom_->triFaceNormals[bestTriIdx];
    switch (bestFeature) {
        case VoronoiFeature::V0:
            nPseudoF = geom_->vertexPseudoNormals[tri[0]];
            break;
        case VoronoiFeature::V1:
            nPseudoF = geom_->vertexPseudoNormals[tri[1]];
            break;
        case VoronoiFeature::V2:
            nPseudoF = geom_->vertexPseudoNormals[tri[2]];
            break;
        case VoronoiFeature::E01:
            nPseudoF = geom_->triEdgePseudoNormals[bestTriIdx][0];
            break;
        case VoronoiFeature::E12:
            nPseudoF = geom_->triEdgePseudoNormals[bestTriIdx][1];
            break;
        case VoronoiFeature::E20:
            nPseudoF = geom_->triEdgePseudoNormals[bestTriIdx][2];
            break;
        case VoronoiFeature::Face:
        default:
            nPseudoF = geom_->triFaceNormals[bestTriIdx];
            break;
    }
    const Vec3d nPseudo{nPseudoF[0], nPseudoF[1], nPseudoF[2]};
    const double nPseudoLen = len3d(nPseudo);
    const Vec3d nFallback = (nPseudoLen > 1.0e-6)
        ? (nPseudo * (1.0 / nPseudoLen))
        : Vec3d{
              geom_->triFaceNormals[bestTriIdx][0],
              geom_->triFaceNormals[bestTriIdx][1],
              geom_->triFaceNormals[bestTriIdx][2],
          };

    out.valid = true;
    out.triIdx = bestTriIdx;
    out.closestPoint = {
        static_cast<float>(bestPt.x),
        static_cast<float>(bestPt.y),
        static_cast<float>(bestPt.z),
    };

    if (dist <= 1.0e-7) {
        out.signedDist = 0.0f;
        out.outwardNormal = {
            static_cast<float>(nFallback.x),
            static_cast<float>(nFallback.y),
            static_cast<float>(nFallback.z),
        };
        return out;
    }

    const Vec3d dVec = q - bestPt;
    const double dDotN = dot3d(dVec, nPseudo);
    bool featureManifold = false;
    switch (bestFeature) {
        case VoronoiFeature::Face:
            featureManifold = true;
            break;
        case VoronoiFeature::E01:
        case VoronoiFeature::E12:
        case VoronoiFeature::E20:
            featureManifold = (nPseudoLen > 0.5);
            break;
        case VoronoiFeature::V0:
            featureManifold = (geom_->vertexIsManifold[tri[0]] != 0u) && (nPseudoLen > 0.5);
            break;
        case VoronoiFeature::V1:
            featureManifold = (geom_->vertexIsManifold[tri[1]] != 0u) && (nPseudoLen > 0.5);
            break;
        case VoronoiFeature::V2:
            featureManifold = (geom_->vertexIsManifold[tri[2]] != 0u) && (nPseudoLen > 0.5);
            break;
        default:
            featureManifold = false;
            break;
    }
    bool outside = true;
    if (featureManifold && nPseudoLen > 0.5 && std::abs(dDotN) >= 1.0e-5 * dist) {
        outside = (dDotN > 0.0);
    } else {
        outside = isPointOutsideByRaycast(qx, qy, qz);
    }

    out.signedDist = static_cast<float>(outside ? dist : -dist);
    if (dist > 1.0e-6) {
        const double s = outside ? (1.0 / dist) : (-1.0 / dist);
        out.outwardNormal = {
            static_cast<float>(dVec.x * s),
            static_cast<float>(dVec.y * s),
            static_cast<float>(dVec.z * s),
        };
    } else {
        out.outwardNormal = {
            static_cast<float>(nFallback.x),
            static_cast<float>(nFallback.y),
            static_cast<float>(nFallback.z),
        };
    }
    return out;
}

float ExactMeshSdf::signedDistance(float px, float py, float pz) const {
    return query(px, py, pz).signedDist;
}

bool ExactMeshSdf::intersectSegment(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b,
    float& outT,
    std::uint32_t* outTriIdx) const
{
    if (!geom_ || geom_->nodes.empty()) {
        return false;
    }
    const Vec3d orig{a[0], a[1], a[2]};
    const Vec3d end{b[0], b[1], b[2]};
    const Vec3d dir = end - orig;

    const auto& nodes = geom_->nodes;
    const auto& bvhTris = geom_->bvhTris;

    double bestT = 1.0 + 1.0e-5;
    std::uint32_t bestTri = 0;
    bool hitAny = false;

    std::uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const BvhNode& node = nodes[stack[--sp]];
        if (!nodeOverlapsSegment(node.min, node.max, orig, dir, bestT)) {
            continue;
        }
        if (node.isLeaf()) {
            const std::uint32_t begin = node.leftOrFirst;
            const std::uint32_t count = node.leafCount();
            for (std::uint32_t i = 0; i < count; ++i) {
                const PrecomputedTri& pt = bvhTris[begin + i];
                const Vec3d v0{pt.v0[0], pt.v0[1], pt.v0[2]};
                const Vec3d e1{pt.e1[0], pt.e1[1], pt.e1[2]};
                const Vec3d e2{pt.e2[0], pt.e2[1], pt.e2[2]};
                const Vec3d pvec = cross3d(dir, e2);
                const double det = dot3d(e1, pvec);
                if (std::abs(det) < 1.0e-14) {
                    continue;
                }
                const double invDet = 1.0 / det;
                const Vec3d tvec = orig - v0;
                const double u = dot3d(tvec, pvec) * invDet;
                constexpr double kEps = 1.0e-6;
                if (u < -kEps || u > 1.0 + kEps) {
                    continue;
                }
                const Vec3d qvec = cross3d(tvec, e1);
                const double v = dot3d(dir, qvec) * invDet;
                if (v < -kEps || (u + v) > 1.0 + kEps) {
                    continue;
                }
                const double t = dot3d(e2, qvec) * invDet;
                if (t >= -kEps && t <= 1.0 + kEps && t < bestT) {
                    bestT = t;
                    bestTri = pt.triIdx;
                    hitAny = true;
                }
            }
        } else {
            if (sp + 2 <= 64) {
                stack[sp++] = node.rightOrCount;
                stack[sp++] = node.leftOrFirst;
            }
        }
    }

    if (!hitAny) {
        return false;
    }
    outT = static_cast<float>(std::clamp(bestT, 0.0, 1.0));
    if (outTriIdx != nullptr) {
        *outTriIdx = bestTri;
    }
    return true;
}

void ExactMeshSdf::findAllSegmentHits(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b,
    std::vector<float>& outSortedTs) const
{
    outSortedTs.clear();
    if (!geom_ || geom_->nodes.empty()) {
        return;
    }
    const Vec3d orig{a[0], a[1], a[2]};
    const Vec3d end{b[0], b[1], b[2]};
    const Vec3d dir = end - orig;

    const auto& nodes = geom_->nodes;
    const auto& bvhTris = geom_->bvhTris;

    std::uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const BvhNode& node = nodes[stack[--sp]];
        if (!nodeOverlapsSegment(node.min, node.max, orig, dir, 1.0)) {
            continue;
        }
        if (node.isLeaf()) {
            const std::uint32_t begin = node.leftOrFirst;
            const std::uint32_t count = node.leafCount();
            for (std::uint32_t i = 0; i < count; ++i) {
                const PrecomputedTri& pt = bvhTris[begin + i];
                const Vec3d v0{pt.v0[0], pt.v0[1], pt.v0[2]};
                const Vec3d e1{pt.e1[0], pt.e1[1], pt.e1[2]};
                const Vec3d e2{pt.e2[0], pt.e2[1], pt.e2[2]};
                const Vec3d pvec = cross3d(dir, e2);
                const double det = dot3d(e1, pvec);
                if (std::abs(det) < 1.0e-14) {
                    continue;
                }
                const double invDet = 1.0 / det;
                const Vec3d tvec = orig - v0;
                const double u = dot3d(tvec, pvec) * invDet;
                constexpr double kEps = 1.0e-6;
                if (u < -kEps || u > 1.0 + kEps) {
                    continue;
                }
                const Vec3d qvec = cross3d(tvec, e1);
                const double v = dot3d(dir, qvec) * invDet;
                if (v < -kEps || (u + v) > 1.0 + kEps) {
                    continue;
                }
                const double t = dot3d(e2, qvec) * invDet;
                if (t > 1.0e-5 && t < 1.0 - 1.0e-5) {
                    outSortedTs.push_back(static_cast<float>(t));
                }
            }
        } else {
            if (sp + 2 <= 64) {
                stack[sp++] = node.rightOrCount;
                stack[sp++] = node.leftOrFirst;
            }
        }
    }

    if (outSortedTs.size() > 1) {
        std::sort(outSortedTs.begin(), outSortedTs.end());
        std::size_t write = 1;
        for (std::size_t i = 1; i < outSortedTs.size(); ++i) {
            if (outSortedTs[i] - outSortedTs[write - 1] > 1.0e-5f) {
                outSortedTs[write++] = outSortedTs[i];
            }
        }
        outSortedTs.resize(write);
    }
}

std::uint8_t ExactMeshSdf::filamentSlotForTriangle(std::uint32_t triIdx) const noexcept {
    if (triIdx < triFilamentSlots_.size()) {
        return triFilamentSlots_[triIdx];
    }
    return 0u;
}

std::uint32_t ExactMeshSdf::colorRgbaForTriangle(std::uint32_t triIdx) const noexcept {
    if (triIdx < triColorsRgba_.size()) {
        return triColorsRgba_[triIdx];
    }
    return 0u;
}

std::uint8_t ExactMeshSdf::closestFilamentSlot(float px, float py, float pz) const {
    if (!hasMultiFilament_) {
        return 0u;
    }
    const ExactSdfHit hit = query(px, py, pz);
    return hit.valid ? filamentSlotForTriangle(hit.triIdx) : 0u;
}

std::shared_ptr<ExactMeshSdf> ExactMeshSdf::withUpdatedFilamentSlots(
    const std::vector<std::uint8_t>& origSlots) const
{
    auto copy = std::make_shared<ExactMeshSdf>();
    copy->geom_ = geom_;
    copy->triColorsRgba_ = triColorsRgba_;
    const std::size_t numTris = geom_ ? geom_->triangles.size() : 0;
    copy->triFilamentSlots_.assign(numTris, 0u);
    if (geom_ && geom_->sourceTriIndices.size() == numTris) {
        for (std::size_t t = 0; t < numTris; ++t) {
            const std::uint32_t srcIdx = geom_->sourceTriIndices[t];
            if (srcIdx != std::numeric_limits<std::uint32_t>::max() && srcIdx < origSlots.size()) {
                copy->triFilamentSlots_[t] = origSlots[srcIdx];
            }
        }
    }
    copy->recomputeAttributeFlags();
    return copy;
}

std::shared_ptr<ExactMeshSdf> ExactMeshSdf::withUpdatedColorsRgba(
    const std::vector<std::uint32_t>& origColors) const
{
    auto copy = std::make_shared<ExactMeshSdf>();
    copy->geom_ = geom_;
    copy->triFilamentSlots_ = triFilamentSlots_;
    const std::size_t numTris = geom_ ? geom_->triangles.size() : 0;
    copy->triColorsRgba_.assign(numTris, 0u);
    if (geom_ && geom_->sourceTriIndices.size() == numTris) {
        for (std::size_t t = 0; t < numTris; ++t) {
            const std::uint32_t srcIdx = geom_->sourceTriIndices[t];
            if (srcIdx != std::numeric_limits<std::uint32_t>::max() && srcIdx < origColors.size()) {
                copy->triColorsRgba_[t] = origColors[srcIdx];
            }
        }
    }
    copy->recomputeAttributeFlags();
    return copy;
}

} // namespace manifold
