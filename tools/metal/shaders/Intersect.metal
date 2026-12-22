// One hardware triangle acceleration structure. The infinite ground stays
// analytic so that huge planes do not diminish precision in small scenes.
#ifdef BOB_AIR
struct Air;
#endif
struct Scene {
    constant Config *cfg;
    device const float4 *vertices;
    device const Attr *attrs;
    device const float4 *edges;
    device const RawMat *materials;
    device const Light *lights;
    device const Emitter *emitters;
    device const ImageInfo *info;
    device const float4 *pixels;
    primitive_acceleration_structure geometry;
#ifdef BOB_AIR
    device const Air *air;
#endif
};

struct Hit {
    float3 p, n, ng;
    float t;
    uint mat, tri;
    bool front;
#ifdef BOB_FUR
    bool strand;        // then tri is the piece, and ng the way it goes
    float along, off;
#endif
#ifdef BOB_AIR
    bool flake;         // then along is how much light goes on ahead, and off how bright it is
#endif
};

#ifdef BOB_FUR
#include "../../gpu/fur.h"
#endif

inline float epsilon_at(float3 p) { return 1e-5f * (1.0f + length(p)); }

inline float floor_distance(constant Config &cfg, float3 o, float3 d, float maxT) {
    float dz = cfg.params.x - o.z;
    if (cfg.counts.x != 0xffffffffu && abs(d.z) > 1e-12f && (dz > 0) == (d.z > 0)) {
        float t = dz / d.z;
        if (t > 1e-7f && t < maxT) return t;
    }
    return maxT;
}

// Compare Bob's relative tie tolerance in height space. Subtracting two
// rounded ray distances loses the gap between a thin part and the ground.
inline bool above_ground(const thread Scene &sc, uint tri, float2 uv, float3 d, float t) {
    // At contact a front face hides the ground, but a ray leaving a solid sees the ground.
    bool front = dot(sc.attrs[tri].plane.xyz, d) < 0.0f;
    if (d.z < 0.0f && front) return true;
    const device float4 *v = sc.vertices + 3u * tri;
    float3 heights(v[0].w, v[1].w, v[2].w);
    float height = dot(float3(1.0f-uv.x-uv.y, uv), heights);
    float gap = abs(d.z) * t * 1e-7f;
    return d.z < 0.0f ? height >= gap : front && height <= gap;
}

inline bool surface(const thread Scene &sc, float3 o, float3 d, float maxT, thread Hit &s,
                    float minT = 1e-7f, uint source = 0xffffffffu) {
#ifdef BOB_FUR
    s.strand = false;
#endif
#ifdef BOB_AIR
    s.flake = false;
#endif
    float floorT = floor_distance(*sc.cfg, o, d, maxT);
    if (floorT < minT) floorT = maxT;
    bool hasFloor = floorT < maxT;
    if (sc.cfg->counts.w > 0u && maxT > minT) {
        intersector<triangle_data> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
#ifdef BOB_ENTER_FIRST
        isect.enter_first();
#endif
        auto h = isect.intersect(ray(o, d, minT, maxT), sc.geometry);
        // A grazing dielectric ray can round back onto the triangle it just left.
        if (h.type != intersection_type::none && h.primitive_id == source) {
            float next = as_type<float>(as_type<uint>(h.distance) + 1u);
            h = isect.intersect(ray(o, d, next, maxT), sc.geometry);
        }
        // A thin part's back face can round closer than its top. Retry only
        // near the ground, keeping four extra bits of distance precision.
        float advance = 0.0f;
        float3 origin = o;
        if (hasFloor && h.type != intersection_type::none && abs(h.distance - floorT) <= floorT * 1e-6f
            && h.distance > 16.0f * minT) {
            advance = h.distance * (15.0f / 16.0f);
            origin = fma(d, float3(advance), o);
            h = isect.intersect(ray(origin, d, 1e-7f, maxT - advance), sc.geometry);
        }
#ifdef BOB_FUR
        if (strand_hit(sc, o, d, minT, h.type != intersection_type::none ? min(advance + h.distance, floorT) : floorT, s)) return true;
#endif
        if (h.type != intersection_type::none && (!hasFloor ||
            above_ground(sc, h.primitive_id, h.triangle_barycentric_coord, d, advance + h.distance))) {
            uint tri = h.primitive_id;
            const device Attr &at = sc.attrs[tri];
            float2 uv = h.triangle_barycentric_coord;
            float3 bary = float3(1.0f-uv.x-uv.y, uv);
            float3 ng = at.plane.xyz;
            float3 n = unit(at.n0.xyz*bary.x + at.n1.xyz*bary.y + at.n2.xyz*bary.z);
            s.mat = as_type<uint>(at.n0.w);
            s.tri = tri;
            uint edge = as_type<uint>(at.n1.w);
            if (edge < 0x80000000u) {
                bool rounded = false;
                for (uint k = 0; k < 3; ++k) {
                    float4 nb = sc.edges[3u*(edge-1u)+k];
                    float dist = bary[k] * nb.w;
                    if (nb.w > 0.0f && dist < 1.0f) {
                        n = mix(n, nb.xyz, 0.5f - 0.5f * dist);
                        rounded = true;
                    }
                }
                if (rounded) n = unit(n);
            }
            s.t = advance + h.distance;
            s.p = origin + d * h.distance;
            float slope = dot(ng, d);
            // Refine on the original plane without moving a grazing hit far along the ray.
            float residual = at.n2.w - dot(ng, s.p);
            if (abs(slope) > 1e-5f && abs(residual) < abs(slope) * s.t) s.p += d * (residual / slope);
            s.front = slope < 0.0f;
            s.ng = s.front ? ng : -ng;
            if (dot(n,s.ng) < 0.0f) n = -n;
            float cv = -dot(n,d);
            s.n = cv < 0.02f ? unit(n - d*(0.02f-cv)) : n;
            return true;
        }
    }
    if (!hasFloor) return false;
    s.p = o + d * floorT;
    s.p.z = sc.cfg->params.x;
    s.t = floorT;
    s.front = d.z < 0.0f;
    s.n = s.ng = float3(0,0,s.front ? 1 : -1);
    s.mat = sc.cfg->counts.x;
    s.tri = 0xffffffffu;
    return true;
}

// Opaque scenes only need one any-hit query. Otherwise follow consecutive
// hits to account for cutouts and the Fresnel loss through glass.
#ifdef BOB_FUR
#define PAST_FUR(tr) strand_shadow(sc, o, d, maxT, tr)
#else
#define PAST_FUR(tr) tr
#endif
inline bool same_face(const thread Scene &sc, uint source, uint tri) {
    if (source == 0xffffffffu) return false;
    const device Attr &a = sc.attrs[source], &b = sc.attrs[tri];
    return source == tri || (as_type<uint>(a.n0.w) == as_type<uint>(b.n0.w) && all(a.plane == b.plane));
}

inline float3 visibility(const thread Scene &sc, float3 o, float3 d, float maxT, uint source, uint target) {
    if (sc.cfg->world.indirect.w != 0.0f && floor_distance(*sc.cfg, o, d, maxT) < maxT) return 0.0f;
    float lo = 1e-7f;
    if (sc.cfg->counts.w == 0u || maxT <= lo) return PAST_FUR(1.0f);
    intersector<triangle_data> isect;
    isect.assume_geometry_type(geometry_type::triangle);
    isect.force_opacity(forced_opacity::opaque);
    if (sc.cfg->options.z) {
        isect.accept_any_intersection(true);
        auto h = isect.intersect(ray(o, d, lo, maxT), sc.geometry);
        if (h.type == intersection_type::none) return PAST_FUR(1.0f);
        if (h.primitive_id != target && !same_face(sc, source, h.primitive_id)) return 0.0f;
        // A rounded hit on either endpoint must not hide a closer blocker.
        isect.accept_any_intersection(false);
    }
    float3 tr = 1.0f;
    // Every query advances beyond the last hit. A ray can meet at most
    // one surface per triangle, even through many layers of cutout glass.
    for (uint i = 0; i < sc.cfg->counts.w && lo < maxT; ++i) {
        auto h = isect.intersect(ray(o, d, lo, maxT), sc.geometry);
        if (h.type == intersection_type::none) return PAST_FUR(tr);
        lo = as_type<float>(as_type<uint>(h.distance) + 1u); // next positive float
        uint tri = h.primitive_id;
        if (tri == target || same_face(sc, source, tri)) continue;
        const device RawMat &m = sc.materials[as_type<uint>(sc.attrs[tri].n0.w)];
        if (m.color.w == 0.0f) continue;
        float tm = m.medium.w;
        if (tm == 0.0f) {
            tr *= m.sssColor.w;
            if (max3(tr) < 1e-3f) return 0.0f;
            continue;
        }
        float c = dot(sc.attrs[tri].plane.xyz, d);
        float ior = m.pbr.w;
        // For an absorbing medium the shadow direction is measured outside.
        float fr = fresnel_dielectric(abs(c), (c < 0.0f || m.finish.w > 0.0f) ? ior : 1.0f / ior);
        float3 tint = 1.0f;
        if (m.finish.w > 0.0f) {
            if (c >= 0.0f) tint = exp(-m.medium.xyz * h.distance);
        } else if (c < 0.0f) tint = m.color.xyz;
        tr *= m.sssColor.w + tint * (tm*(1.0f-fr));
        if (max3(tr) < 1e-3f) return 0.0f;
    }
    return PAST_FUR(tr);
}
