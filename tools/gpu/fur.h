// The strands that fur() puts on a part, for the kernels built with BOB_FUR: `touch`, `strand` and
// Ctx::hair of src/render.rt. The strands are grown by render.rt, so they are the same ones.
//
// They lie in a tree of their own beside that of the triangles. A piece of one is a ribbon that faces
// the ray: from p along e, with the radius r and how much that grows.
#pragma once

// Where the ray meets a piece within lo to hi: along it, how far off its axis from -1 to 1, and t.
FN bool strand_touch(const thread ray &r, const device float4 *piece, float hi, thread float3 &at) {
    float4 a = piece[0], e = piece[1];
    // From the point of the ray that is nearest to p, so that the numbers are small.
    float t0 = dot(a.xyz - r.o, r.d);
    float3 w = (r.o - a.xyz) + r.d * t0;
    float b = dot(r.d, e.xyz), c = dot(e.xyz, e.xyz), f = dot(r.d, w);
    float s = saturate((dot(e.xyz, w) - b * f) / (c - b * b));
    float t = s * b - f;
    float3 q = w + r.d * t - e.xyz * s;
    float width = a.w + e.w * s, off = dot(q, q);
    t += t0;
    // A strand does not stop a ray that starts on it.
    if (!(off < width * width && t > max(width + width, r.lo) && t < hi)) return false;
    float h = sqrt(off) / width;
    at = float3(s, dot(cross(r.d, e.xyz), q) > 0.0f ? -h : h, t);
    return true;
}

// Two numbers of 12 bits: a direction on the sides of an octahedron.
FN float3 strand_way(uint v) {
    float x = float(v & 4095u) / 2047.0f - 1.0f, y = float((v >> 12) & 4095u) / 2047.0f - 1.0f;
    float z = 1.0f - abs(x) - abs(y);
    float out = max(-z, 0.0f);
    return unit(float3(x - copysign(out, x), y - copysign(out, y), z));
}
// How dark a strand is, in ten bits a channel, and from that the light it scatters: `bright` in render.rt.
FN float3 strand_dark(uint v) { return float3(float(v & 1023u), float((v >> 10) & 1023u), float((v >> 20) & 1023u)) / 1023.0f; }
FN float3 strand_bright(float3 e) { return 1.0f - e * e; }

// The nearest strand along the ray before maxT. Its way takes the place of the normal ng.
inline bool strand_hit(const thread Scene &sc, float3 o, float3 d, float minT, float maxT, thread Hit &s) {
#ifdef BOB_AIR
    if (!sc.geometry.strands) return false;
#endif
    const device float4 *pieces = sc.geometry.pieces;
    ray r(o, d, minT, maxT);
    uint found = TREE_NONE;
    float3 at = maxT;
    tree_walk(r, sc.geometry.strands, at.z, 1.0f, [&](uint i) {
        if (strand_touch(r, pieces + 2u * i, at.z, at)) found = i;
        return false;
    });
    if (found == TREE_NONE) return false;
    uint4 look = sc.geometry.looks[found];
    s.strand = true;
#ifdef BOB_AIR
    s.flake = false;
#endif
    s.front = false;
    s.tri = found;
    s.mat = (look.x >> 24) | (look.y >> 24) << 8 | (look.z >> 30) << 16;
    s.along = at.x;
    s.off = at.y;
    s.t = at.z;
    s.p = pieces[2u * found].xyz + pieces[2u * found + 1u].xyz * at.x;
    s.ng = unit(mix(strand_way(look.x), strand_way(look.y), at.x));
    s.n = unit(s.ng * dot(s.ng, d) - d);
    return true;
}

// Light goes on through strands and takes on their colour: what of tr is left past those up to maxT.
inline float3 strand_shadow(const thread Scene &sc, float3 o, float3 d, float maxT, float3 tr) {
#ifdef BOB_AIR
    if (!sc.geometry.strands) return tr;
#endif
    const device float4 *pieces = sc.geometry.pieces;
    ray r(o, d, 0.0f, maxT);
    tree_walk(r, sc.geometry.strands, maxT, 1.0f, [&](uint i) {
        float3 at;
        if (!strand_touch(r, pieces + 2u * i, maxT, at)) return false;
        tr *= strand_bright(strand_dark(sc.geometry.looks[i].w)) * 0.5f;
        if (max3(tr) >= 1e-2f) return false;
        tr = 0.0f;
        return true;
    });
    return tr;
}

#ifdef BOB_AIR
FN float ahead(float c, float k);  // in air.h
#endif

inline Mat strand_material(const thread Scene &sc, const thread Hit &s) {
    const device RawMat &raw = sc.materials[s.mat];
    Mat m;
#ifdef BOB_AIR
    if (!s.flake)
#endif
    {
        uint4 look = sc.geometry.looks[s.tri];
        m.base = strand_bright(mix(strand_dark(look.z), strand_dark(look.w), s.along));
    }
    m.rough = raw.pbr.y;
    m.metallic = m.transmission = m.f0 = m.clearcoat = m.sheen = 0.0f;
    m.ior = 1.55f;
    m.emit = 0.0f;
    m.cc_a = s.off;
    m.edge = s.ng;  // the way of the strand
    m.asp = 1.0f;   // how much of what goes through it is not yet counted
    m.bt = 0.0f;
    m.lam = false;
    m.strand = true;
#ifdef BOB_AIR
    m.flake = s.flake;
    if (s.flake) m.base = s.off, m.rough = s.along;
#endif
    return m;
}

// The light of a strand: mirrored on it, through it, mirrored inside it, and scattered in it.
struct Fibre {
    float3x3 own;  // along the strand, across it to the viewer, and across both
    float so, co, go, rough;
    float much[4];
    float3 tint[4];

    FN Fibre(const thread Mat &m, float3 wo) : own(triangle_frame(m.edge, wo)) {
        so = dot(wo, own.c[0]);
        co = dot(wo, own.c[1]);
        float h = clamp(m.cc_a, -0.999f, 0.999f);
        go = atan2(h, sqrt(1.0f - h * h));
        rough = m.rough;
        float fr = fresnel_dielectric(co * cos(go), 1.55f), in = 1.0f - fr;
        much[0] = fr, much[1] = in * in * 0.4f, much[2] = in * fr, much[3] = in * in * 0.6f;
        tint[0] = 1.0f, tint[1] = tint[3] = m.base, tint[2] = m.base * m.base;
    }
    // The first three leave at angles of their own: the sine along the strand and how wide it is
    // spread, and the angle round it.
    FN float3 lobe(uint p) const {
        float k = float(p);
        return float3(so + co * (0.105f * k - 0.07f), rough * 0.12f * (k + 1.0f), (1.2f * go + PI) * k - 2.0f * go);
    }
};
FN float strand_bell(float x, float w) {
    float e = exp(-abs(x) / w);
    return e / (w * (1.0f + e) * (1.0f + e));
}

// What it scatters from wi to wo, times cos.
inline float3 strand_light(const thread Mat &m, float3 wo, float3 wi) {
#ifdef BOB_AIR
    if (m.flake) return m.base * ahead(-dot(wi, wo), m.rough);
#endif
    Fibre f(m, wo);
    float si = dot(wi, f.own.c[0]), phi = atan2(dot(wi, f.own.c[2]), dot(wi, f.own.c[1]));
    float3 sum = f.tint[3] * (f.much[3] * sqrt(max(1.0f - si * si, 0.0f)) * abs(cos((phi + f.go) * 0.5f)) / (2.0f * PI));
    for (uint p = 0; p < 3u; ++p) {
        float3 at = f.lobe(p);
        float x = (phi - at.z) / (2.0f * PI);
        float k = strand_bell(si + at.x, at.y) * strand_bell((x - floor(x + 0.5f)) * 2.0f * PI, 0.12f);
        sum += f.tint[p] * (f.much[p] * (p == 1u ? k * m.asp : k));
    }
    return sum;
}

// Picks a way for light to have come from, and gives the share of it that goes on.
inline float3 strand_sample(const thread Mat &m, float3 wo, thread Rng &rng, thread float3 &wi) {
#ifdef BOB_AIR
    if (m.flake) {
        // In the air some of the light goes all round, some on ahead.
        const float g = 0.8f;
        float r = rng.f(), v = rng.f(), turn = 2.0f * PI * rng.f(), s = (1.0f - g * g) / (1.0f - g + 2.0f * g * v);
        float c = r < m.rough ? (1.0f + g * g - s * s) / (2.0f * g) : 2.0f * v - 1.0f, side = sqrt(max(1.0f - c * c, 0.0f));
        float3 t, b;
        onb(wo, t, b);
        wi = t * (side * cos(turn)) + b * (side * sin(turn)) - wo * c;
        return 1.0f;
    }
#endif
    Fibre f(m, wo);
    float u = rng.f();
    uint p = 0;
    while (p < 3u && u > f.much[p]) u -= f.much[p++];
    float2 r = rng.pair();
    float si, phi;
    if (p > 2u) {
        // Even round the point met, as from a rough cylinder.
        si = sqrt(r.x) * cos(2.0f * PI * rng.f());
        float x = 2.0f * r.y - 1.0f;
        phi = 2.0f * atan2(x, sqrt(max(1.0f - x * x, 0.0f))) - f.go;
    } else {
        float3 at = f.lobe(p);
        si = clamp(at.y * log(r.x / (1.0f - r.x) + 1e-9f) - at.x, -1.0f, 1.0f);
        phi = at.z + 0.12f * log(r.y / (1.0f - r.y) + 1e-9f);
    }
    float ci = sqrt(max(1.0f - si * si, 0.0f));
    wi = f.own * float3(si, ci * cos(phi), ci * sin(phi));
    return f.tint[p];
}
