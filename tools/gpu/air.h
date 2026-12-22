// Weather, for the kernels built with BOB_AIR: fog that the lights light (`murk` to `halo`), what rain
// makes of the ground (`wet`), as in src/render.rt. What falls is in fall.h.
#pragma once

struct Air {
    float4 wind;    // xyz metres a second, w the time
    float low, wet; // how thick what blows along the ground is, and how wet that is
    float unit;     // metres to a unit
    float bright;   // of what falls
    float on;       // the share of the light on a flake that goes on ahead
    uint lit;       // whether the lights light the fog
    uint mat;       // the material of what falls
    uint depths;    // samples of a pixel whose depth is kept
};

// How high snow blows along the ground, in metres.
constant float AIR_LOW = 0.22f;

// The share of the light met in the air that goes a way at cosine c from the one it had.
FN float ahead(float c, float k) {
    float g = 0.8f, q = 1.0f + g * g - 2.0f * g * c;
    return (1.0f - k + k * (1.0f - g * g) / (q * sqrt(q))) / (4.0f * PI);
}

// How thick what blows by at p is: long streaks along the wind.
inline float streaks(const device Air &a, float3 p) {
    float3 q = p * a.unit - a.wind.xyz * a.wind.w, way = unit(a.wind.xyz);
    q = float3(dot(q, way) * 0.5f, (q.y * way.x - q.x * way.y) * 2.2f, q.z * 3.0f - a.wind.w);
    float n = mat_noise(q * 0.6f).w + 0.5f * mat_noise(q * 1.9f).w;
    return n * n * n * 2.0f;
}
inline float sweep(const device Air &a, float3 o, float3 d, float t) {
    float high = AIR_LOW / a.unit;
    t = min(t, 100.0f / a.unit);
    float at = d.z < -1e-6f ? clamp((high * 0.7f - o.z) / d.z, 0.0f, t) : t;
    return murk(a.low, high, o, d, t) * streaks(a, o + d * at);
}

// How the light at `v` from the start of a ray along d lies to its first `end` metres: how far along it
// is nearest, how near that is, and the angles from there to both ends.
struct Near {
    float mid, h, from, to;
    FN Near(float3 v, float3 d, float end, float least) {
        mid = dot(v, d);
        h = max(length(v - d * mid), least);
        from = atan2(-mid, h), to = atan2(end - mid, h);
    }
};

// The light that the fog along a ray sends on to its start: of each light at one point, more likely the
// nearer to the light. Of more than four lights two are picked, by about how much they give.
__attribute__((noinline)) float3 halo(const thread Scene &sc, float3 o, float3 d, float tmax, thread Rng &rng) {
    constant World &w = sc.cfg->world;
    float3 world = o + sc.cfg->origin.xyz;
    const device Air &a = *sc.air;
    float fog = w.bottom.w, end = min(tmax, 6.0f / fog), least = 0.02f / a.unit;
    uint n = sc.cfg->counts.y, picks = n > 4u ? 2u : n, from = 0u;
    float all = 0.0f, passed = 0.0f, mark = 0.0f;
    auto guess = [&](uint i) {
        const device Light &l = sc.lights[i];
        uint kind = uint(l.pos.w);
        if (kind == 3u) return max3(l.color.xyz) * l.color.w * end;
        Near at(l.pos.xyz - o, d, end, least);
        return (kind == 2u ? max3(l.le.xyz) * l.dir.w * l.shape.z : max3(l.color.xyz) * l.color.w / (4.0f * PI))
            * (at.to - at.from) / at.h;
    };
    if (picks < n) {
        for (uint i = 0; i < n; ++i) all += guess(i);
        mark = rng.f();
    }
    float3 sum = 0.0f;
    for (uint i = 0; i < picks + uint(sc.cfg->counts.z > 0u); ++i) {
        // Things that glow count as one light, at a point picked for this ray.
        bool glow = i >= picks;
        uint j = i;
        float many = 1.0f;
        if (!glow && picks < n) {
            float want = (float(i) + mark) / float(picks) * all, share = 0.0f;
            for (; from < n; ++from) {
                share = guess(from);
                if (passed + share > want) break;
                passed += share;
            }
            if (from == n) continue;
            j = from;
            many = all / (share * float(picks));
        }
        LightSample ls = {};
        bool sun = !glow && uint(sc.lights[j].pos.w) == 3u;
        float3 at = o;
        uint target = 0xffffffffu;
        if (glow) {
            Hit source = {};
            source.p = o;
            ls = emissive_sample(sc, source, 0.0f, rng, target);
            if (ls.dist <= 0.0f) continue;
            at = o + ls.wi * ls.dist;
        } else if (!sun) at = sc.lights[j].pos.xyz;
        float u = rng.f(), t = end * u, k = end;
        if (!sun) {
            Near to(at - o, d, end, least);
            // More of them in front of the light, as it is mostly sent on ahead.
            float x = to.from + (to.to - to.from) * u * u;
            t = clamp(to.mid + to.h * sin(x) / max(cos(x), 1e-7f), 0.0f, end);
            float y = t - to.mid;
            k = 2.0f * u * (to.to - to.from) * (to.h * to.h + y * y) / to.h;
        }
        float3 p = o + d * t;
        if (glow) {
            float3 q = at - p;
            float far = length(q);
            ls.radiance *= ls.dist * ls.dist / max(far * far, 1e-9f);
            ls.wi = unit(q);
            ls.dist = far * (1.0f - 1e-5f);
        } else {
            ls = sample_light(sc.lights[j], p, rng);
            if (ls.dist <= 0.0f) continue;
        }
        // It drifts by in banks, which the wind takes along.
        float3 pos = p + sc.cfg->origin.xyz;
        float3 q = pos * a.unit - a.wind.xyz * a.wind.w;
        float thick = fog * (w.fog.w > 0.0f ? exp(-pos.z / w.fog.w) : 1.0f) * (0.4f + 1.2f * mat_noise(q * float3(0.7f, 0.7f, 1.2f)).w);
        if (a.low > 0.0f) thick += 2.5f * a.low * exp(-pos.z * a.unit / AIR_LOW) * streaks(a, pos);
        k *= many * thick * exp(-murk(fog, w.fog.w, world, d, t) - murk(a.low, AIR_LOW / a.unit, world, d, t)) * ahead(dot(ls.wi, d), 0.5f);
        if (k * max3(ls.radiance) > 0.0f) sum += ls.radiance * k * visibility(sc, p, ls.wi, ls.dist, 0xffffffffu, target);
    }
    return sum;
}

// fog() of Lights.metal in this air; `first`: along what the camera sees.
inline void air_fog(const thread Scene &sc, float3 o, float3 d, float tmax, bool first, thread Rng &rng,
                    thread float3 &radiance, thread float3 &beta) {
    constant World &w = sc.cfg->world;
    float3 world = o + sc.cfg->origin.xyz;
    const device Air &a = *sc.air;
    float depth = murk(w.bottom.w, w.fog.w, world, d, tmax);
    if (a.low > 0.0f) depth += sweep(a, world, d, tmax);
    if (a.lit != 0u && first) radiance += beta * halo(sc, o, d, tmax, rng);
    float tr = exp(-clamp(depth, 0.0f, 80.0f));
    float3 color = w.horizon.w > 0.0f || a.lit != 0u ? sky(w, unit(float3(d.xy, max(d.z, 0.03f)))) : w.fog.xyz;
    radiance += beta * color * (1.0f - tr);
    beta *= tr < 1e-4f ? 0.0f : tr;
}

// Wets the surface at p, with puddles and the rings of drops in them. Gives the normal of the water.
inline float3 wet(const device Air &a, thread Mat &m, float3 p, float3 n) {
    float3 q = p * a.unit;
    float k = a.wet * smoothstep(-0.2f, 0.5f, n.z);
    float pool = smoothstep(0.62f, 0.50f, mat_fbm(q * 1.3f, 3u).w + 0.25f * (1.0f - a.wet)) * smoothstep(0.95f, 0.99f, n.z) * k;
    m.base *= 1.0f - 0.45f * k * (1.0f - m.metallic);
    m.rough = m.rough * (1.0f - 0.6f * k) * (1.0f - pool) + 0.02f * pool;
    if (pool <= 0.0f) return n;
    // In each square of 9 cm one drop after the other, each at its own place.
    q *= 11.0f;
    float x = floor(q.x), y = floor(q.y);
    float age = a.wind.w * 2.2f + mat_hash(long(x), long(y), 0), drops = floor(age);
    age -= drops;
    float3 v = float3(q.x - x - 0.3f - 0.4f * mat_hash(long(x), long(y), long(drops) * 2 + 1),
                      q.y - y - 0.3f - 0.4f * mat_hash(long(x), long(y), long(drops) * 2 + 2), 0.0f);
    float ring = (length(v) - age * 0.45f) * 14.0f;
    float up = 0.25f * (1.0f - age) * exp(-ring * ring) * sin(ring * 2.0f);
    return unit(mix(n, float3(0.0f, 0.0f, 1.0f) + unit(v) * up, pool));
}

// A flake `far` along the ray from o, which is not looked for.
inline void air_hit(const thread Scene &sc, float3 o, float3 d, float far, thread Hit &s) {
    s.strand = s.flake = true;
    s.front = false;
    s.t = far;
    s.p = o + d * far;
    s.n = s.ng = -d;
    s.mat = sc.air->mat;
    s.tri = 0u;
    s.along = sc.air->on;
    s.off = sc.air->bright;
}
