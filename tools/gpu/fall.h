// The flakes or drops over the picture, for the kernels built with BOB_AIR: their light, and `cover` and
// `strew` of src/render.rt. Where they are comes from `drift` there.
#pragma once

struct Flake {
    float4 way;     // in pixels, where it is when the shutter opens and when it closes
    float4 look;    // how wide it and its edge are, how much it hides, how far off it is
    float4 light;   // where it is, then its light; w how uneven it is, and where
    float4 more;    // how it gleams, its number
};

// Finds the light of a flake, with so many paths. One that is small and behind something hides nothing.
inline void light_flake(const thread Scene &sc, device Flake &f, uint samples, uint2 seed) {
    constant Config &cfg = *sc.cfg;
    float3 at = f.light.xyz - cfg.origin.xyz, o = cfg.pos.xyz;
    if (cfg.forward.w > 0.0f) o = at - cfg.forward.xyz * f.look.w;
    float3 d = at - o;
    float far = length(d);
    d = cfg.forward.w > 0.0f ? cfg.forward.xyz : unit(d);
    bool small = f.look.x + f.look.y < 3.0f;
    if (small && cfg.counts.w > 0u) {
        intersector<triangle_data> isect;
        isect.accept_any_intersection(true);
        if (isect.intersect(ray(o, d, 1e-7f, far), sc.geometry).type != intersection_type::none) {
            f.look.z = 0.0f;
            return;
        }
    }
    if (small) samples = 1u;
    uint number = uint(f.more.y);
    Rng rng;
    rng.init(seed, number);
    float3 sum = 0.0f;
    for (uint s = 0; s < samples; ++s) {
        rng.start(s);
        Path path = {};
        path_start(path, o, d);
        path.flake = far;
        trace_path(sc, path, rng);
        if (all(isfinite(path.L))) sum += path.L;
    }
    f.light.xyz = sum * (f.more.x / float(samples));
}

// The three discs, one on the other, that a soft disc is made of: for how much of a way of this length
// each covers a point u along it and v off it, added up.
FN float cover(float r, float edge, float u, float v, float way) {
    float on = 0.0f;
    for (uint k = 0; k < 3u; ++k) {
        float at = float(k), x = max(r + edge * (0.8f * at - 0.8f), edge * (0.3f + 0.3f * at));
        float half = sqrt(max(x * x - v * v, 0.0f));
        on += max(min(u + half, way) - max(u - half, 0.0f), 0.0f);
    }
    return on;
}

// What falls over a pixel, some flakes of `list`: its colour, times how much it hides, and that.
inline float4 strew(const device Flake *flakes, const device uint *list, uint count, float2 xy,
                    const device float *depth, uint pixel, uint depths) {
    depth += ulong(pixel) * depths;
    float4 sum = 0.0f;
    float hides = 0.0f;
    for (uint i = 0; i < count; ++i) {
        const device Flake &f = flakes[list[i]];
        float4 way = f.way, look = f.look, light = f.light;
        if (look.z <= 0.0f) continue;
        float2 go = way.zw - way.xy, q = xy + 0.5f - way.xy, off = abs(q - go * 0.5f) - abs(go) * 0.5f;
        if (max(off.x - 0.5f, off.y) > look.x + look.y) continue;
        float far = max(length(go), 1e-3f);
        go = go / far;
        float u = dot(q, go), v = q.y * go.x - q.x * go.y;
        float turn = floor(light.w), odd = light.w - turn, big = 1.0f;
        if (odd > 0.4f) {
            // One seen large and sharp is a clump of no even shape.
            float a = atan2(v, u - clamp(u, 0.0f, far));
            big = 1.0f - odd * (0.22f * sin(3.0f * a + turn) + 0.14f * sin(5.0f * a + turn * 1.7f));
        }
        float on = cover(look.x, look.y, u * big, v * big, far * big) / (3.0f * far * big) * look.z;
        if (on <= 0.0f) continue;
        uint behind = 0u;
        for (uint s = 0; s < depths; ++s) behind += uint(depth[s] > look.w);
        on *= float(behind) / float(depths);
        sum += float4(light.xyz * on, on);
        hides += (1.0f - hides) * on;
    }
    // Bob stores transmittance as a float per moment. Accumulate opacity so dry moments add zero.
    float through = 1.0f - hides;
    return float4(min(sum.xyz * (hides / max(sum.w, 1e-9f)), float3(PIXEL_LIMIT)), 1.0f - through);
}

// Puts it over the finished picture.
inline float4 fallen(float4 color, float4 fall) {
    const float unit = 1.0f / 255.0f;
    float by = 1.0f - fall.w;
    float delta = color.w - 255.0f;
    float alpha = fma(delta, by, 255.0f);
    // A value just below a half-byte can round up to it. Test the difference directly.
    float lo = floor(alpha);
    float rounded = lo + float(fma(delta, by, 254.5f - lo) >= 0.0f);
    by *= color.w * unit;
    return float4((color.xyz * by + fall.xyz) / max(alpha * unit, 1e-9f), rounded);
}
