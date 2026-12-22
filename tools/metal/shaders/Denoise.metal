// Port of Bob's non-local means filter (denoise in src/render.rt). A pixel is averaged with those
// around that differ from it by no more than their noise explains. Two images are filtered the
// same way: the albedo, then the light, which is the colour over the filtered albedo plus 0.2.
// Keep each guide's variance in its fourth lane. Only the noise multiplier and coverage need
// separate storage once preparation frees the colour and variance planes for the filter.
kernel void denoise_prepare(constant Config &cfg [[buffer(0)]],
                            device float4 *pixels [[buffer(1)]],
                            device float4 *light [[buffer(2)]],
                            device float *guides [[buffer(3)]],
                            uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const uint plane = size.x * size.y;
    float3 c = pixels[i].xyz;
    float3 around = 0.0f, sum = 0.0f, mean = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 q = uint2(int2(xy) + int2(dx, dy));
            if (any(q >= size)) continue;
            uint j = q.y * size.x + q.x;
            sum += pixels[plane + j].xyz;
            float3 u = pixels[j].xyz;
            mean += u;
            if (dx != 0 || dy != 0) around = max(around, u);
        }
    }
    float3 own = pixels[plane + i].xyz;

    // Reject isolated, high-variance fireflies while retaining stable glints.
    float3 limit = 2.0f * around + 0.02f;
    float3 cut = select(c, limit, c > limit && 2.0f * sqrt(own.x) > c);
    float s = lum(cut) / max(lum(c), 1e-30f);
    // As on the CPU, divide by nine even at the border of the frame.
    float3 v = max(own, sum / 9.0f);
    light[i] = float4(cut, v.x * s * s);
    pixels[2 * plane + i].w = v.y;
    pixels[3 * plane + i].w = v.z;
    float share = sum.x / 9.0f;
    share /= share + dot(mean,mean) / 81.0f + 1e-4f;
    guides[i] = 1.0f + 2.5f * saturate((share - 0.07f) * 20.0f) / (1.0f + 20000.0f * (v.y + v.z));
    if (cfg.options.w) guides[plane + i] = pixels[i].w;
}

// Squared distance less the noise's share of it, over the noise.
inline float apart(float4 p, float4 q, float k, float rel, float least) {
    float3 e = p.xyz - q.xyz;
    return (dot(e,e) - p.w - min(p.w,q.w)) / (k * (p.w + q.w) + rel * (dot(p.xyz,p.xyz) + dot(q.xyz,q.xyz)) + least);
}

kernel void denoise_atrous(constant Config &cfg [[buffer(0)]],
                           device float4 *pixels [[buffer(1)]],
                           device float4 *light [[buffer(2)]],
                           device const float *guides [[buffer(3)]],
                           constant uint &pass [[buffer(4)]],
                           uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const uint plane = size.x * size.y;
    // Two passes over albedo and four over light. Even passes write to the old colour plane.
    device float4 *paint = pixels + plane;
    device const float4 *albedo = pixels + 2 * plane, *normal = pixels + 3 * plane;
    device const float4 *src = (pass & 1) ? pixels : (pass == 0 ? albedo : light);
    device float4 *dst = (pass & 1) ? light : pixels;
    const uint spacing = 1u << (pass < 2 ? pass : pass - 2);
    const float4 p = src[i];
    const float4 pa = albedo[i], pn = normal[i];
    // Where colour is still mostly noise, surfaces count for less.
    const float level = 1e-4f + dot(p.xyz,p.xyz);
    const float strict = level / (level + 5.0f * p.w);
    const float taps[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float3 sum = 0.0f;
    float weightSum = 0.0f, variance = 0.0f;
    for (int ty = -2; ty <= 2; ++ty) {
        const uint y = xy.y + uint(ty) * spacing;
        if (y >= size.y) continue;
        // Bob clips rows but repeats the edge column of the overlapping patches.
        const uint top = min(xy.y, y) > 0;
        const uint rows = 1u + top + uint(max(xy.y, y) + 1 < size.y);
        const float mean = 1.0f / (3.0f * rows);
        for (int tx = -2; tx <= 2; ++tx) {
            const uint x = xy.x + uint(tx) * spacing;
            if (x >= size.x) continue;
            const uint j = y * size.x + x;
            // The centre patch has zero differences and nonnegative variance, so its weight saturates.
            float g = 1.0f;
            if (i != j) {
                float s = max(apart(pa, albedo[j], 1.2f, 0.0f, 0.006f),
                              apart(pn, normal[j], 1.2f, 0.0f, 0.036f));
                // A zero guide weight rules out the whole patch.
                s *= strict;
                if (s >= 4.0f) continue;
                uint left = min(xy.x, x) > 0;
                uint right = max(xy.x, x) + 1 < size.x;
                float3 col = 0.0f;
                for (uint row = 0; row < rows; ++row) {
                    uint offset = (row - top) * size.x;
                    col.x += apart(src[i+offset-left], src[j+offset-left], 0.5f, 2e-4f, 3e-6f);
                    col.y += apart(src[i+offset], src[j+offset], 0.5f, 2e-4f, 3e-6f);
                    col.z += apart(src[i+offset+right], src[j+offset+right], 0.5f, 2e-4f, 3e-6f);
                }
                float d = (col.x + col.y + col.z) * mean;
                g = saturate(1.0f - 0.25f * max(s, d));
                g *= g;
            }
            g *= g * taps[tx + 2] * taps[ty + 2];
            sum += g * src[j].xyz;
            if (pass != 1 && pass != 5) variance += src[j].w * g * g;
            weightSum += g;
        }
    }
    const float r = 1.0f / max(weightSum, 1e-30f);
    float3 filtered = sum * r;
    if (pass == 5) {
        light[i] = float4(filtered * (paint[i].xyz + 0.2f), cfg.options.w ? guides[plane + i] : 0.0f);
        return;
    }
    if (pass == 1) {
        paint[i] = float4(filtered, 0.0f);
        float3 inv = 1.0f / (filtered + 0.2f);
        light[i] = float4(light[i].xyz * inv, light[i].w * dot(inv,inv) / 3.0f);
        return;
    }
    // Neighbours averaged before share noise, so less of it goes than the weights say.
    const float left = variance * r * r;
    float noise = sqrt(left * sqrt(left * p.w));
    // Scale once before passes 3 and 5, instead of at every patch tap.
    if (pass == 2 || pass == 4) noise *= guides[i];
    if (pass == 3) noise /= guides[i];
    dst[i] = float4(filtered, noise);
}
