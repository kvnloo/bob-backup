// The filter planes hold irradiance and luminance. Keep the initial standard
// error alongside albedo so each tap can read its neighbor's luminance directly.
kernel void denoise_prepare(constant Config &cfg [[buffer(0)]],
                            device float4 *pixels [[buffer(1)]],
                            device float4 *dst [[buffer(2)]],
                            uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    device float4 &albedo = pixels[size.x * size.y + i];
    float3 c = pixels[i].xyz;
    float neighborMax = 0.0f, varianceSum = 0.0f;
    if (cfg.frame.z > 1u) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                uint2 q = uint2(int2(xy) + int2(dx, dy));
                if (any(q >= size)) continue;
                float4 sample = pixels[q.y * size.x + q.x];
                varianceSum += sample.w;
                if (dx || dy) neighborMax = max(neighborMax, lum(sample.xyz));
            }
        }
        float centerLum = lum(c);
        float limit = 2.0f * neighborMax + 0.02f;
        if (centerLum > limit && 2.0f * sqrt(pixels[i].w) > centerLum)
            c *= limit / centerLum;
    }
    // As on the CPU, divide by nine even where the window crosses an edge.
    albedo.w = sqrt(varianceSum / 9.0f) / max(lum(albedo.xyz), 0.01f);
    c /= max(albedo.xyz, 0.01f);
    dst[i] = float4(c, lum(c));
}

kernel void denoise_atrous(constant Config &cfg [[buffer(0)]],
                           device const float4 *albedo [[buffer(1)]],
                           device const float4 *src [[buffer(2)]],
                           device float4 *dst [[buffer(3)]],
                           constant uint &spacing [[buffer(4)]],
                           uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    device const float4 *normal = albedo + size.x * size.y;
    const float4 p = src[i];
    const float3 pn = normal[i].xyz;
    const float3 pa = albedo[i].xyz;
    float sd = albedo[i].w;
    for (uint step = 1; step < spacing; step *= 2) sd *= 0.7f;
    const float invSigma = 1.0f / (4.0f * sd + 0.02f * p.w + 1e-4f);
    const float taps[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float3 sum = 0.0f;
    float weightSum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        uint y = uint(int(xy.y) + dy * int(spacing));
        if (y >= size.y) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            uint x = uint(int(xy.x) + dx * int(spacing));
            if (x >= size.x) continue;
            uint j = y * size.x + x;
            float4 q = src[j];
            // Do not renormalize mean normals. Their length encodes agreement
            // between samples and suppresses mixing across silhouettes.
            float wn = max(dot(pn, normal[j].xyz), 0.0f);
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            wn *= wn;
            float3 da = pa - albedo[j].xyz;
            float dl = abs(p.w - q.w) * invSigma;
            float weight = taps[dx + 2] * taps[dy + 2] * wn
                         * exp(-50.0f * dot(da, da) - dl);
            sum += weight * q.xyz;
            weightSum += weight;
        }
    }

    float3 filtered = weightSum > 1e-12f ? sum / weightSum : p.xyz;
    // The fourth pass restores albedo directly into the linear RGB output.
    dst[i] = spacing == 8u ? float4(filtered * max(pa, 0.01f), 1.0f)
                           : float4(filtered, lum(filtered));
}
