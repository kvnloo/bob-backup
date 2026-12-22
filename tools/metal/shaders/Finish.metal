// Final image stages from Bob's render.rt. settings is (exp2(EV), tone, bloom, lens).
// Subtract the light that will be redistributed by the three blur levels.
kernel void bloom_start(constant Config &cfg [[buffer(0)]],
                        constant float4 &settings [[buffer(1)]],
                        device float4 *color [[buffer(2)]],
                        device float4 *bright [[buffer(3)]],
                        uint2 p [[thread_position_in_grid]]) {
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    float3 c = color[i].xyz;
    float peak = max3(c);
    float3 b = c * (max(peak - 1.0f/settings.x, 0.0f) / max(peak, 1e-9f));
    bright[i] = float4(b, 0.0f);
    color[i] = float4(c - saturate(settings.z) * b, 1.0f);
}

// Two pairs of separable box passes per level. Each level continues blurring
// the previous one; near a frame edge the remaining taps are renormalized.
kernel void bloom_pass(constant Config &cfg [[buffer(0)]],
                       constant float4 &settings [[buffer(1)]],
                       device float4 *color [[buffer(2)]],
                       device float4 *scratch [[buffer(3)]],
                       constant uint &pass [[buffer(4)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (any(p >= cfg.frame.xy)) return;
    uint level = pass / 4u;
    uint radius = max(cfg.frame.y / 360u, 1u) << (level * 2u);
    bool vertical = (pass & 1u) != 0;
    // Alternate between the two scratch planes without rebinding buffers.
    uint plane = cfg.frame.x * cfg.frame.y;
    device const float4 *source = scratch + (vertical ? plane : 0u);
    device float4 *dest = scratch + (vertical ? 0u : plane);
    uint pos = vertical ? p.y : p.x;
    uint length = vertical ? cfg.frame.y : cfg.frame.x;
    uint stride = vertical ? cfg.frame.x : 1u;
    uint i = p.y * cfg.frame.x + p.x;
    uint start = min(pos, radius);
    uint count = start + 1u + min(length - 1u - pos, radius);
    uint j = i - start * stride;
    float3 sum = 0.0f;
    for (uint k = 0; k < count; ++k, j += stride) sum += source[j].xyz;
    float3 blurred = sum / float(count);
    if (pass != 11u) dest[i] = float4(blurred, 0.0f);
    if ((pass & 3u) == 3u) {
        float weight = level == 0 ? 0.55f : (level == 1 ? 0.30f : 0.15f);
        color[i] += float4(blurred * (weight * saturate(settings.z)), 0.0f);
    }
}

inline float finish_grain(uint2 p, uint2 seed) {
    ulong z = ulong(seed.x) | (ulong(seed.y) << 32);
    return mat_hash(long(p.x), long(p.y), as_type<long>(z));
}

inline float finish_bilinear(device const float4 *color, uint2 size, float2 uv, uint ch) {
    float2 xy = clamp(uv - 0.5f, float2(0.0f), float2(size) - 1.001f);
    uint2 lo = uint2(xy), hi = min(lo + 1u, size - 1u);
    float2 t = xy - float2(lo);
    uint top = lo.y * size.x, bottom = hi.y * size.x;
    return mix(mix(color[top + lo.x][ch],    color[top + hi.x][ch],    t.x),
               mix(color[bottom + lo.x][ch], color[bottom + hi.x][ch], t.x), t.y);
}

inline float3 finish_lens(constant Config &cfg, device const float4 *color, uint2 p, float k) {
    float2 center = float2(cfg.frame.xy) * 0.5f;
    float2 delta = float2(p) + 0.5f - center;
    float t = 1.0f + dot(delta, delta) / (center.y * center.y) * cfg.pos.w * cfg.pos.w;
    float v = mix(1.0f, 1.0f / (t*t), k);
    v *= 1.0f + k * 0.08f * (finish_grain(p, cfg.options.xy) - 0.5f);
    float e = k * 0.002f;
    float r = finish_bilinear(color, cfg.frame.xy, center + delta * (1.0f + e), 0);
    float g = color[p.y * cfg.frame.x + p.x].y;
    float b = finish_bilinear(color, cfg.frame.xy, center + delta * (1.0f - e), 2);
    return float3(r, g, b) * v;
}

inline float3 finish_agx(float3 c) {
    float3 x = float3(dot(c, float3(0.8425f, 0.0784f, 0.0792f)),
                      dot(c, float3(0.0423f, 0.8785f, 0.0792f)),
                      dot(c, float3(0.0424f, 0.0784f, 0.8791f)));
    float3 v = saturate((log(max(x, 1e-10f)) * 1.442695f + 12.47393f) / 16.5f);
    float3 v2 = v*v, v4 = v2*v2;
    float3 q = 15.5f*v4*v2 - 40.14f*v4*v + 31.96f*v4 - 6.868f*v2*v
             + 0.4298f*v2 + 0.1191f*v - 0.00232f;
    float3 o = float3(dot(q, float3( 1.1969f, -0.0980f, -0.0990f)),
                      dot(q, float3(-0.0529f,  1.1519f, -0.0990f)),
                      dot(q, float3(-0.0530f, -0.0980f,  1.1511f)));
    return pow(max(o, 0.0f), float3(2.2f));
}

inline float3 finish_tone(float3 c, uint tone) {
    if (tone == 1u) return finish_agx(c);
    if (tone == 2u) return saturate(1.0f - exp(-1.2f*c));
    if (tone >= 3u && tone != 6u) return saturate(c);
    // The ACES fit clips to white before x = 8. Cap the input to avoid overflow.
    float3 x = min(c * 0.8f, 8.0f);
    float3 aces = saturate(x * (2.51f*x + 0.03f) / (x * (2.43f*x + 0.59f) + 0.14f));
    // Photographic: half AgX with the contrast of a print, so that highlights roll off softly.
    return tone == 6u ? 0.5f*(aces + finish_agx(0.18f*pow(6.0f*max(c, 0.0f), float3(1.3f)))) : aces;
}

kernel void finish_image(constant Config &cfg [[buffer(0)]],
                         constant float4 &settings [[buffer(1)]],
                         device const float4 *color [[buffer(2)]],
                         device packed_uchar3 *out [[buffer(3)]],
                         uint2 p [[thread_position_in_grid]]) {
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    float3 c = settings.w > 0.0f ? finish_lens(cfg, color, p, settings.w) : color[i].xyz;
    float3 t = finish_tone(c * settings.x, uint(settings.y));
    float3 srgb = select(1.055f * pow(t, float3(1.0f/2.4f)) - 0.055f,
                         12.92f * t, t <= 0.0031308f);
    out[i] = packed_uchar3(saturate(srgb) * 255.0f + 0.5f);
    if (cfg.options.w != 0u) {
        uint alpha = (uint(color[i].w) * 255u + cfg.frame.z / 2u) / cfg.frame.z;
        ((device uchar *)out)[3u * cfg.frame.x * cfg.frame.y + i] = uchar(alpha);
    }
}
