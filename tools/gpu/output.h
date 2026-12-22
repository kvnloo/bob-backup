// Linux accumulates motion blur and weather in interleaved pixels.
struct Output { float4 color; float4 albedo; float4 normal; float4 squares; };

inline void add_sample(const thread Path &path, thread Output &sum) {
    if (path.missed) return;
    float3 c = path.L, albedo = path.albedo, normal = path.normal;
    if (!all(isfinite(c))) c = 0.0f;
    if (!all(isfinite(albedo))) albedo = 0.0f;
    if (!all(isfinite(normal))) normal = 0.0f;
    sum.color.xyz += c;
#ifdef BOB_FUR
    if (path.coat) sum.color.w += 1.0f;
#endif
    sum.squares.xyz += float3(dot(c,c), dot(albedo,albedo), dot(normal,normal));
    sum.albedo.xyz += albedo;
    sum.normal += float4(normal, 1.0f);
}

kernel void trace_pixels(constant Config &cfg [[buffer(0)]],
                         const device float4 *vertices [[buffer(1)]],
                         const device Attr *attrs [[buffer(2)]],
                         const device float4 *edges [[buffer(3)]],
                         const device RawMat *materials [[buffer(4)]],
                         const device Light *lights [[buffer(5)]],
                         const device Emitter *emitters [[buffer(6)]],
                         const device ImageInfo *info [[buffer(7)]],
                         const device float4 *pixels [[buffer(8)]],
                         primitive_acceleration_structure geometry [[buffer(9)]],
                         device Output *outputs [[buffer(10)]],
                         constant uint4 &job [[buffer(11)]],
#ifdef BOB_AIR
                         device const Air *air, device float *depth,
#endif
                         uint2 tid [[thread_position_in_grid]]) {
    uint2 xy = tid + job.zw;
    if (any(xy >= cfg.frame.xy)) return;
    uint id = xy.y * cfg.frame.x + xy.x;
    Scene sc = {&cfg,vertices,attrs,edges,materials,lights,emitters,info,pixels,geometry};
#ifdef BOB_AIR
    sc.air = air;
#endif
    Output sum = {};
    if (job.x != 0u) sum = outputs[id];
    Rng rng;
    rng.init(cfg.options.xy,id);
    float2 halfSize = 0.5f * float2(cfg.frame.xy);
    Path path;
    for (uint s = job.x; s < job.x + job.y; ++s) {
        rng.start(s);
        camera_ray(cfg, xy, halfSize, rng, path);
#ifdef BOB_AIR
        float along = dot(path.d, cfg.forward.xyz);
        trace_path(sc, path, rng);
        // Where fog hides all, what falls does not go behind it.
        if (s < air->depths) depth[ulong(id) * air->depths + s] = path.far < 0.0f ? 1e30f : path.far * along;
#else
        trace_path(sc, path, rng);
#endif
        add_sample(path, sum);
    }
    // The hit count stays exact across batches up to Bob's 65536 samples.
    if (job.x + job.y == cfg.frame.z) sum.albedo.w = 1.0f / max(sum.normal.w, 1.0f);
    outputs[id] = sum;
}

// Port of Bob's non-local means filter (denoise in src/render.rt). A pixel is averaged with those
// around that differ from it by no more than their noise explains. Two images are filtered the
// same way: the albedo, then the light, which is the colour over the filtered albedo plus 0.2.
// Both hold values (RGB) and their variance (A); `guides` holds the variances of the albedo (X)
// and the normal (Y), and how many times the light's variance its second and last passes allow (Z).
inline float3 pixel_variances(const device Output &p) {
    float inv = p.albedo.w;
    if (p.normal.w <= 1.0f) return 0.0f;
    float3 c = p.color.xyz * inv, a = p.albedo.xyz * inv, n = p.normal.xyz * inv;
    float3 v = max(p.squares.xyz * inv - float3(dot(c,c), dot(a,a), dot(n,n)), 0.0f) * inv;
    // Most of what differs from sample to sample in fur is the hairs, not noise.
    v.x *= 1.0f - 0.7f * p.color.w * inv;
    return v;
}

kernel void denoise_prepare(constant Config &cfg [[buffer(0)]],
                            device const Output *pixels [[buffer(1)]],
                            device float4 *light [[buffer(2)]],
                            device float4 *paint [[buffer(3)]],
                            device float4 *guides [[buffer(4)]],
                            uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const float inv = pixels[i].albedo.w;
    float3 c = pixels[i].color.xyz * inv;
    float3 around = 0.0f, sum = 0.0f, mean = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 q = uint2(int2(xy) + int2(dx, dy));
            if (any(q >= size)) continue;
            uint j = q.y * size.x + q.x;
            sum += pixel_variances(pixels[j]);
            float3 u = pixels[j].color.xyz * pixels[j].albedo.w;
            mean += u;
            if (dx != 0 || dy != 0) around = max(around, u);
        }
    }
    float3 own = pixel_variances(pixels[i]);

    // Reject isolated, high-variance fireflies while retaining stable glints.
    float3 limit = 2.0f * around + 0.02f;
    float3 cut = select(c, limit, c > limit && 2.0f * sqrt(own.x) > c);
    float s = lum(cut) / max(lum(c), 1e-30f);
    // As on the CPU, divide by nine even at the border of the frame.
    float3 v = max(own, sum / 9.0f);
    light[i] = float4(cut, v.x * s * s);
    paint[i] = float4(pixels[i].albedo.xyz * inv, v.y);
    float share = sum.x / 9.0f;
    share /= share + dot(mean,mean) / 81.0f + 1e-4f;
    guides[i] = float4(v.yz, 1.0f + 2.5f * saturate((share - 0.07f) * 20.0f) / (1.0f + 20000.0f * (v.y + v.z)), 0.0f);
}

// Divides the light by the filtered albedo, or multiplies it back with coverage in the alpha lane.
kernel void denoise_paint(constant Config &cfg [[buffer(0)]],
                          device const Output *pixels [[buffer(1)]],
                          device float4 *light [[buffer(2)]],
                          device const float4 *paint [[buffer(3)]],
                          constant uint &restore [[buffer(5)]],
                          uint2 xy [[thread_position_in_grid]]) {
    if (any(xy >= cfg.frame.xy)) return;
    const uint i = xy.y * cfg.frame.x + xy.x;
    float3 a = paint[i].xyz + 0.2f;
    if (restore != 0u) {
        light[i] = float4(light[i].xyz * a, pixels[i].normal.w);
    } else {
        float3 r = 1.0f / a;
        light[i] = float4(light[i].xyz * r, light[i].w * dot(r,r) / 3.0f);
    }
}

// Squared distance less the noise's share of it, over the noise.
inline float apart(float3 p, float3 q, float vp, float vq, float k, float rel, float least) {
    float3 e = p - q;
    return (dot(e,e) - vp - min(vp,vq)) / (k * (vp + vq) + rel * (dot(p,p) + dot(q,q)) + least);
}

kernel void denoise_atrous(constant Config &cfg [[buffer(0)]],
                           device const Output *pixels [[buffer(1)]],
                           device const float4 *src [[buffer(2)]],
                           device float4 *dst [[buffer(3)]],
                           device const float4 *guides [[buffer(4)]],
                           constant uint &spacing [[buffer(5)]],
                           constant uint &more [[buffer(6)]],
                           uint2 xy [[thread_position_in_grid]]) {
    const uint2 size = cfg.frame.xy;
    if (any(xy >= size)) return;
    const uint i = xy.y * size.x + xy.x;
    const float inv = pixels[i].albedo.w;
    const float allowed = more != 0u ? guides[i].z : 1.0f;
    const float4 p = src[i] * float4(1.0f, 1.0f, 1.0f, allowed);
    const float3 pa = pixels[i].albedo.xyz * inv, pn = pixels[i].normal.xyz * inv;
    // Where colour is still mostly noise, surfaces count for less.
    const float level = 1e-4f + dot(p.xyz,p.xyz);
    const float strict = level / (level + 5.0f * p.w);
    const float taps[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float3 sum = 0.0f;
    float weightSum = 0.0f, variance = 0.0f;
    for (int ty = -2; ty <= 2; ++ty) {
        for (int tx = -2; tx <= 2; ++tx) {
            const int2 shift = int2(tx, ty) * int(spacing);
            const uint2 at = uint2(int2(xy) + shift);
            if (any(at >= size)) continue;
            const uint j = at.y * size.x + at.x;
            // Mean colour distance of the 3x3 pixels around, inside the frame.
            float d = 0.0f, count = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint2 a = uint2(int2(xy) + int2(dx, dy)), b = uint2(int2(a) + shift);
                    if (any(a >= size) || any(b >= size)) continue;
                    float4 u = src[a.y * size.x + a.x], v = src[b.y * size.x + b.x];
                    if (more != 0u) {
                        u.w *= guides[a.y * size.x + a.x].z;
                        v.w *= guides[b.y * size.x + b.x].z;
                    }
                    d += apart(u.xyz, v.xyz, u.w, v.w, 0.5f, 2e-4f, 3e-6f);
                    count += 1.0f;
                }
            }
            const float invHits = pixels[j].albedo.w;
            float s = max(apart(pa, pixels[j].albedo.xyz * invHits, guides[i].x, guides[j].x, 1.2f, 0.0f, 0.006f),
                          apart(pn, pixels[j].normal.xyz * invHits, guides[i].y, guides[j].y, 1.2f, 0.0f, 0.036f));
            float g = saturate(1.0f - 0.25f * max(s * strict, d / count));
            g *= g;
            g *= g * taps[tx + 2] * taps[ty + 2];
            sum += g * src[j].xyz;
            variance += g * g * src[j].w * (more != 0u ? guides[j].z : 1.0f);
            weightSum += g;
        }
    }
    const float r = 1.0f / max(weightSum, 1e-30f);
    // Neighbours averaged before share noise, so less of it goes than the weights say.
    const float left = variance * r * r;
    dst[i] = float4(sum * r, sqrt(left * sqrt(left * p.w)) / allowed);
}

// The denoiser already resolves its input, so this pass runs only without denoising.
kernel void resolve_color(constant Config &cfg [[buffer(0)]],
                          constant float4 &settings [[buffer(1)]],
                          device const Output *pixels [[buffer(2)]],
                          device float4 *color [[buffer(3)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (any(p >= cfg.frame.xy)) return;
    uint i = p.y * cfg.frame.x + p.x;
    float hits = pixels[i].normal.w;
    color[i] = float4(pixels[i].color.xyz / max(hits, 1.0f), hits);
}
