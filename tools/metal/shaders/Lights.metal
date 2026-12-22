// Port of Bob's analytic lights, sky and environment sampling (src/render.rt).
// LightSample.radiance already includes division by the solid-angle density.
// A zero density marks a delta light. Rejected samples have a zero direction.

// How bright an area light is at uv, each -1 to 1 across it, 1 on average. A softbox fades to its
// edges, a window has bars as well.
inline float light_shape(const device Light &l, float2 uv) {
    if (l.shape.w == 0.0f) return 1.0f;
    float2 f = 1.0f - uv*uv*uv*uv;
    float k = 1.5625f * f.x * f.y;
    if (l.shape.w == 1.0f) return k;
    return min(abs(uv.x), abs(uv.y)) < 0.05f ? 0.05f*k : 1.13f*k;
}

inline LightSample sample_light(const device Light &l, float3 p, thread Rng &rng) {
    uint kind = uint(l.pos.w);
    if (kind == 3u) {
        bool delta = l.bitangent.w == 0.0f;
        float2 u = rng.pair(delta);
        if (delta) return {-unit(l.dir.xyz), 1e30f, l.color.xyz * l.color.w, 0.0f};
        float q = u.x * l.bitangent.w;
        float r = sqrt(max(0.0f, q * (2.0f - q)));
        float phi = 2.0f * PI * u.y;
        float3 wi = unit(r * (l.tangent.xyz * cos(phi) + l.bitangent.xyz * sin(phi))
                         - l.dir.xyz * (1.0f - q));
        return {wi, 1e30f, l.color.xyz * l.color.w, l.shape.w};
    }
    if (kind == 2u) {
        float width = l.dir.w, height = l.shape.z;
        float u = (rng.f() - 0.5f) * width;
        float v = (rng.f() - 0.5f) * height;
        float3 d = (l.pos.xyz - p) + l.tangent.xyz * u + l.bitangent.xyz * v;
        float dist2 = dot(d, d);
        if (dist2 < 1e-18f) return {};
        float dist = sqrt(dist2);
        float3 wi = d / dist;
        float cosine = -dot(wi, l.dir.xyz);
        if (cosine <= 1e-6f) return {};
        float pdf = dist2 / (cosine * width * height);
        return {wi, dist * (1.0f - 1e-6f) - 1e-6f, l.le.xyz * light_shape(l, 2.0f*float2(u/width, v/height)) / pdf, pdf};
    }

    // Only consume the two point-source samples when soft shadows are requested.
    float3 d = l.pos.xyz - p;
    if (l.tangent.w > 0.0f) {
        float z = 2.0f * rng.f() - 1.0f;
        float phi = 2.0f * PI * rng.f();
        float r = sqrt(max(0.0f, 1.0f - z*z));
        d += l.tangent.w * float3(r * cos(phi), r * sin(phi), z);
    }
    float dist2 = max(dot(d, d), 1e-8f);
    float dist = sqrt(dist2);
    float3 wi = d / dist;
    float intensity = l.color.w / (4.0f * PI * dist2);
    if (kind == 1u) {
        float3 delta = wi + l.dir.xyz;
        // Inside Bob's distance clamp wi is shorter than one.
        float chord2 = dist2 == 1e-8f ? 2.0f * (1.0f + dot(wi, l.dir.xyz)) : dot(delta, delta);
        float margin = l.shape.x - chord2;
        if (margin <= 0.0f) return {};
        float s = saturate(margin * l.shape.y);
        intensity *= s * s * (3.0f - 2.0f * s);
    }
    return {wi, dist - 1e-4f, l.color.xyz * intensity, 0.0f};
}

// About how much light a source sends to p on a surface that faces n, or that takes light from all
// round, with nothing in the way: never 0 where sample_light and the surface could give some.
inline float light_guess(const device Light &l, float3 p, float3 n, bool round) {
    uint kind = uint(l.pos.w);
    float bright = l.color.x + l.color.y + l.color.z;
    if (kind == 3u) return bright * l.color.w * (round ? 1.0f : saturate(sqrt(2.0f * l.bitangent.w) - dot(n, l.dir.xyz)));
    float3 d = l.pos.xyz - p;
    float reach = l.tangent.w;
    float power = l.color.w * bright / (4.0f * PI);
    if (kind == 2u) {
        // All of it shines to one side of its plane.
        float cosine = -dot(d, l.dir.xyz);
        if (cosine <= 0.0f) return 0.0f;
        reach = 0.5f * length(float2(l.dir.w, l.shape.z));
        power = (l.le.x + l.le.y + l.le.z) * l.dir.w * l.shape.z * (cosine + 0.1f*reach) / sqrt(dot(d, d) + reach*reach);
    }
    float dist2 = max(dot(d, d), 1e-8f) + reach*reach, dist = sqrt(dist2);
    if (kind == 1u) {
        float s = saturate((-dot(d, l.dir.xyz) / dist - l.shape.x) / max(l.shape.y - l.shape.x, 1e-6f));
        power *= 0.02f + s;
    }
    return power / dist2 * (round ? 1.0f : saturate((dot(n, d) + reach) / dist));
}

// For MIS when a BSDF ray hits a source, return the competing light PDF.
// The radiance is l.le.xyz times `shape`, and the caller handles camera visibility.
inline float hit_light(const device Light &l, float3 o, float3 d, float tmax, float seg_t, thread float &shape) {
    shape = 1.0f;
    uint kind = uint(l.pos.w);
    if (kind == 2u) {
        float dn = dot(d, l.dir.xyz);
        if (dn >= -1e-9f) return 0.0f;
        float3 toLight = l.pos.xyz - o;
        float t = dot(toLight, l.dir.xyz) / dn;
        if (t <= 1e-6f || t >= tmax) return 0.0f;
        float3 q = d * t - toLight;
        float width = l.dir.w, height = l.shape.z;
        float2 uv = float2(dot(q, l.tangent.xyz) / width, dot(q, l.bitangent.xyz) / height) * 2.0f;
        if (abs(uv.x) > 1.0f || abs(uv.y) > 1.0f) return 0.0f;
        shape = light_shape(l, uv);
        float dist = t + seg_t;
        return dist * dist / (-dn * width * height);
    }
    if (kind == 3u && tmax >= 1e29f) {
        float3 delta = d + l.dir.xyz;
        if (dot(delta, delta) < 2.0f * l.bitangent.w) return l.shape.w;
    }
    return 0.0f;
}

inline float3 sky_tr(constant World &w, float z, float k) {
    float elevation = max(z, 0.0f) * 800.0f;
    float airMass = 1601.0f / (sqrt(elevation * elevation + 1601.0f) + elevation);
    float3 scatter = float3(0.046f, 0.108f, 0.265f) + 0.023f * w.horizon.w;
    return exp(-airMass * (scatter * k + float3(0.03f, 0.035f, 0.002f)));
}

inline float3 sky(constant World &w, float3 d) {
    float z = d.z;
    float3 glow = w.glow.xyz * exp(-max(0.0f, z) / max(1e-3f, w.glow.w));
    if (w.horizon.w > 0.0f) {
        float3 s = w.sun.xyz;
        float cg = dot(d, s);
        float mie = 0.021f * w.horizon.w;
        float hg = 1.5776f - 1.52f * cg;
        float pm = mie * 0.0337f / (hg * sqrt(hg));
        float3 rayleigh = float3(0.046f, 0.108f, 0.265f);
        float3 scatter = rayleigh * (0.0597f * (1.0f + cg * cg)) + pm;
        float3 extinction = rayleigh + mie * 1.1f;
        float3 tv = sky_tr(w, z, 1.0f);
        float k = 1.0f - saturate(z);
        float3 ts = sky_tr(w, s.z, k*k*k*k) + w.indirect.xyz;
        float3 c = (scatter / extinction) * (1.0f - tv) * ts * w.sun.w;
        return mix(c, w.bottom.xyz * lum(c), sqrt(max(-z, 0.0f))) + glow;
    }
    float3 c = z >= 0.0f ? mix(w.horizon.xyz, w.top.xyz, pow(z, 0.6f))
                         : mix(w.horizon.xyz, w.bottom.xyz, pow(-z, 0.4f));
    c = c * w.top.w + glow;
    if (all(w.room.xyz == 0.0f)) return c;
    // A room with its window toward `room`: light and cool there, dark and warm on the far side.
    float t = 0.5f + 0.5f*dot(d, w.room.xyz);
    float v = mat_noise(d*float3(2.5f, 2.5f, 5.0f) + 7.3f).w;
    return c * mix(float3(0.12f, 0.09f, 0.07f), float3(2.2f, 2.15f, 2.1f), t*t*t) * (0.2f + 1.6f*v*v);
}

// Lat-long coordinates in texel units, horizontal seam wrapped. Using atan2
// for elevation preserves angular precision when d.z rounds to +/-1.
inline float2 env_pixel(constant World &w, float3 d) {
    float r = length(d.xy);
    float phi = r > 0.0f ? atan2(d.y, d.x) : 0.0f;
    float u = 0.5f - (phi - w.hdri.x) / (2.0f * PI);
    float v = atan2(r, d.z) / PI;
    return float2(fract(u), saturate(v)) * float2(w.image.xy);
}

inline float3 environment(constant World &w, float2 pixel, const device float4 *pixels) {
    float2 pos = pixel - 0.5f;
    pos.y = clamp(pos.y, 0.0f, float(w.image.y - 1u));
    float2 t = fract(pos);
    uint x0 = pos.x < 0.0f ? w.image.x - 1u : uint(pos.x);
    uint x1 = x0 + 1u == w.image.x ? 0u : x0 + 1u;
    uint row0 = w.image.z + uint(pos.y) * w.image.x;
    uint row1 = w.image.z + min(uint(pos.y) + 1u, w.image.y - 1u) * w.image.x;
    float3 a = mix(pixels[row0 + x0].xyz, pixels[row0 + x1].xyz, t.x);
    float3 b = mix(pixels[row1 + x0].xyz, pixels[row1 + x1].xyz, t.x);
    return mix(a, b, t.y) * w.top.w;
}

// Recover Bob's texel weight directly. Differencing rounded CDFs loses dim texels.
inline float env_pdf(constant World &w, uint2 xy, float sinTheta, const device float4 *pixels) {
    float3 c = pixels[w.image.z + xy.y * w.image.x + xy.x].xyz;
    float row = sin(PI * (float(xy.y) + 0.5f) / float(w.image.y));
    float weight = max(lum(c), 0.0f) * row + 1e-9f;
    return weight * as_type<float>(w.image.w) / max(sinTheta, 1e-6f);
}

inline LightSample sample_env(constant World &w, thread Rng &rng, const device float4 *pixels) {
    uint i = sample_cdf(pixels + w.image.z, w.image.x * w.image.y, rng.draw());
    uint2 xy(i % w.image.x, i / w.image.x);
    float2 pixel = float2(xy) + rng.pair();
    float theta = PI * pixel.y / float(w.image.y);
    float phi = (0.5f - pixel.x / float(w.image.x)) * (2.0f * PI) + w.hdri.x;
    float r = sin(theta);
    float3 wi(r * cos(phi), r * sin(phi), cos(theta));
    float pdf = env_pdf(w, xy, r, pixels);
    if (pdf <= 0.0f) return {};
    return {wi, 1e30f, environment(w, pixel, pixels) / pdf, pdf};
}

// How much fog, this thick and thinning out this high up, a ray meets on its first t metres.
inline float murk(float thick, float high, float3 o, float3 d, float t) {
    if (high <= 0.0f) return thick * t;
    // Integrate from the lower endpoint. This keeps exp(-a) bounded
    // even for downward rays that never encounter geometry.
    float lowerZ = o.z + min(d.z, 0.0f) * t;
    float a = abs(d.z) * t / high;
    float integral = a < 1e-3f ? t * (1.0f - 0.5f * a + a*a / 6.0f)
                              : (1.0f - exp(-a)) * high / abs(d.z);
    return thick * integral * exp(clamp(-lowerZ / high, -80.0f, 80.0f));
}

inline void fog(constant World &w, float3 o, float3 d, float tmax,
                thread float3 &radiance, thread float3 &beta) {
    if (w.bottom.w <= 0.0f) return;
    float depth = w.bottom.w * tmax;
    if (w.fog.w > 0.0f) {
        // Apply Bob's exponent cutoff before integrating from the lower endpoint.
        float h = w.fog.w;
        float delta = max(d.z * tmax / h, -700.0f);
        float a = abs(delta);
        float integral = a < 1e-3f ? tmax * (1.0f - 0.5f * a + a*a / 6.0f)
                                  : (1.0f - exp(-a)) * (tmax / a);
        depth = w.bottom.w * integral * exp(clamp(-o.z / h - min(delta, 0.0f), -80.0f, 80.0f));
    }
    // Thin fog can scatter visible light even when exp(-depth) rounds to one.
    float tr, opacity;
    if (depth < 1e-3f) {
        opacity = depth * (1.0f - 0.5f * depth);
        tr = 1.0f - opacity;
    } else {
        tr = exp(-min(80.0f, depth));
        opacity = 1.0f - tr;
    }
    float3 color = w.horizon.w > 0.0f ? sky(w, unit(float3(d.xy, max(d.z, 0.03f))))
                                      : w.fog.xyz;
    radiance += beta * color * opacity;
    beta *= tr < 1e-4f ? 0.0f : tr;
}
