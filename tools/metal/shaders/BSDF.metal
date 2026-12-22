// Port of Bob's opaque scattering and dielectric sampling (src/render.rt).
// Directions both point away from the surface. eval_opaque includes |n.wi|.
inline float3 cosine_sample(float3 n, float r1, float r2) {
    float3 t, b;
    onb(n, t, b);
    float phi = 2.0f * PI * r1;
    return unit(sqrt(r2) * (t * cos(phi) + b * sin(phi)) + n * sqrt(max(1.0f - r2, 0.0f)));
}

inline float fresnel_dielectric(float cos_i, float eta) {
    // eta = index of transmission / index of incidence.
    float c = saturate(cos_i);
    float st2 = (1.0f - c * c) / (eta * eta);
    if (st2 >= 1.0f) return 1.0f;
    float ct = sqrt(1.0f - st2);
    float rs = (c - eta * ct) / (c + eta * ct);
    float rp = (eta * c - ct) / (eta * c + ct);
    return 0.5f * (rs * rs + rp * rp);
}

inline float bsdf_pow5(float x) {
    float s = x * x;
    return s * s * x;
}

// Use the cross product for sin² rather than 1 - cos², which rounds to
// zero near the highlight on a highly polished surface at float precision.
inline float ggx_d(float3 n, float3 h, float a) {
    float3 v = cross(n, h);
    float ac = a * dot(n, h);
    float d = dot(v, v) + ac * ac;
    return (a * a) / (PI * d * d + 1e-30f);
}

inline float smith_g1(float nv, float a) {
    float a2 = a * a;
    return (2.0f * nv) / (nv + sqrt(a2 + (1.0f - a2) * nv * nv));
}

// Gulbrandsen's mapping from normal reflectivity and grazing tint to complex
// IOR, followed by unpolarized conductor Fresnel in the three RGB channels.
inline float3 fresnel_metal(float c, float3 reflectivity, float3 g) {
    float3 r = clamp(reflectivity, 0.0f, 0.99f);
    float3 sr = sqrt(r);
    float3 n = g * (1.0f - r) / (1.0f + r) + (1.0f - g) * (1.0f + sr) / (1.0f - sr);
    float3 k2 = max(((n + 1.0f) * (n + 1.0f) * r - (n - 1.0f) * (n - 1.0f)) / (1.0f - r), 0.0f);
    float c2 = c * c, s2 = 1.0f - c2;
    float3 t0 = n * n - k2 - s2;
    float3 ab = sqrt(t0 * t0 + 4.0f * n * n * k2);
    float3 a = sqrt(max(0.5f * (ab + t0), 0.0f));
    float3 t1 = ab + c2, t2 = 2.0f * a * c;
    float3 rs = (t1 - t2) / max(t1 + t2, 1e-30f);
    float3 t3 = c2 * ab + s2 * s2, t4 = t2 * s2;
    return 0.5f * rs * (1.0f + (t3 - t4) / max(t3 + t4, 1e-30f));
}

inline void brush_frame(float3 n, float2 bt, thread float3 &t, thread float3 &b) {
    float3 c = float3(-n.y, n.x, 0.0f);
    c.x += 0.3f * max(1.0f - length(c) * 5.0f, 0.0f);
    float3 projected = float3(bt, 0.0f) - n * dot(bt, n.xy);
    if (dot(projected, projected) > 1e-18f) c = projected;
    c -= n * dot(c, n);
    if (dot(c, c) < 1e-18f) {
        onb(n, t, b);
        return;
    }
    t = unit(c);
    b = cross(n, t);
}

inline float aniso_g1(float3 v, float nv, float3 t, float3 b, float ax, float ay) {
    float3 vv = float3(dot(v, t) * ax, dot(v, b) * ay, nv);
    return 2.0f * nv / max(nv + length(vv), 1e-30f);
}

// Share the half vector and GGX terms between the BSDF and its sampling density.
inline float3 eval_opaque(thread const Mat &m, float3 n, float3 wo, float3 wi,
                          float3 lp, thread float *pdf) {
    float nl = dot(n, wi), nv = max(dot(n, wo), 0.0f);
    if (nl <= 0.0f || m.lam) {
        float diffuse = max(nl, 0.0f) / PI;
        if (pdf) *pdf = diffuse;
        return float3(diffuse);
    }

    float3 h = unit(wo + wi);
    float vh = saturate(dot(wo, h));
    float a = m.rough * m.rough;
    float3 f0 = mix(float3(m.f0), m.base, m.metallic);
    float fw = bsdf_pow5(1.0f - vh), fc = 0.04f + 0.96f * fw;
    float3 f = mix(f0, float3(min(50.0f * max3(f0) + m.metallic, 1.0f)), fw);
    if (m.metallic > 0.0f && max3(m.edge) > 0.0f) {
        f = mix(float3(mix(m.f0, 1.0f, fw)), fresnel_metal(vh, m.base, m.edge), m.metallic);
    }

    // Only the PDF clamps the view cosine at grazing angles.
    float pdfNv = max(nv, 1e-6f);
    float dg, density;
    if (m.asp < 1.0f) {
        float3 t, b;
        brush_frame(n, m.bt, t, b);
        float ax = min(a / m.asp, 1.0f), ay = a * m.asp;
        float3 hh = float3(dot(h, t) / ax, dot(h, b) / ay, dot(n, h));
        float k = dot(hh, hh);
        float d = 1.0f / (PI * ax * ay * k * k + 1e-30f);
        density = d * aniso_g1(wo, nv, t, b, ax, ay);
        dg = density * aniso_g1(wi, nl, t, b, ax, ay);
    } else {
        float d = ggx_d(n, h, a), g = smith_g1(nv, a);
        dg = d * smith_g1(nl, a) * g;
        density = d * (nv < pdfNv ? smith_g1(pdfNv, a) : g);
    }
    float inv = 1.0f / (4.0f * nv * nl + 1e-12f);
    float3 spec = f * (dg * inv);
    if (m.metallic > 0.0f) {
        // Turquin multiple-scattering compensation for rough metals.
        float r = m.rough;
        float3 q = float3(2.297f, -4.639f, 2.77f)
                  + nv * (float3(-5.805f, 16.53f, -10.374f) + nv * float3(2.597f, -8.45f, 5.775f));
        float e = clamp(1.0f - r * r * (q.x + r * (q.y + r * q.z)), 0.25f, 1.0f);
        spec *= 1.0f + f0 * (1.0f / e - 1.0f);
    }
    float3 kd = (1.0f - f) * (1.0f - m.metallic);
    // Fuzz: Estevez and Kulla's distribution, alpha 0.5.
    float nh = saturate(dot(n, h));
    float fuzz = 0.45f * m.sheen * (1.0f - nh * nh) / (nl + nv - nl * nv);
    float3 diff = (m.base * kd + mix(m.base, float3(1.0f), 0.1f) * fuzz) / PI;
    float3 result = (diff + spec) * nl;
    float specPdf = lp.y * density;
    if (m.clearcoat > 0.0f) {
        float ac = m.cc_a;
        float dc = ggx_d(n, h, ac), gc = smith_g1(nv, ac);
        float dgc = dc * smith_g1(nl, ac) * gc;
        specPdf += lp.z * dc * (nv < pdfNv ? smith_g1(pdfNv, ac) : gc);
        result = result * (1.0f - fc * m.clearcoat) + m.clearcoat * fc * dgc * inv * nl;
    }
    if (pdf) *pdf = lp.x * nl / PI + specPdf / (4.0f * pdfNv);
    return nv > 0.0f ? result : float3(0);
}

// Diffuse, specular and clearcoat sampling probabilities.
inline float3 lobe_probs(thread const Mat &m, float nv) {
    if (m.lam) return float3(1.0f, 0.0f, 0.0f);
    float f0 = lum(mix(float3(m.f0), m.base, m.metallic));
    float fw = bsdf_pow5(1.0f - saturate(nv));
    float ws = f0 + (1.0f - f0) * fw;
    float wd = (1.0f - m.metallic) * lum(m.base);
    float wc = m.clearcoat * (0.04f + 0.96f * fw);
    float inv = 1.0f / (ws + wd + wc + 1e-6f);
    float ps = clamp(ws * inv, 0.1f, 0.95f);
    float pc = m.clearcoat > 0.0f ? clamp(wc * inv, 0.05f, 0.5f) : 0.0f;
    return float3(max(1.0f - ps - pc, 0.0f), ps, pc);
}

inline float3 ggx_sample_vndf(float3 n, float3 t, float3 b, float3 wo,
                              float ax, float ay, float u1, float u2) {
    float3 vh = unit(float3(ax * dot(wo, t), ay * dot(wo, b), max(dot(n, wo), 1e-6f)));
    float l2 = dot(vh.xy, vh.xy);
    float3 t1 = l2 > 0.0f ? float3(-vh.y, vh.x, 0.0f) * rsqrt(l2) : float3(1.0f, 0.0f, 0.0f);
    float3 t2 = cross(vh, t1);
    // Keep the angle in [-pi, pi]. Negating the radius cancels the half turn.
    float r = -sqrt(u1), phi = fma(2.0f * PI, u2, -PI);
    float p1 = r * cos(phi);
    float s = 0.5f * (1.0f + vh.z);
    float p2 = mix(sqrt(max(1.0f - p1 * p1, 0.0f)), r * sin(phi), s);
    float3 nh = t1 * p1 + t2 * p2 + vh * sqrt(max(1.0f - p1 * p1 - p2 * p2, 0.0f));
    return unit(t * (ax * nh.x) + b * (ay * nh.y) + n * max(nh.z, 0.0f));
}

inline float3 sample_specular(thread const Mat &m, float3 n, float3 wo, bool coat, float u1, float u2) {
    float3 t, b;
    float ax = coat ? m.cc_a : m.rough * m.rough;
    float ay = ax;
    if (!coat && m.asp < 1.0f) {
        brush_frame(n, m.bt, t, b);
        ax = min(ax / m.asp, 1.0f);
        ay *= m.asp;
    } else {
        onb(n, t, b);
    }
    float3 h = ggx_sample_vndf(n, t, b, wo, ax, ay, u1, u2);
    return unit(h * (2.0f * dot(wo, h)) - wo);
}

inline float power_heuristic(float a, float b) {
    // The densities of distant mesh emitters can overflow when squared.
    float scale = max(a, b);
    if (scale <= 0.0f) return 1.0f;
    float r = min(a, b) / scale;
    float r2 = r * r;
    return (a >= b ? 1.0f : r2) / (1.0f + r2);
}
