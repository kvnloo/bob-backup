// Port of Bob's path integrator. Each thread accumulates a bounded batch of
// samples for one pixel. All BSDFs and area densities use solid-angle PDFs.
inline float3 limit_energy(float3 v, float cap) {
    float peak = max3(v);
    return cap > 0.0f && peak > cap ? v * (cap / peak) : v;
}

// Evaluate patterns in the original frame, then return shading directions to world space.
inline Mat material_at(const thread Scene &sc, const device RawMat &raw, float3 p, float3 local, thread float3 &n,
                       uint tri, float3 d, float fp, float pix, float footprint) {
    bool rest = raw.detail.x != 0.0f;
    Sheet sheet;
    sheet.at = sheet.u = sheet.v = 0.0f;
    if (!rest && raw.pattern.w >= 0.0f) return eval_material(raw, p, local, local, n, d, float4(d.xy,0,1e-9f), fp, footprint, sc.info, sc.pixels, sheet, sc.cfg->origin.xyz);
    const device float4 *v = sc.vertices + 3u * tri;
    const device float4 *r = sc.edges + 3u * (as_type<uint>(sc.attrs[tri].n1.w) & 0x7fffffffu);
    float3 e1 = v[1].xyz - v[0].xyz, e2 = v[2].xyz - v[0].xyz, q = p - v[0].xyz;
    float3 z = cross(e1, e2);
    float area = max(dot(z, z), 1e-30f);
    float2 uv = float2(dot(cross(q, e2), z), dot(cross(e1, q), z)) / area;
    if (raw.pattern.w < 0.0f) {
        // Pictures on by UVs: Ctx::uv in render.rt.
        const device float4 *t = r;
        r += 3;
        float3 at = t[0].xyz, s1 = t[1].xyz - at, s2 = t[2].xyz - at;
        if (at.z * t[1].z * t[2].z > 0.0f) {
            float turn = s1.x*s2.y - s2.x*s1.y;
            float3 u = e1*s2.y - e2*s1.y, v = e2*s1.x - e1*s2.x;
            sheet.at = at + s1*uv.x + s2*uv.y;
            sheet.at.z = max(pix * abs(turn) / max(min(length(u), length(v)), 1e-30f), 1e-9f);
            // Where all of a triangle has one colour, turn is 0; match CPU V3::norm().
            sheet.u = unit_or_z(turn < 0.0f ? -u : u);
            sheet.v = unit_or_z(turn < 0.0f ? -v : v);
        }
    }
    if (!rest) return eval_material(raw, p, local, local, n, d, float4(d.xy,0,1e-9f), fp, footprint, sc.info, sc.pixels, sheet, sc.cfg->origin.xyz);
    float3 a = r[0].xyz, r1 = r[1].xyz - a, r2 = r[2].xyz - a;
    float3x3 from = transpose(triangle_frame(e1, e2)), to = triangle_frame(r1, r2);
    n = to * (from * n);
    sheet.u = to * (from * sheet.u);
    sheet.v = to * (from * sheet.v);
    float3 restLocal = a + r1*uv.x + r2*uv.y;
    float3 restDir = to * (from * d);
    Mat m = eval_material(raw, raw.tex.xyz + restLocal, restLocal, restLocal, n, restDir, float4(restDir.xy,0,1e-9f), fp, footprint, sc.info, sc.pixels, sheet, float3(0));
    n = transpose(from) * (transpose(to) * n);
    if (raw.images.w) m.bt = transpose(from) * (transpose(to) * m.bt);
    return m;
}

inline LightSample emissive_sample(const thread Scene &sc, const thread Hit &s, float eps,
                                   thread Rng &rng, thread uint &target) {
    float total = sc.cfg->params.w;
    Emitter e = sc.emitters[sample_cdf(sc.emitters, sc.cfg->counts.z, rng.draw())];
    const device float4 *v = sc.vertices + e.tri * 3u;
    float u = sqrt(rng.f());
    float r = rng.f();
    // Sample relative to the hit so a large translation cannot round away the offset.
    float3 e1 = v[1].xyz - v[0].xyz, e2 = v[2].xyz - v[0].xyz;
    float3 offset = e1 * (u * (1.0f - r)) + e2 * (u * r);
    float3 dv = (v[0].xyz - s.p) + offset;
    float dsq = dot(dv,dv);
    if (dsq < 1e-12f) return {};
    float dist = sqrt(dsq);
    float3 wi = dv / dist;
    float3 ng = sc.attrs[e.tri].plane.xyz;
    float co = -dot(ng,wi);
    if (co <= 1e-6f) return {};
    // The shadow offset can move the emitter just inside the shadow segment.
    // Test in offset space before the two distances round to the same float.
    float shift = -dot(ng, s.ng) * eps;
    float height = -dot(ng, dv);
    if (shift <= height * 1e-5f) {
        target = e.tri;
    } else if (sc.cfg->options.z && shift < height - 1e-7f * co) {
        float3 hit = offset + (s.ng * eps - dv * (shift / height));
        float a = dot(cross(hit, e2), ng), b = dot(cross(e1, hit), ng);
        if (a > 0.0f && b > 0.0f && a + b < dot(cross(e1, e2), ng)) return {};
    }
    float pdf = e.lum * dsq / (total * co);
    const device RawMat &raw = sc.materials[e.mat];
    float3 le = raw.emission.xyz;
    if (raw.images.x || raw.pattern.x == SH_WINDOWS || (raw.pattern.x != 0.0f && raw.emission.w > 0.0f)) {
        float3 n = ng;
        le = material_at(sc, raw, v[0].xyz + offset, (v[0].xyz - raw.tex.xyz) + offset, n, e.tri, wi, 1000.0f, 0.0f, 0.0f).emit;
        if (all(le == 0.0f)) return {};
    }
    return {wi, dist * (1.0f - 1e-5f), le / pdf, pdf};
}

// The light of one source on the surface, if nothing is in the way along wi up to dist.
inline float3 direct_sample(const thread Scene &sc, const thread Mat &m, const thread Hit &s,
                            float eps, float3 n, float3 wo, float3 probs,
                            thread Rng &rng, uint index, thread float3 &wi, thread float &dist, thread uint &target) {
    LightSample ls;
    if (index < sc.cfg->counts.y) {
        ls = sample_light(sc.lights[index], s.p, rng);
    } else if (index == sc.cfg->counts.y && sc.cfg->world.image.x != 0u) {
        ls = sample_env(sc.cfg->world, rng, sc.pixels);
    } else {
        ls = emissive_sample(sc,s,eps,rng,target);
    }
    wi = ls.wi;
    dist = ls.dist;
#ifdef BOB_FUR
    // Light reaches a strand from all round, and no way that it scatters has a density.
    if (m.strand) return ls.dist > 0.0f ? strand_light(m, wo, ls.wi) * ls.radiance : float3(0.0f);
#endif
    // A light inside the shadow offset still illuminates the surface.
    if (dot(ls.wi,s.ng) <= 0.0f) return 0.0f;
    float pdf;
    float3 f = eval_opaque(m, n, wo, ls.wi, probs, ls.pdf > 0.0f ? &pdf : nullptr);
    if (max3(f) <= 0.0f) return 0.0f;
    float weight = ls.pdf > 0.0f ? power_heuristic(ls.pdf, pdf) : 1.0f;
    return f * ls.radiance * weight;
}

// What a light may give at p, against the others. In a surface that shines, what it mirrors counts more.
inline float light_share(const device Light &l, const thread Mat &m, float3 p, float3 n, float3 wo) {
#ifdef BOB_FUR
    if (m.strand) return light_guess(l, p, n, true);
#endif
    float share = light_guess(l, p, n, false);
    if (m.lam || m.rough > 0.4f || share <= 0.0f) return share;
    float3 wi = uint(l.pos.w) == 3u ? -l.dir.xyz : unit(l.pos.xyz - p);
    return share * (1.0f + 3.0f * max3(eval_opaque(m, n, wo, wi, float3(0), nullptr)) / max(dot(n, wi), 0.05f));
}

inline float3 sample_diffuse(float3 n, thread Rng &rng) {
    float2 r = rng.pair();
    return cosine_sample(n,r.x,r.y);
}

// Random-walk subsurface scattering, with a different mean free path per channel.
inline bool scatter(const thread Scene &sc, const device RawMat &raw, thread Mat &m,
                    thread Hit &s, thread float &eps, thread float3 &n, thread float3 &wo,
                    thread float3 &beta, thread Rng &rng) {
    float weight = raw.fx.w * (1.0f - m.metallic);
    if (rng.f() >= 0.5f * weight) {
        m.base *= 1.0f - weight;
        beta /= 1.0f - 0.5f * weight;
        return true;
    }
    float3 alb = max3(raw.sssColor.xyz) > 0.0f ? raw.sssColor.xyz : m.base;
    float3 a = clamp(alb, 0.0f, 0.999f);
    float3 extinction = raw.sssExtinction.xyz;
    float3 sigma = extinction * (1.0f - exp(a * (-5.09406f + a * (2.61188f - a * 4.31805f))));
    // Match walk() in render.rt: refract the incoming diffuse sample into the critical cone.
    float3 w = (1.0f - fresnel_dielectric(dot(n,wo),m.ior)) / (0.8f + 0.2f * saturate(alb));
    float2 r = rng.pair();
    float3 d = cosine_sample(-s.ng, r.x, r.y / (m.ior * m.ior));
    float3 o = s.p - s.ng*eps;
    for (uint i = 0; i < 256; ++i) {
        uint k = min(uint(rng.f()*3.0f),2u);
        float dist = -log(1.0f - rng.f()) / extinction[k];
        Hit exit;
        bool hit = surface(sc, o, d, dist, exit);
        float3 tr = exp(-extinction * (hit ? exit.t : dist));
        if (hit) {
            beta *= w * tr * (6.0f / max(tr.x + tr.y + tr.z,1e-30f));
            s = exit;
            eps = epsilon_at(s.p + sc.cfg->origin.xyz);
            s.ng = -s.ng;
            s.n = n = wo = -s.n;
            m.lam = true;
            return true;
        }
        float3 pd = extinction * tr;
        w *= sigma * tr * (3.0f / max(pd.x + pd.y + pd.z,1e-30f));
        o += d * dist;
        float z = 1.0f - 2.0f * rng.f();
        float r = sqrt(max(1.0f-z*z, 0.0f));
        float angle = 2.0f * PI * rng.f();
        d = float3(r*cos(angle), r*sin(angle), z);
    }
    return false;
}

#ifdef BOB_AIR
#include "../../gpu/air.h"
#endif

struct Branch {
    float3 origin, direction, weight, extinction;
    uint bounce, source;
};

// One path of a sample: the segment it is on, what it has gathered, and how many side ways it left for later.
struct Path {
    float3 cameraDelta;
    uint4 screen;
    uint2 disk;
    float3 o, d, L, beta, tint, extinction, albedo, normal;
    float pdf, blur, travel;
    float seg;          // how far along the ray the cutouts it has passed reach
    uint passes;        // and how many those were
    uint bounce, queued, splits, source;
    bool guide, opaque;
    bool missed;        // nothing but a transparent background in this sample
#ifdef BOB_FUR
    bool fur, coat;     // the last thing met was a strand, and the first
    uint more;          // strands met: light coats are light by what goes from strand to strand
#endif
#ifdef BOB_AIR
    float far;          // how far off the first thing met is, below 0 where fog hides it
    float flake;        // how far along the first ray a flake is, 0: there is none
#endif
    Branch split;       // the last of those
};

inline void path_start(thread Path &path, float3 o, float3 d) {
    path.o = o;
    path.d = d;
    path.L = path.extinction = path.albedo = path.normal = 0.0f;
    path.beta = path.tint = 1.0f;
    path.pdf = path.blur = path.travel = path.seg = 0.0f;
    path.passes = path.bounce = path.queued = path.splits = 0u;
    path.source = 0xffffffffu;
    path.guide = true;
    path.opaque = path.missed = false;
#ifdef BOB_FUR
    path.fur = path.coat = false;
    path.more = 0u;
#endif
#ifdef BOB_AIR
    path.far = -1.0f;
    path.flake = 0.0f;
#endif
}

// Follows the path to the next surface. False where there is none and this way ends.
inline bool path_hit(const thread Scene &sc, thread Path &path, thread Hit &s, thread Rng &rng) {
    constant Config &cfg = *sc.cfg;
    thread float3 &o = path.o, &d = path.d, &L = path.L, &beta = path.beta, &tint = path.tint;
    thread float3 &extinction = path.extinction, &albedo = path.albedo, &normal = path.normal;
    float pdf = path.pdf, blur = path.blur, seg = path.seg;
    uint bounce = path.bounce;
    bool guide = path.guide, opaque = path.opaque;
#ifdef BOB_AIR
    bool found = path.flake > 0.0f || surface(sc, o, d, 1e30f, s, seg + 1e-7f, path.source);
    if (path.flake > 0.0f) air_hit(sc, o, d, path.flake, s);
    path.flake = 0.0f;
#else
    bool found = surface(sc, o, d, 1e30f, s, seg + 1e-7f, path.source);
#endif
    float dist = found ? s.t - seg : 1e30f;
    float3 start = o + d * seg;
    if (any(extinction != 0.0f)) beta *= exp(-extinction * dist);
    if (cfg.world.bottom.w > 0.0f) {
#ifdef BOB_AIR
        air_fog(sc, start, d, dist, bounce == 0u, rng, L, beta);
#else
        fog(cfg.world, start + cfg.origin.xyz, d, dist, L, beta);
#endif
        if (max3(beta) <= 0.0f) return false;
    }
    if (found && cfg.world.hdri.w > 0.0f && s.mat == cfg.counts.x) {
        // The default ground runs out into the colour of the studio's backdrop.
        float2 p = (o + d * s.t).xy - cfg.world.hdri.yz;
        float r = length(p) / cfg.world.hdri.w;
        float k = smoothstep(0.5f, 3.25f, r);
        float3 glow = all(cfg.world.room.xyz == 0.0f)
            ? mix(float3(0.55f), cfg.world.horizon.xyz, smoothstep(2.5f, 12.0f, r))
            : sky(cfg.world, unit(float3(p, 0.0f)));
        // The part sees less of the backdrop than the camera does.
        L += beta * glow * ((blur > 0.0f ? 0.5f*k : k) * cfg.world.top.w);
        beta *= 1.0f - k;
    }
    float cap = bounce >= 2 ? cfg.params.y : 0.0f;
    bool counted = opaque && pdf == 0.0f;
    if (!counted) {
        for (uint i = 0; i < cfg.counts.y; ++i) {
            const device Light &lt = sc.lights[i];
            if (bounce == 0 && lt.le.w == 0.0f) continue;
            float shape;
            float lpdf = hit_light(lt,start,d,dist,seg,shape);
            if (lpdf > 0.0f) {
                float w = pdf > 0.0f ? power_heuristic(pdf,lpdf) : 1.0f;
                L += limit_energy(beta * lt.le.xyz * (shape * w), cap);
            }
        }
    }
    if (!found) {
#ifdef BOB_AIR
        if (bounce == 0u) path.far = 1e30f;
#endif
        // Cutouts keep bounce at zero. Reflected and refracted sky still lights the object.
        if (bounce == 0 && cfg.options.w != 0u) {
            path.missed = true;
            return false;
        }
        bool hdr = cfg.world.image.x > 0u;
        bool addSky = !hdr || !counted;
        if (!addSky && !guide) return false;
        float2 pixel = hdr ? env_pixel(cfg.world, d) : float2(0);
        float3 skyColor = hdr ? environment(cfg.world, pixel, sc.pixels) : sky(cfg.world, d);
        if (!hdr && cfg.world.hdri.w > 0.0f && blur > 0.0f) skyColor *= 0.5f;
        if (addSky) {
            float w = 1.0f;
            if (hdr && pdf > 0.0f) {
                uint2 xy = min(uint2(pixel), cfg.world.image.xy - 1u);
                w = power_heuristic(pdf, env_pdf(cfg.world, xy, length(d.xy), sc.pixels));
            }
            L += limit_energy(beta * skyColor * w, cap);
        }
        if (guide) {
            albedo = tint * skyColor;
            normal = -d;
        }
        return false;
    }
    path.travel += dist;
    return true;
}

// Goes on from the surface it met. False where this way ends.
inline bool path_shade(const thread Scene &sc, thread Path &path, thread Hit &s, thread Rng &rng) {
    constant Config &cfg = *sc.cfg;
    thread float3 &o = path.o, &d = path.d, &L = path.L, &beta = path.beta, &tint = path.tint;
    thread float3 &extinction = path.extinction, &albedo = path.albedo, &normal = path.normal;
    thread float &pdf = path.pdf, &blur = path.blur, &travel = path.travel, &seg = path.seg;
    thread uint &passes = path.passes, &bounce = path.bounce, &queued = path.queued, &splits = path.splits;
    thread bool &guide = path.guide, &opaque = path.opaque;
    uint nSamples = cfg.counts.y + uint(cfg.world.image.x > 0) + uint(cfg.counts.z > 0);
    float cap = bounce >= 2 ? cfg.params.y : 0.0f;
    bool counted = opaque && pdf == 0.0f;
    const device RawMat &raw = sc.materials[s.mat];
    float3 n = s.n;
    float fp = travel * cfg.params.z * (1.0f + 300.0f * blur);
    uint most = cfg.frame.w;
    // Keep the pixel offset separate until the ground shadow ray starts.
    if (s.tri == 0xffffffffu && bounce == 0 && cfg.forwardLow.w != 0.0f) {
        float t = cfg.forwardLow.w / (cfg.forward.z + path.cameraDelta.z);
        s.p.xy = fma(cfg.forward.xy, float2(t), o.xy) + t * path.cameraDelta.xy;
    }
    float eps = epsilon_at(s.p + cfg.origin.xyz);
    if (!cfg.options.z && raw.sssColor.w > 0.0f &&
        (raw.color.w == 0.0f || rng.draw() > as_type<uint>(raw.sssExtinction.w))) {
        if (++passes > 64) return false;
        seg = max(s.t + eps, as_type<float>(as_type<uint>(s.t) + 1u));
        return true;
    }
    Mat m;
#ifdef BOB_FUR
    if (s.strand) {
        m = strand_material(sc, s);
        s.tri = 0xffffffffu; // A strand index cannot identify a mesh face.
    } else
#endif
    {
        float3 point = s.p;
        // Refine the texture lookup on the triangle plane without moving the next ray.
        if (raw.images.z && s.tri != 0xffffffffu) {
            float3 offset = bounce == 0 ? cfg.posLow.xyz : float3(0);
            float residual = dot(s.ng, sc.vertices[3u*s.tri].xyz - s.p - offset);
            float slope = dot(s.ng, d);
            if (abs(residual) < eps * abs(slope))
                point += fma(d, float3(residual / slope), offset);
        }
        // A rounded edge can sample the opposite tile if a flat coordinate rounds below zero.
        if (raw.images.x && s.tri != 0xffffffffu && any(n != s.ng)) {
            bool3 flat = s.ng.yzx == 0.0f && s.ng.zxy == 0.0f;
            if (any(flat)) point = select(point, sc.vertices[3u*s.tri].xyz, flat);
        }
        float3 local = point - raw.tex.xyz;
        if (raw.fx.x != 0.0f && s.tri != 0xffffffffu) {
            // Cutouts advance the minimum distance but keep the original ray origin.
            local = select(s.p - raw.tex.xyz, fma(d, float3(s.t), o - raw.tex.xyz), abs(raw.tex.xyz) > s.t);
            local += (bounce == 0 ? cfg.posLow.xyz : float3(0)) - raw.texLow.xyz;
            if (raw.pattern.x != 0.0f) {
                float4 plane = sc.attrs[s.tri].plane;
                float residual = plane.w - dot(plane.xyz, local);
                float slope = dot(plane.xyz, d);
                if (abs(slope) > 1e-5f) local += d * (residual / slope);
            }
        }

        float3 pattern = local;
        float4 view = float4(d.xy, 0, 1e-9f);
        constant Ground *ground = nullptr;
        if (s.tri == 0xffffffffu && cfg.ground.phase.w != 0.0f) {
            ground = &cfg.ground;
            float4 proj = cfg.ground.projection;
            if (bounce != 0) {
                pattern = float3(fma(d.xy, float2(s.t), (o.xy - cfg.pos.xy) - proj.xy), 0);
            } else if (proj.w != 0.0f) {
                // Subtract the centre ray analytically before projecting the pixel.
                float3 v = path.cameraDelta * cfg.pos.w;
                float2 shift = v.xy - cfg.forward.xy * (v.z / proj.w);
                pattern = float3(shift * (proj.z / (proj.w + v.z)), 0);
            } else {
                float3 lens = cfg.forward.w > 0.0f || cfg.right.w > 0.0f ? path.cameraDelta : float3(0);
                pattern = float3(lens.xy + d.xy * ((proj.z - lens.z) / d.z), 0);
            }
            if (bounce == 0 && raw.pattern.x == SH_RIPPLE && raw.pattern.y > 0.0f) {
                view = ripple_view(cfg, path.screen, path.disk, d);
            }
        }
        float footprint = blur > 0.0f || (opaque && !guide) ? travel * cfg.params.z * (1.0f + 30.0f * blur) : 0.0f;
        if (ground) {
            Sheet sheet = {};
            m = eval_material(raw, point, local, pattern, n, d, view, fp, footprint, sc.info, sc.pixels, sheet, cfg.origin.xyz, ground);
        } else {
            m = material_at(sc, raw, point, local, n, s.tri, d, fp, travel * cfg.params.z, footprint);
        }
#ifdef BOB_FUR
        m.strand = false;
#ifdef BOB_AIR
        m.flake = false;
        if (sc.air->wet > 0.0f) n = wet(*sc.air, m, s.p + cfg.origin.xyz, n);
#endif
#endif
    }
    if (blur > 0.0f && m.transmission <= 0.0f) {
        m.rough = max(m.rough,blur);
#ifdef BOB_FUR
        if (!m.strand)  // of a strand it is where the ray met it
#endif
        m.cc_a = max(m.cc_a,blur*blur);
    }
    if (dot(n,s.ng) < 0.0f) n = s.n;

#ifdef BOB_AIR
    if (bounce == 0u) path.far = travel;
#endif
#ifdef BOB_FUR
    if (s.strand) {
        // What comes through this strand to the one before has been counted there, by visibility().
        if (path.fur) m.asp = 0.0f;
        ++path.more;
    }
    path.fur = s.strand;
    most += path.more;
#endif
    if (raw.fx.z > 0.0f && bounce < 2) {
        float r = clamp(raw.tex.w * 0.5f, 0.005f, 0.2f);
        Hit occlusion;
        if (surface(sc,s.p + s.ng * eps,sample_diffuse(n,rng),r,occlusion)) {
            float k = saturate(raw.fx.z * 2.0f * (1.0f - occlusion.t/r));
            m.base *= mix(float3(1),float3(0.3f,0.26f,0.2f),k);
            m.rough = mix(m.rough,1.0f,k);
        }
    }
    bool mirror = m.rough < 0.15f && (m.transmission > 0.5f || m.metallic > 0.5f || max3(m.base) < 0.03f);
    if (guide && (!mirror || bounce >= 3)) {
        albedo = tint*m.base;
        normal = n;
        guide = false;
#ifdef BOB_FUR
        path.coat = s.strand;
#endif
    }
    if (max3(m.emit) > 0.0f && s.front && !counted) {
        float w = 1.0f;
        if (pdf > 0.0f && cfg.params.w > 0.0f) {
            float dt = s.t;
            float lpdf = lum(raw.emission.xyz)*dt*dt / (cfg.params.w*max(-dot(s.ng,d),1e-9f));
            w = power_heuristic(pdf,lpdf);
        }
        L += limit_energy(beta*m.emit*w,cap);
    }
    if (bounce >= most) return false;
    passes = 0;
    seg = 0.0f;
    float3 wo = -d;
    if (m.transmission > 0.0f && rng.f() < m.transmission * (1.0f - m.metallic)) {
        // Follow the bumped normal for both smooth and rough dielectrics.
        bool smooth = m.rough <= 0.03f;
        float a = m.rough*m.rough;
        float eta = s.front ? m.ior : 1.0f/m.ior;
        float k = 1.0f/eta;
        float3 t, b;
        if (!smooth) onb(n, t, b);
        bool reflectRay = false;
        float3 nd = d;
        // Resample masked microfacets as in the CPU dielectric path.
        float2 u = smooth ? float2(0) : rng.pair();
        for (uint attempt = 0; attempt < 8; ++attempt) {
            float3 h = smooth ? n : ggx_sample_vndf(n, t, b, wo, a, a, u.x, u.y);
            float ci = dot(wo,h);
            float fr = fresnel_dielectric(max(ci,0.0f),eta);
            float c2 = 1.0f - k*k*(1.0f-ci*ci);
            float3 reflected = unit(h*(2.0f*ci)-wo);
            float3 transmitted = unit(d*k+h*(k*ci-sqrt(max(0.0f,c2))));
            if (attempt == 0 && !opaque && smooth && splits < 3u && fr > 0.0f && fr < 1.0f
                && c2 >= 0.0f && dot(reflected,s.ng) > 0.0f && dot(transmitted,s.ng) < 0.0f) {
                ++queued;
                path.split = {s.p+reflected*eps, reflected, beta*fr, extinction, bounce+1, s.tri};
                ++splits;
                beta *= 1.0f-fr;
                nd = transmitted;
                break;
            }
            reflectRay = c2 < 0.0f || rng.f() < fr;
            nd = reflectRay ? reflected : transmitted;
            if (reflectRay == (dot(nd,s.ng) > 0.0f)
                && (smooth || rng.f() < smith_g1(abs(dot(nd,n)), a))) break;
            // Bob advances the stream even on the last rejection.
            if (!smooth) u = rng.pair();
        }
        if (reflectRay ? dot(nd,s.ng) <= 0.0f : dot(nd,s.ng) >= 0.0f) return false;
        d = nd;
        if (!reflectRay) {
            beta *= k*k;
            extinction = 0.0f;
            if (s.front) {
                if (raw.finish.w > 0.0f) extinction = raw.medium.xyz;
                else beta *= m.base;
                tint *= m.base;
            }
        }
        path.source = s.tri;
        o = s.p + d*eps;
        pdf = 0.0f;
        ++bounce;
        return true;
    }

    if (guide) tint *= mix(float3(m.f0), m.base, m.metallic);
    if (raw.fx.w > 0.0f && s.front && raw.detail.y > travel * cfg.params.z * 4.0f && !scatter(sc,raw,m,s,eps,n,wo,beta,rng)) return false;
    float3 probs = lobe_probs(m,dot(n,wo));
    float3 po = s.p + s.ng * eps;
#ifdef BOB_FUR
    // Deep in fur one light, picked at random, stands for all.
    uint lights = cfg.counts.y, pick = 0u;
    bool few = m.strand && bounce > 0u && lights <= 4u;
    if (few) pick = uint(rng.f() * float(lights));
#endif
    uint picks = 0u, from = 0u;
    float guessed = 0.0f, passed = 0.0f, mark = 0.0f;
    if (cfg.counts.y > 4u) {
        picks = bounce == 0u ? min(cfg.counts.y, 6u) : 1u;
        if (picks == cfg.counts.y) picks = 0u;
    }
    if (picks > 0u) {
        nSamples = nSamples - cfg.counts.y + picks;
        for (uint i = 0; i < cfg.counts.y; ++i) guessed += light_share(sc.lights[i], m, s.p, n, wo);
        mark = rng.f();
    }
    for (uint i = 0; i < nSamples; ++i) {
        uint j = i;
        float many = 1.0f;
        if (i < picks) {
            // Evenly spread marks, so that two picks are seldom the same.
            float want = (float(i) + mark) / float(picks) * guessed, share = 0.0f;
            for (; from < cfg.counts.y; ++from) {
                share = light_share(sc.lights[from], m, s.p, n, wo);
                if (passed + share > want) break;
                passed += share;
            }
            if (from == cfg.counts.y) continue;
            j = from;
            many = guessed / (share * float(picks));
        } else if (picks > 0u) {
            j = i - picks + cfg.counts.y;
        }
        float3 way;
        float dist;
#ifdef BOB_FUR
        if (few && j < lights && j != pick) continue;
#endif
        uint target = 0xffffffffu;
        float3 light = beta * direct_sample(sc,m,s,eps,n,wo,probs,rng,j,way,dist,target);
#ifdef BOB_FUR
        if (few && j < lights) light *= float(lights);
#endif
        if (max3(light) <= 0.0f) continue;
        light *= visibility(sc, po, way, dist, s.tri, target);
        // One light in place of many counts for them only after the limit.
        if (max3(light) > 0.0f) L += limit_energy(light, bounce >= 1 ? cfg.params.y : 0.0f) * many;
    }

    float r = rng.f();
    float3 wi;
#ifdef BOB_FUR
    if (m.strand) {
        blur = 0.6f;
        beta *= strand_sample(m,wo,rng,wi);
        // Lights were sampled for all of what a strand scatters, and are passed by after it.
        pdf = 0.0f;
    } else
#endif
    {
        float2 u = rng.pair();
        if (r < probs.x) {
            blur = 0.6f;
            wi = cosine_sample(n,u.x,u.y);
        } else {
            wi = sample_specular(m,n,wo,r>=probs.x+probs.y,u.x,u.y);
        }
        if (dot(wi,s.ng) <= 0.0f) return false;
        float3 f = eval_opaque(m, n, wo, wi, probs, &pdf);
        if (pdf <= 1e-12f) return false;
        beta *= f / pdf;
    }
    opaque = true;
    path.source = 0xffffffffu;
    o = po;
    d = wi;
    if (++bounce > 3) {
        float q = clamp(max3(beta),0.05f,0.95f);
        if (rng.f() > q) return false;
        beta /= q;
    }
    beta = limit_energy(beta,20.0f);
    return true;
}

inline bool path_step(const thread Scene &sc, thread Path &path, thread Rng &rng) {
    Hit s;
    return path_hit(sc, path, s, rng) && path_shade(sc, path, s, rng);
}

// Turns to a way that a split at glass left for later.
inline void path_turn(thread Path &path, const thread Branch &branch) {
    --path.queued;
#ifdef BOB_FUR
    path.fur = false;
#endif
    path.o = branch.origin;
    path.d = branch.direction;
    path.beta = branch.weight;
    path.extinction = branch.extinction;
    path.bounce = branch.bounce;
    path.source = branch.source;
    path.pdf = path.blur = path.seg = 0.0f;
    path.passes = 0u;
    path.opaque = path.guide = false;
}

// Keep the path loop out of the sample loop. With both inlined on an M5 Max,
// accumulated guide normals varied between repeated runs of the same scene.
// The repeatability test covers the final filtered image.
__attribute__((noinline)) void trace_path(const thread Scene &sc, thread Path &path, thread Rng &rng) {
    Branch pending[3];
    for (;;) {
        uint queued = path.queued;
        bool more = path_step(sc, path, rng);
        if (path.queued > queued) pending[queued] = path.split;
        if (more) continue;
        if (path.queued == 0u) return;
        path_turn(path, pending[path.queued - 1u]);
    }
}

inline void camera_ray(constant Config &cfg, uint2 xy, float2 halfSize, thread Rng &rng, thread Path &path) {
    // Centre before adding jitter to retain subpixel precision.
    uint jitterX = rng.draw();
    uint jitterY = rng.draw();
    float2 jitter = float2(uniform01(jitterX), uniform01(jitterY));
    float2 uv = (float2(xy) - halfSize + jitter) / halfSize.y;
    float3 delta = cfg.right.xyz * uv.x - cfg.up.xyz * uv.y;
    uint2 disk = 0;
    float3 o = cfg.pos.xyz;
    float3 d = cfg.forward.xyz;
    if (cfg.forward.w > 0.0f) {
        delta *= cfg.forward.w;
        o += delta;
    } else {
        float3 offset = fma(delta, float3(cfg.pos.w), cfg.forwardLow.xyz);
        d += offset;
        if (cfg.forwardLow.w != 0.0f) delta = offset;
        // Subtract before rounding. One lost jitter bit can skip a ground tile.
        if (cfg.origin.w >= 0.0f && abs(d.z) < 0.01f) {
            uint fraction = as_type<uint>(cfg.posLow.w);
            float subpixel = float(max(fraction, jitterY) - min(fraction, jitterY)) * 0x1p-32f;
            float rows = (cfg.origin.w - float(xy.y)) + (fraction < jitterY ? -subpixel : subpixel);
            d.z = rows * (cfg.up.z * cfg.params.z);
        }
        if (cfg.right.w > 0.0f) {
            // Project in camera-relative coordinates before rounding the lens origin.
            float focus = cfg.up.w / dot(d, cfg.forward.xyz);
            disk.x = rng.draw();
            float radius = cfg.right.w * 0.5f * sqrt(uniform01(disk.x));
            // Reduce to the nearest half turn before converting to float.
            disk.y = rng.draw();
            float angle = float(as_type<int>(disk.y << 1)) * 0x1p-32f;
            if (disk.y + 0x40000000u >= 0x80000000u) radius = -radius;
            delta = radius * (cfg.right.xyz*cospi(angle) + cfg.up.xyz*sinpi(angle));
            o += delta;
            d = fma(d, float3(focus), -delta);
        }
        d = unit(d);
    }
    path.cameraDelta = delta;
    path.screen = uint4(xy, jitterX, jitterY);
    path.disk = disk;
    path_start(path, o, d);
}

// Bob's set_pixel bounds both light and variance before filtering.
constant float PIXEL_LIMIT = 1e15f;

inline float4 limited_pixel(float3 color, float variance) {
    return float4(min(color, float3(PIXEL_LIMIT)), min(variance, PIXEL_LIMIT));
}

// Welford's update using the running sum. Squared means lose small differences in bright light.
inline float light_m2(float3 sum, float n, float3 c) {
    float3 d = (sum - n * c) * (1.0f / max(n, 1.0f));
    return dot(d,d) * (n / (n + 1.0f));
}

// Bob rounds coverage to a byte before compositing snow or rain.
inline float coverage(float hits, uint samples) {
    return float((uint(hits) * 255u + samples / 2u) / samples);
}

#ifndef BOB_GPU
// Bob tests the exposed variance and coverage of eight adjacent pixels together.
inline bool converged(float4 color, float m2, float exposure, uint samples, float least,
                      uint x, uint width, uint lane) {
    float k = exposure / float(samples);
    float3 mean = color.xyz * k;
    float m = dot(mean, mean);
    float part = color.w / float(samples);
    // Include misses as zero for the stopping test.
    float variance = m2 * k * exposure + m * ((float(samples) - color.w) / max(color.w, 1.0f));
    float rough = part * (1.0f - part) + variance / (sqrt(m) + 0.05f);
    for (ushort step = 1; step < 8; step *= 2) {
        float other = simd_shuffle_xor(rough, step);
        if ((x ^ step) < width) rough += other;
    }
    // Only the first lane is guaranteed to have the full sum in a short block.
    return simd_shuffle(rough, ushort(lane & ~7u)) < least * float(min(8u, width - (x & ~7u)));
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
                         device float4 *outputs [[buffer(10)]],
                         constant MetalJob &job [[buffer(11)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint2 tid [[thread_position_in_grid]]) {
    uint2 xy = tid + uint2(job.x, job.y);
    if (any(xy >= cfg.frame.xy)) return;
    uint id = xy.y * cfg.frame.x + xy.x;
    Scene sc = {&cfg,vertices,attrs,edges,materials,lights,emitters,info,pixels,geometry};
    uint stride = job.guideOffset;
    float4 color = 0, albedoSum = 0, normalSum = 0;
    float3 squares = 0;
    if (job.start) {
        if (stride) {
            albedoSum = outputs[2 * stride + id];
            if (albedoSum.w != 0.0f) return; // finished in an earlier batch
            squares = outputs[stride + id].xyz;
            normalSum = outputs[3 * stride + id];
        }
        color = outputs[id];
    }
    Rng rng;
    rng.init(cfg.options.xy,id);
    float2 halfSize = 0.5f * float2(cfg.frame.xy);
    Path path;
    uint end = job.start + job.count;
    uint total = cfg.frame.z;
    bool adaptive = stride && total >= 16u && cfg.world.room.w > 0.0f;
    for (uint s = job.start; s < end; ++s) {
        rng.start(s);
        camera_ray(cfg, xy, halfSize, rng, path);
        trace_path(sc, path, rng);
        if (!path.missed) {
            float3 c = path.L, albedo = path.albedo, normal = path.normal;
            if (!all(isfinite(c))) c = 0.0f;
            if (stride) {
                if (!all(isfinite(albedo))) albedo = 0.0f;
                if (!all(isfinite(normal))) normal = 0.0f;
                squares += float3(light_m2(color.xyz, color.w, c), dot(albedo,albedo), dot(normal,normal));
                albedoSum.xyz += albedo;
                normalSum.xyz += normal;
            }
            color += float4(c, 1.0f);
        }
        uint n = s + 1u;
        if (adaptive && (n == total / 4u || n == total / 2u)) {
            float least = n == total / 4u ? 0.003f : 0.015f;
            if (converged(color, squares.x, cfg.world.room.w, n, least, xy.x, cfg.frame.x, lane)) {
                albedoSum.w = 1.0f;
                end = n;
                break;
            }
        }
    }
    if (end == total || albedoSum.w != 0.0f) {
        float inv = 1.0f / max(color.w, 1.0f);
        color.xyz = min(color.xyz * inv, float3(PIXEL_LIMIT));
        if (stride) {
            albedoSum.xyz *= inv;
            normalSum.xyz *= inv;
            float3 means = float3(0.0f, dot(albedoSum.xyz,albedoSum.xyz), dot(normalSum.xyz,normalSum.xyz));
            squares = color.w > 1.0f ? max(squares * inv - means, 0.0f) * inv : float3(0);
            squares.x = min(squares.x, PIXEL_LIMIT);
        }
        if (cfg.options.w) color.w = coverage(color.w, end);
    }
    outputs[id] = color;
    if (stride) {
        outputs[stride + id] = float4(squares, color.w);
        outputs[2 * stride + id] = albedoSum;
        outputs[3 * stride + id] = normalSum;
    }
}
#endif
