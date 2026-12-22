// Port of Bob's path integrator. Each thread accumulates a bounded batch of
// samples for one pixel. All BSDFs and area densities use solid-angle PDFs.
inline float3 limit_energy(float3 v, float cap) {
    float peak = max3(v);
    return cap > 0.0f && peak > cap ? v * (cap / peak) : v;
}

// Directions that turn with the triangle whose sides are e1 and e2.
inline float3x3 triangle_frame(float3 e1, float3 e2) {
    float3 x = unit(e1), z = unit(cross(e1, e2));
    return float3x3(x, cross(z, x), z);
}

// Evaluate patterns in the original frame, then return shading directions to world space.
inline Mat material_at(const thread Scene &sc, const device RawMat &raw, float3 p, float3 local, thread float3 &n,
                       uint tri, float3 d, float fp, float footprint) {
    uint rest = as_type<uint>(raw.detail.x);
    if (rest == 0u) return eval_material(raw, p, local, local, n, float4(d.xy,0,1e-9f), fp, footprint, sc.info, sc.pixels);
    const device float4 *v = sc.vertices + 3u * tri;
    const device float4 *r = sc.edges + (3u * as_type<uint>(sc.attrs[tri].n1.w) + rest);
    float3 e1 = v[1].xyz - v[0].xyz, e2 = v[2].xyz - v[0].xyz, q = p - v[0].xyz;
    float3 a = r[0].xyz, r1 = r[1].xyz - a, r2 = r[2].xyz - a;
    float3 z = cross(e1, e2);
    float area = max(dot(z, z), 1e-30f);
    float2 uv = float2(dot(cross(q, e2), z), dot(cross(e1, q), z)) / area;
    float3x3 from = transpose(triangle_frame(e1, e2)), to = triangle_frame(r1, r2);
    n = to * (from * n);
    float3 restLocal = a + r1*uv.x + r2*uv.y;
    Mat m = eval_material(raw, raw.tex.xyz + restLocal, restLocal, restLocal, n, float4((to * (from * d)).xy,0,1e-9f), fp, footprint, sc.info, sc.pixels);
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
        le = material_at(sc, raw, v[0].xyz + offset, (v[0].xyz - raw.tex.xyz) + offset, n, e.tri, ng, 0.0f, 0.0f).emit;
        if (all(le == 0.0f)) return {};
    }
    return {wi, dist * (1.0f - 1e-5f), le / pdf, pdf};
}

inline float3 direct_sample(const thread Scene &sc, const thread Mat &m, const thread Hit &s,
                            float3 po, float eps, float3 n, float3 wo, float3 probs,
                            thread Rng &rng, uint index) {
    LightSample ls;
    uint target = 0xffffffffu;
    if (index < sc.cfg->counts.y) {
        ls = sample_light(sc.lights[index], s.p, rng);
    } else if (index == sc.cfg->counts.y && sc.cfg->world.image.x != 0u) {
        ls = sample_env(sc.cfg->world, rng, sc.pixels);
    } else {
        ls = emissive_sample(sc,s,eps,rng,target);
    }
    // A light inside the shadow offset still illuminates the surface.
    if (dot(ls.wi,s.ng) <= 0.0f) return 0.0f;
    float pdf;
    float3 f = eval_opaque(m, n, wo, ls.wi, probs, ls.pdf > 0.0f ? &pdf : nullptr);
    if (max3(f) <= 0.0f) return 0.0f;
    float3 tr = visibility(sc, po, ls.wi, ls.dist, s.tri, target);
    if (max3(tr) <= 0.0f) return 0.0f;
    float weight = ls.pdf > 0.0f ? power_heuristic(ls.pdf, pdf) : 1.0f;
    return f * ls.radiance * tr * weight;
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

struct Branch {
    float3 origin, direction, weight, extinction;
    uint bounce;
};

// Keep the path loop out of the sample loop. With both inlined on an M5 Max,
// accumulated guide normals varied between repeated runs of the same scene.
// The repeatability test covers the final filtered image.
__attribute__((noinline)) float4 trace_path(const thread Scene &sc, float3 o, float3 d, float3 cameraDelta, uint4 screen, uint2 disk,
                         thread Rng &rng, thread float3 &albedo, thread float3 &normal) {
    constant Config &cfg = *sc.cfg;
    float3 L = 0.0f, beta = 1.0f, tint = 1.0f, extinction = 0.0f;
    float pdf = 0.0f, blur = 0.0f, travel = 0.0f;
    bool guide = true, opaque = false;
    uint bounce = 0, queued = 0, splits = 0;
    Branch pending[3];
    uint nSamples = cfg.counts.y + uint(cfg.world.image.x > 0) + uint(cfg.counts.z > 0);
    for (;;) {
        float seg = 0.0f;
        uint passes = 0;
        for (;;) {
            Hit s;
            bool found = surface(sc, o, d, 1e30f, s, seg + 1e-7f);
            float dist = found ? s.t - seg : 1e30f;
            float3 start = o + d * seg;
            if (any(extinction != 0.0f)) beta *= exp(-extinction * dist);
            if (cfg.world.bottom.w > 0.0f) {
                fog(cfg.world, start + cfg.origin.xyz, d, dist, L, beta);
                if (max3(beta) <= 0.0f) break;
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
                if (bounce == 0 && cfg.options.w != 0u) return float4(0.0f);
                bool hdr = cfg.world.image.x > 0u;
                bool addSky = !hdr || !counted;
                if (!addSky && !guide) break;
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
                break;
            }

            travel += dist;
            const device RawMat &raw = sc.materials[s.mat];
            float eps = epsilon_at(s.p + cfg.origin.xyz);
            if (!cfg.options.z && raw.sssColor.w > 0.0f &&
                (raw.color.w == 0.0f || rng.draw() > as_type<uint>(raw.sssExtinction.w))) {
                if (++passes > 64) break;
                seg = max(s.t + eps, as_type<float>(as_type<uint>(s.t) + 1u));
                continue;
            }
            float3 point = s.p;
            // Refine the texture lookup on the triangle plane without moving the next ray.
            if (raw.images.z && s.tri != 0xffffffffu) {
                float3 offset = bounce == 0 ? cfg.posLow.xyz : float3(0);
                float residual = dot(s.ng, sc.vertices[3u*s.tri].xyz - s.p - offset);
                float slope = dot(s.ng, d);
                if (abs(residual) < eps * abs(slope))
                    point += fma(d, float3(residual / slope), offset);
            }
            float3 n = s.n;
            float fp = travel * cfg.params.z * (1.0f + 300.0f * blur);
            float footprint = blur > 0.0f || (opaque && !guide) ? travel * cfg.params.z * (1.0f + 30.0f * blur) : 0.0f;
            float3 local = point - raw.tex.xyz;
            if (raw.fx.x != 0.0f && s.tri != 0xffffffffu) {
                // Add short ray displacements in part space before world rounding loses them.
                local = select(s.p - raw.tex.xyz, fma(d, float3(dist), o - raw.tex.xyz), abs(raw.tex.xyz) > dist);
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
                if (bounce != 0 || passes != 0) {
                    pattern = float3(fma(d.xy, float2(s.t), (o.xy - cfg.pos.xy) - proj.xy), 0);
                } else if (proj.w != 0.0f) {
                    // Subtract the centre ray analytically before projecting the pixel.
                    float3 v = cameraDelta * cfg.pos.w;
                    float2 shift = v.xy - cfg.forward.xy * (v.z / proj.w);
                    pattern = float3(shift * (proj.z / (proj.w + v.z)), 0);
                } else {
                    float3 lens = cfg.forward.w > 0.0f || cfg.right.w > 0.0f ? cameraDelta : float3(0);
                    pattern = float3(lens.xy + d.xy * ((proj.z - lens.z) / d.z), 0);
                }
                if (bounce == 0 && raw.pattern.x == SH_RIPPLE && raw.pattern.y > 0.0f) {
                    view = ripple_view(cfg, screen, disk, d);
                }
            }
            Mat m = as_type<uint>(raw.detail.x) != 0u ? material_at(sc, raw, point, local, n, s.tri, d, fp, footprint)
                : eval_material(raw, point, local, pattern, n, view, fp, footprint, sc.info, sc.pixels, ground);
            if (blur > 0.0f && m.transmission <= 0.0f) {
                m.rough = max(m.rough,blur);
                m.cc_a = max(m.cc_a,blur*blur);
            }
            if (dot(n,s.ng) < 0.0f) n = s.n;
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
            if (bounce >= cfg.frame.w) break;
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
                        pending[queued++] = {s.p+reflected*eps, reflected, beta*fr, extinction, bounce+1};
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
                if (reflectRay ? dot(nd,s.ng) <= 0.0f : dot(nd,s.ng) >= 0.0f) break;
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
                o = s.p + d*eps;
                pdf = 0.0f;
                ++bounce;
                continue;
            }

            if (guide) tint *= mix(float3(m.f0), m.base, m.metallic);
            if (raw.fx.w > 0.0f && s.front && raw.detail.y > travel * cfg.params.z * 4.0f && !scatter(sc,raw,m,s,eps,n,wo,beta,rng)) break;
            float3 probs = lobe_probs(m,dot(n,wo));
            float3 po = s.p + s.ng * eps;
            for (uint j = 0; j < nSamples; ++j) {
                float3 dl = direct_sample(sc,m,s,po,eps,n,wo,probs,rng,j);
                L += limit_energy(beta*dl,bounce >= 1 ? cfg.params.y : 0.0f);
            }

            float r = rng.f();
            float2 u = rng.pair();
            float3 wi;
            if (r < probs.x) {
                blur = 0.6f;
                wi = cosine_sample(n,u.x,u.y);
            } else {
                wi = sample_specular(m,n,wo,r>=probs.x+probs.y,u.x,u.y);
            }
            if (dot(wi,s.ng) <= 0.0f) break;
            float3 f = eval_opaque(m, n, wo, wi, probs, &pdf);
            if (pdf <= 1e-12f) break;
            beta *= f / pdf;
            opaque = true;
            o = po;
            d = wi;
            if (++bounce > 3) {
                float q = clamp(max3(beta),0.05f,0.95f);
                if (rng.f() > q) break;
                beta /= q;
            }
            beta = limit_energy(beta,20.0f);
        }
        if (!queued) break;
        Branch branch = pending[--queued];
        o = branch.origin;
        d = branch.direction;
        beta = branch.weight;
        extinction = branch.extinction;
        bounce = branch.bounce;
        pdf = blur = 0.0f;
        opaque = guide = false;
    }
    return float4(L, 1.0f);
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
                         constant Job &job [[buffer(11)]],
                         uint2 tid [[thread_position_in_grid]]) {
    uint2 xy = tid + uint2(job.x, job.y);
    if (any(xy >= cfg.frame.xy)) return;
    uint id = xy.y * cfg.frame.x + xy.x;
    Scene sc = {&cfg,vertices,attrs,edges,materials,lights,emitters,info,pixels,geometry};
    uint stride = job.guideOffset;
    float4 color = 0, squares = 0, albedoSum = 0, normalSum = 0;
    if (job.start) {
        color = outputs[id];
        if (stride) {
            squares = outputs[stride + id];
            albedoSum = outputs[2 * stride + id];
            normalSum = outputs[3 * stride + id];
        }
    }
    Rng rng;
    rng.init(cfg.options.xy,id);
    float2 halfSize = 0.5f * float2(cfg.frame.xy);
    uint end = job.start + job.count;
    for (uint s = job.start; s < end; ++s) {
        rng.start(s);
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
            d += delta * cfg.pos.w;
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
        float3 albedo = 0.0f, normal = 0.0f;
        float4 sample = trace_path(sc,o,d,delta,uint4(xy,jitterX,jitterY),disk,rng,albedo,normal);
        if (sample.w == 0.0f) continue;
        float3 c = sample.xyz;
        if (!all(isfinite(c))) c = 0.0f;
        color += float4(c, sample.w);
        if (stride) {
            if (!all(isfinite(albedo))) albedo = 0.0f;
            if (!all(isfinite(normal))) normal = 0.0f;
            squares.xyz += float3(dot(c,c), dot(albedo,albedo), dot(normal,normal));
            albedoSum.xyz += albedo;
            normalSum.xyz += normal;
        }
    }
    if (end == cfg.frame.z) {
        float inv = 1.0f / max(color.w, 1.0f);
        color.xyz *= inv;
        if (stride) {
            albedoSum.xyz *= inv;
            normalSum.xyz *= inv;
            float3 means = float3(dot(color.xyz,color.xyz), dot(albedoSum.xyz,albedoSum.xyz), dot(normalSum.xyz,normalSum.xyz));
            squares.xyz = color.w > 1.0f ? max(squares.xyz * inv - means, 0.0f) * inv : float3(0);
        }
    }
    outputs[id] = color;
    if (stride) {
        outputs[stride + id] = squares;
        outputs[2 * stride + id] = albedoSum;
        outputs[3 * stride + id] = normalSum;
    }
}
