//! Translate the evaluated Bob scene to the packed buffers in shaders/Shared.metal.
//! No intermediate files or second interpretation of the .pipe language.
use super::{Cam, Ctx, Image, Material, Place, RLight, Real, RenderSettings, V3};
use std::ffi::{c_char, c_void};
use std::mem::size_of_val;
use std::slice;

// Compile once per process via Metal. A built binary is independent of the source tree.
const SOURCE: &str = concat!(
    include_str!("shaders/Shared.metal"),
    "\n",
    include_str!("shaders/Random.metal"),
    "\n",
    include_str!("shaders/BSDF.metal"),
    "\n",
    include_str!("shaders/Materials.metal"),
    "\n",
    include_str!("shaders/Lights.metal"),
    "\n",
    include_str!("shaders/Intersect.metal"),
    "\n",
    include_str!("shaders/Trace.metal"),
    "\n",
    include_str!("shaders/Denoise.metal"),
    "\n",
    include_str!("shaders/Finish.metal"),
    "\n\0"
);

type F4 = [f32; 4];
type U4 = [u32; 4];

#[repr(C)]
struct Config {
    camera: [F4; 4],
    params: F4,
    frame: U4,
    counts: U4,
    options: U4,
    world: [F4; 8],
    image: U4,
    pos_low: F4,
    origin: F4,
}

#[repr(C)]
struct RawMat {
    fields: [F4; 13],
    images: U4,
    maps: U4,
    window_faces: [i64; 2],
    tex_low: F4,
}

#[repr(C)]
struct ImageInfo {
    width: u32,
    height: u32,
    offset: u32,
    aspect: f32,
    phase: F4,
}

#[repr(C)]
struct Emitter {
    tri: u32,
    cutoff: u32,
    lum: f32,
    mat: u32,
}

/// The weather, for the build in ../gpu (its air.h).
#[repr(C)]
struct Air {
    wind: F4,
    more: [f32; 5],
    marks: [u32; 3],
}

#[repr(C)]
struct Blob {
    bytes: *const c_void,
    length: usize,
}

#[repr(C)]
struct Timings {
    build_ms: f64,
    trace_ms: f64,
    finish_ms: f64,
    name: [u8; 128],
}

const _: () = {
    assert!(std::mem::size_of::<Config>() == 19 * 16);
    assert!(std::mem::size_of::<RawMat>() == 17 * 16);
    assert!(std::mem::size_of::<ImageInfo>() == 32);
    assert!(std::mem::size_of::<Emitter>() == 16);
};

extern "C" {
    fn bob_device(name: *mut u8, capacity: usize) -> i32;
    fn bob_render(
        source: *const c_char,
        buffers: *const Blob,
        settings: *const f32,
        denoise: u32,
        rgba: *mut u8,
        timings: *mut Timings,
        error: *mut u8,
        error_cap: usize,
    ) -> i32;
}

fn text(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// The name this executable was started as, so `spec`, the help text and `version` name the
/// command on the PATH: `bob` after tools/install.sh copies it there, `bob-metal` in target/.
pub fn program() -> String {
    std::env::args_os()
        .next()
        .and_then(|path| std::path::Path::new(&path).file_name().map(|name| name.to_string_lossy().into_owned()))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "bob-metal".to_owned())
}

pub fn device() -> Result<String, String> {
    let mut name = [0; 256];
    // SAFETY: bob_device writes at most name.len() bytes and retains no references.
    match unsafe { bob_device(name.as_mut_ptr(), name.len()) } {
        0 => Ok(text(&name)),
        _ => Err(text(&name)),
    }
}

fn blob<T>(v: &[T]) -> Blob {
    Blob { bytes: v.as_ptr().cast(), length: size_of_val(v) }
}

fn xyz(v: V3, w: f32) -> F4 {
    [v.x.to_f32(), v.y.to_f32(), v.z.to_f32(), w]
}

fn f4(x: Real, y: Real, z: Real, w: Real) -> F4 {
    [x.to_f32(), y.to_f32(), z.to_f32(), w.to_f32()]
}

fn low(v: V3) -> F4 {
    let residual = |x: Real| (x.get() - f64::from(x.to_f32())) as f32;
    [residual(v.x), residual(v.y), residual(v.z), 0.0]
}

fn material(m: &Material, tex: Place, origin: V3) -> RawMat {
    let centre = tex.0.sub(origin);
    let snow = if m.sk == super::SH_ALPINE {
        if m.snow.get() == 0.0 { tex.1 * 0.35 } else { m.snow - tex.0.z }
    } else {
        m.snow
    };
    RawMat {
        fields: [
            xyz(m.color, m.alpha.to_f32()),
            xyz(m.color2, m.shader_scale.to_f32()),
            xyz(m.emissive.mul(m.emission_strength), m.lit.to_f32()),
            f4(m.metallic, m.roughness, m.transmission, m.ior),
            f4(m.clearcoat, m.sheen, m.aniso, m.depth),
            [m.sk as f32, m.bump.to_f32(), snow.to_f32(), m.tscale.to_f32()],
            xyz(m.fx, m.sss.to_f32()),
            xyz(m.edge, m.rough_var.to_f32()),
            xyz(centre, tex.1.to_f32()),
            xyz(m.sss_radius, f32::from_bits(m.rest)),
            xyz(m.sss_color, f32::from_bits(m.ti[3] as u32 | (m.ti[4] as u32) << 16)),
            xyz(tex.2, m.fin as f32),
            xyz(tex.3, m.fin_k.to_f32()),
        ],
        maps: [m.ti[3] as u32, m.ti[4] as u32, 0, 0],
        images: [m.ti[0] as u32, m.ti[1] as u32, m.ti[2] as u32, m.brush as u32],
        tex_low: low(centre),
        // Truncate before rounding the part centre to f32, or entire floors change.
        window_faces: if m.sk == super::SH_WINDOWS {
            let f = tex.0.x * 7.3 + tex.0.y * 3.1;
            [(f - 5.0).to_i64_in(), (f + 5.0).to_i64_in()]
        } else {
            [0; 2]
        },
    }
}

fn light(l: &RLight, origin: V3) -> [F4; 7] {
    // Squared chord length is 2(1 - cos). Narrow cones lose their width in f32 cosine space.
    let outer = 2.0 * (1.0 - l.cos_out.get());
    let falloff = 0.5 / (l.cos_in.get() - l.cos_out.get()).max(1e-6);
    [
        xyz(l.pos.sub(origin), l.kind as f32),
        xyz(l.dir, l.size.to_f32()),
        xyz(l.t, l.radius.to_f32()),
        xyz(l.b, l.cos_max.to_f32()),
        xyz(l.color, l.power.to_f32()),
        xyz(l.le, if l.camera { 1.0 } else { 0.0 }),
        [outer as f32, falloff as f32, l.size2.to_f32(), f32::from(l.soft)],
    ]
}

// Largest draw accepted by Bob's inclusive (draw * 2^-32) * total <= cdf.
fn cdf_cutoff(cdf: f64, total: f64) -> u32 {
    const RANGE: f64 = 4294967296.0;
    let k = (cdf / total * RANGE).ceil() as u32;
    k - u32::from((f64::from(k) / RANGE) * total > cdf)
}

#[test]
fn sampler_lanes_wrap_with_overflow_checks() {
    use super::lanes::u32x8;
    let counts = [0, 1, 16, 31, 32, 33, 63, u32::MAX];
    let n = u32x8::from_array(counts);
    let max = u32x8::splat(u32::MAX);
    assert_eq!(((max * max) << n).to_array(), counts.map(|i| 1u32.wrapping_shl(i)));
    assert_eq!(((max + max) >> n).to_array(), counts.map(|i| (u32::MAX - 1).wrapping_shr(i)));
}

#[test]
fn fallback_stream_depends_on_sample_index_not_previous_draws() {
    let first = |sample, previous_draws| {
        let mut rng = super::Rng::new(42, 7);
        rng.start(0);
        for _ in 0..previous_draws {
            rng.next_u32();
        }
        rng.start(sample);
        rng.next_u32()
    };
    assert_eq!(first(1, 1), first(1, 7));
    assert_ne!(first(1, 1), first(2, 1));
}

#[test]
fn emitter_cutoffs_keep_ties_and_adjacent_draws() {
    let mid = 1u32 << 31;
    assert_eq!(cdf_cutoff(1.0, 2.0), mid);
    assert_eq!(cdf_cutoff(1.0 + 2.0f64.powi(-31), 2.0), mid + 1);
    assert_eq!(cdf_cutoff(1.0, 3.0), u32::MAX / 3);
    assert_eq!(cdf_cutoff(3.0, 3.0), u32::MAX);
}

// Keep RGB and the inclusive draw cutoff in the existing four-word texel.
fn pack_env(env: &super::Env, pixels: &mut Vec<F4>) -> U4 {
    let start = pixels.len();
    let total = env.cdf[env.cdf.len() - 1].get();
    let scale = env.cdf.len() as f64 / (2.0 * std::f64::consts::PI.powi(2) * total);
    pixels.extend(env.img.iter().zip(&env.cdf).map(|(&p, c)| {
        xyz(p, f32::from_bits(cdf_cutoff(c.get(), total)))
    }));
    [env.w as u32, env.h as u32, start as u32, (scale as f32).to_bits()]
}

#[test]
fn bump_mips_keep_color_and_unresolved_slopes() {
    let black = V3::zero();
    let white = super::vf(1.0, 1.0, 1.0);
    let mut px = [black, white, black, white, white, black, white, black].repeat(2);
    let base = px.clone();
    super::bump_mips(&mut px, 4, 4);
    assert_eq!(&px[..16], base.as_slice());
    assert_eq!(&px[16..], &[super::vf(0.0, 0.0, 2.0); 5]);
    let mut m = Material::default_mat();
    m.ti[2] = 1;
    m.bump = Real(0.5);
    m.tscale = Real(1.0);
    let imgs = vec![super::Img { w: 4, h: 4, px, slopes: true }];
    let n = super::vf(0.0, 0.0, 1.0);
    let sample = |fp| super::photo(&m, &imgs, black, n, white, Real(0.5), Real(fp), &[black; 3], &mut V3::zero());
    assert_eq!(sample(0.0).1, Real(0.5));
    assert_eq!(sample(2.0), (white, Real(0.75f64.sqrt()), n, m.clearcoat));

    let mut odd = vec![black; 24];
    odd[6] = white;
    super::bump_mips(&mut odd, 6, 4);
    let slope = super::vf;
    assert_eq!(&odd[24..], &[
        slope(-0.25, -0.25, 0.5), black, slope(0.25, 0.0, 0.25),
        slope(0.0, 0.25, 0.25), black, black,
    ]);
}

#[test]
fn hdr_weights_rows_and_keeps_dim_texels() {
    let bright = V3::splat(Real(1.0));
    let dim = V3::splat(Real(1e-8));
    let img = super::Img { w: 2, h: 3, slopes: false, px: vec![bright, dim, bright, dim, bright, dim] };
    let env = super::Env::new(&super::Scene::new().world, Some(&img));
    let mut pixels = vec![[0.0; 4]];
    let info = pack_env(&env, &mut pixels);
    assert_eq!(&info[..3], &[2, 3, 1]);
    assert!(env.cdf[2] > env.cdf[1] * 2.0); // Equatorial texels cover more solid angle.
    assert_eq!(env.cdf[0].to_f32(), env.cdf[1].to_f32());
    assert!(pixels[1][3].to_bits() < pixels[2][3].to_bits());
    assert_eq!(pixels[6][3].to_bits(), u32::MAX);
}

pub(super) const FLAT: &str = "Metal would flatten a mesh at these coordinates. Move the scene closer to the origin or use --cpu.";

// Use a mesh-centred frame only on axes where it also improves camera precision.
// The midpoint stays fixed as the camera moves, allowing geometry reuse.
fn scene_origin(camera: V3, bounds: &[(V3, V3)]) -> Result<V3, String> {
    let Some(&(mut lo, mut hi)) = bounds.first() else { return Ok(V3::zero()) };
    for &(a, b) in bounds {
        lo = lo.min(a);
        hi = hi.max(b);
    }
    let shift = |axis| {
        let mid = ((lo.axis(axis) + hi.axis(axis)) * 0.5).to_f32();
        let delta = Real(f64::from(mid));
        if [lo, hi, camera].iter().all(|p| {
            let x = p.axis(axis).get();
            (x - delta.get()).abs() < x.abs()
        }) { delta } else { Real(0.0) }
    };
    let origin = V3 { x: shift(0), y: shift(1), z: shift(2) };
    for &(min, max) in bounds {
        let size = max.sub(min);
        let (a, b) = (min.sub(origin), max.sub(origin));
        // Like Bob, tolerate a thin plate but reject a collapse to a line.
        let lost = (0..3).filter(|&k| size.axis(k) > size.max_comp() * 1e-9 && a.axis(k).to_f32() == b.axis(k).to_f32()).count();
        if lost > 1 {
            return Err(FLAT.to_owned());
        }
    }
    Ok(origin)
}

#[test]
fn keep_thin_parts_or_reject_a_lossy_frame() {
    let a = V3::splat(Real(1e9));
    let b = V3::splat(Real(1e9 + 1.0));
    assert_eq!(a.x.to_f32(), b.x.to_f32());
    assert_eq!(scene_origin(a, &[(a, b)]).unwrap(), a);
    assert!(scene_origin(a, &[(a, b), (V3::zero(), b)]).is_err());
}

pub(super) fn render(
    ctx: &Ctx,
    cam: &Cam,
    bounds: &[(V3, V3)],
    rs: &RenderSettings,
    [w, h, spp]: [usize; 3],
    exposure: f64,
    bloom: Real,
    nlights: usize,
) -> Result<Image, String> {
    let bounces = u32::try_from(ctx.bounces).map_err(|_| "Metal bounce count exceeds 32 bits".to_owned())?;
    // Match render.rt: screen-space effects do not apply to a transparent background.
    let bloom = if ctx.clear { 0.0 } else { bloom.to_f32().min(1.0) };
    let lens = if ctx.clear { 0.0 } else { rs.lens.to_f32() };
    // A box blur's radius scales with the image height. The total-pixel
    // budget alone permits very thin images with hundreds of thousands of
    // taps per pixel, which would stall a single GPU submission.
    if bloom > 0.0 && h > 16_384 {
        return Err("Metal bloom supports heights up to 16384. Set render(bloom=0) or use --cpu.".to_owned());
    }
    let origin = scene_origin(cam.pos, bounds)?;
    let bvh = ctx.bvh;
    let n = bvh.tris.len();
    if n > u32::MAX as usize / 3 || ctx.edges.len() > u32::MAX as usize {
        return Err("Metal triangle or edge index exceeds 32 bits".to_owned());
    }
    // The number of UVs of a part tells where they are, in single precision.
    if ctx.mats.iter().any(|m| m.tscale < super::rl(-16_777_216.0)) {
        return Err("Metal supports up to 5.5 million triangles in a part with pictures on by UVs; use --cpu".to_owned());
    }
    let floor = ctx.ground.map_or(0.0, |(z, _)| z.get());
    let mut vertices = Vec::with_capacity(n * 3);
    let mut attrs = Vec::with_capacity(n);
    for (t, a) in bvh.tris.iter().zip(&bvh.attrs) {
        for p in [t.p0, t.p0.add(t.e1), t.p0.add(t.e2)] {
            // Preserve height above ground before rounding world coordinates.
            let v = xyz(p.sub(origin), (p.z.get() - floor) as f32);
            if !v.iter().all(|x| x.is_finite()) {
                return Err("Metal requires finite single-precision coordinates".to_owned());
            }
            vertices.push(v);
        }
        // Compute the geometric normal and part-local plane before rounding the vertices.
        let ng = t.e1.cross(t.e2).norm_in();
        let plane = t.p0.sub(ctx.tex[a.mat as usize].0).dot(ng);
        attrs.push([
            xyz(a.n0, f32::from_bits(a.mat)), xyz(a.n1, f32::from_bits(a.edge)),
            xyz(a.n2, 0.0), xyz(ng, plane.to_f32()),
        ]);
    }
    let edges: Vec<_> = ctx.edges.iter().map(|&v| xyz(v, 0.0)).collect();
    let lights: Vec<_> = ctx.lights.iter().map(|l| light(l, origin)).collect();
    let emitters: Vec<_> = ctx
        .emit_tri
        .iter()
        .enumerate()
        .map(|(i, &tri)| {
            let cutoff = cdf_cutoff(ctx.emit_cdf[i].get(), ctx.emit_total.get());
            Emitter { tri, cutoff, lum: ctx.emit_lum[i].to_f32(), mat: bvh.attrs[tri as usize].mat }
        })
        .collect();
    let mut offsets = Vec::new();
    let mut pixels = Vec::new();
    let mut hdri = [0; 4];
    for (i, img) in ctx.imgs.iter().enumerate() {
        let start = pixels.len();
        let env = i + 1 == ctx.imgs.len() && !ctx.env.img.is_empty();
        // Pictures on by UVs have smaller copies behind them, and so has the sky then, which needs none.
        let px = if env { &img.px[..ctx.env.cdf.len()] } else { &img.px[..] };
        if start.saturating_add(px.len()) > u32::MAX as usize {
            return Err("Metal texture index exceeds 32 bits".to_owned());
        }
        offsets.push(start as u32);
        if env {
            hdri = pack_env(ctx.env, &mut pixels);
        } else {
            pixels.extend(px.iter().map(|&p| xyz(p, 0.0)));
        }
    }
    // Keep only fractional tile offsets before converting to float. The same
    // image can have different scales on different parts.
    let mut images = Vec::new();
    let mut materials = Vec::with_capacity(ctx.mats.len());
    for (m, &tex) in ctx.mats.iter().zip(ctx.tex) {
        let origin = if m.rest == 0 { origin } else { V3::zero() };
        let mut raw = material(m, tex, origin);
        for id in raw.images[..3].iter_mut().chain(&mut raw.maps[..2]) {
            if *id == 0 { continue; }
            let i = *id as usize - 1;
            let img = ctx.imgs.get(i).ok_or("missing texture referenced by a material")?;
            if img.px.is_empty() { return Err("empty texture referenced by a material".to_owned()); }
            let aspect = img.w as f64 / img.h as f64;
            let tile = origin.mul(Real(m.tscale.get().recip()));
            let phase = [tile.x.get(), tile.y.get(), tile.y.get() * aspect, tile.z.get() * aspect];
            images.push(ImageInfo {
                width: img.w as u32,
                height: img.h as u32,
                offset: offsets[i],
                aspect: aspect as f32,
                phase: phase.map(|x| x.fract() as f32),
            });
            *id = images.len() as u32;
        }
        materials.push(raw);
    }
    // The pieces of the strands of fur, for the build in ../gpu: Metal gets none. Each is its start and
    // radius, its way and how much that grows, then in bits the way of the strand at both ends, how
    // dark it is there, and its material.
    let mut hair: Vec<[F4; 3]> = Vec::with_capacity(ctx.hair.tris.len());
    let way = |v: V3| {
        let [x, y, z, _] = xyz(v, 0.0);
        let k = 1.0 / (x.abs() + y.abs() + z.abs());
        let out = (-z * k).max(0.0);
        let f = |x: f32| ((x * k + out.copysign(x)) * 2047.0 + 2047.5) as u32;
        f(x) | f(y) << 12
    };
    for (t, a) in ctx.hair.tris.iter().zip(&ctx.hair.attrs) {
        let dark = xyz(a.n2, 0.0).map(|x| (x * 1023.0 + 0.5) as u32);
        let looks = [way(a.n0) | a.mat << 24, way(a.n1) | (a.mat >> 8) << 24, dark[0] | dark[1] << 10 | dark[2] << 20 | (a.mat >> 16) << 30, a.edge];
        hair.push([xyz(t.p0.sub(origin), t.e2.x.to_f32()), xyz(t.e1, t.e2.y.to_f32()), looks.map(f32::from_bits)]);
    }
    if !hair.is_empty() && materials.len() > 1 << 18 {
        return Err("Metal supports up to 262144 materials in a scene with fur; use --cpu".to_owned());
    }
    let a = &ctx.air;
    let mut air = Vec::new();
    if a.lit || a.much > super::rl(0.0) || a.low > super::rl(0.0) || a.wet > super::rl(0.0) {
        air.push(Air {
            wind: xyz(a.wind, a.t.to_f32()),
            more: [a.low.to_f32(), a.wet.to_f32(), a.unit.to_f32(), if ctx.env.img.is_empty() { 2.5 } else { 1.0 }, if a.rain { 0.85 } else { 0.45 }],
            // Depths of samples take 1 GB at most.
            marks: [a.lit as u32, materials.len() as u32 - 1, spp.min(64).min((1 << 28) / (w * h)).max(1) as u32],
        });
    }
    let fall = ctx.fall.concat();
    let world = ctx.world;
    // Drop full turns before rounding away the fractional rotation.
    let rotation = (ctx.env.rot.get() % std::f64::consts::TAU) as f32;
    let (ground_z, ground_id) = ctx.ground.map_or((0.0, u32::MAX), |(z, id)| ((z - origin.z).to_f32(), id as u32));
    let pos = cam.pos.sub(origin);
    let cfg = Config {
        camera: [
            xyz(pos, cam.tan_half.to_f32()),
            xyz(cam.fwd, if cam.ortho { cam.ortho_h.to_f32() } else { 0.0 }),
            xyz(cam.right, cam.aperture.to_f32()),
            xyz(cam.up, cam.focus.to_f32()),
        ],
        params: [ground_z, ctx.clamp.to_f32(), ctx.pix.to_f32(), ctx.emit_total.to_f32()],
        frame: [w as u32, h as u32, spp as u32, bounces],
        counts: [ground_id, lights.len() as u32, emitters.len() as u32, n as u32],
        options: [rs.seed as u32, (rs.seed >> 32) as u32, ctx.opaque.iter().all(|&x| x) as u32, ctx.clear as u32],
        world: [
            xyz(world.top, world.strength.to_f32()),
            xyz(world.horizon, world.physical.to_f32()),
            xyz(world.bottom, world.fog.to_f32()),
            xyz(world.sun_dir, world.sun_strength.to_f32()),
            xyz(world.glow, world.glow_height.to_f32()),
            xyz(world.fog_color, world.fog_height.to_f32()),
            [rotation, (world.sweep.x - origin.x).to_f32(), (world.sweep.y - origin.y).to_f32(), world.sweep.z.to_f32()],
            xyz(world.room, 0.0),
        ],
        image: hdri,
        pos_low: low(pos),
        origin: xyz(origin, 0.0),
    };
    let buffers = [
        blob(slice::from_ref(&cfg)),
        blob(&vertices),
        blob(&attrs),
        blob(&edges),
        blob(&materials),
        blob(&lights),
        blob(&emitters),
        blob(&images),
        blob(&pixels),
        blob(&hair),
        blob(&air),
        blob(&fall),
    ];
    let settings = [exposure as f32, rs.tonemap as f32, bloom, lens];
    let mut rgba = vec![0u8; w * h * 4];
    let mut timing = Timings { build_ms: 0.0, trace_ms: 0.0, finish_ms: 0.0, name: [0; 128] };
    let mut err = [0; 16384];
    // SAFETY: all twelve buffers are live and contain only contiguous initialized
    // scalar data. Bridge.m copies the inputs, waits for completion and returns
    // exactly width * height RGBA pixels before any of these values can be dropped.
    let status = unsafe {
        bob_render(
            SOURCE.as_ptr().cast(),
            buffers.as_ptr(),
            settings.as_ptr(),
            (rs.denoise && spp < 4096) as u32,
            rgba.as_mut_ptr(),
            &mut timing,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if status != 0 {
        return Err(format!("Metal: {} (use --cpu for the reference renderer)", text(&err)));
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    let mut a = Vec::with_capacity(if ctx.clear { w * h } else { 0 });
    for p in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&p[..3]);
        if ctx.clear {
            a.push(p[3]);
        }
    }
    let stats = format!(
        "render backend=metal {w}x{h} spp={spp} bounces={} tris={n} lights={nlights} device=\"{}\" as={:.3}ms trace={:.3}ms finish={:.3}ms",
        ctx.bounces, text(&timing.name), timing.build_ms, timing.trace_ms, timing.finish_ms
    );
    Ok(Image { w, h, rgb, a, stats })
}
