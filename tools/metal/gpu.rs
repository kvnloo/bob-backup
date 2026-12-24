//! Translate the evaluated Bob scene to the packed buffers in shaders/Shared.metal.
//! No intermediate files or second interpretation of the .pipe language.
use super::{Cam, Ctx, Image, Material, Place, RLight, Real, RenderSettings, V3};
use std::ffi::{c_char, c_void};
use std::mem::size_of_val;
use std::slice;

// Compile once per process via Metal. A built binary is independent of the source tree.
static SOURCE: &str = concat!(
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
pub(super) struct Config {
    camera: [F4; 4],
    params: F4,
    frame: U4,
    counts: U4,
    options: U4,
    world: [F4; 9],
    image: U4,
    pos_low: F4,
    forward_low: F4,
    origin: F4,
    ground: Ground,
}

#[repr(C)]
#[derive(Default)]
struct Ground {
    projection: F4,
    phase: F4,
    rings: F4,
    ripple: [F4; 3],
    boards: [[F4; 2]; 1],
    pattern: [[F4; 2]; 9],
    wear: [[F4; 2]; 7],
    rough: [[F4; 2]; 5],
}

// Keep integer lattice coordinates separate from sub-cell offsets. Bob scales
// the lookup by 2.03 each octave, so each needs its own world-space offset.
fn lattice(out: &mut [[F4; 2]], mut p: V3) {
    for pair in out {
        let axis = |x: Real| x.get().round().clamp(-4.6e18, 4.6e18) as f32;
        let cell = [axis(p.x), axis(p.y), axis(p.z), 0.0];
        let base = super::vf(cell[0] as f64, cell[1] as f64, cell[2] as f64);
        *pair = [cell, xyz(p.sub(base), 0.0)];
        p = p.mul(Real(2.03));
    }
}

#[test]
fn lattice_keeps_subcell_offsets_across_octaves() {
    let mut layers = [[[0.0; 4]; 2]; 3];
    let mut x = -16_777_217.25;
    lattice(&mut layers, super::vf(x, 0.0, 0.0));
    for [cell, offset] in layers {
        assert_eq!(cell[0].fract(), 0.0);
        assert!((f64::from(cell[0]) + f64::from(offset[0]) - x).abs() < 1e-6);
        x *= 2.03;
    }
}

impl Ground {
    fn prepare(&mut self, m: &Material, anchor: V3) {
        use super::{vf, SH_ALPINE, SH_BRICK, SH_MARBLE, SH_NOISE, SH_RIPPLE, SH_VORONOI, SH_WAVE, SH_WOOD};
        let q = anchor.mul(m.shader_scale);
        let phase = |v: Real| (v.get() % 2.0) as f32;
        self.phase = [phase(q.x), phase(q.y), phase(q.z), 1.0];
        let a = &mut self.pattern;
        match m.sk {
            SH_NOISE | SH_ALPINE => {
                lattice(&mut a[..5], q);
                if m.sk == SH_ALPINE { lattice(&mut a[5..8], q.mul(Real(5.0))); }
            }
            SH_VORONOI => lattice(&mut a[..1], q),
            SH_RIPPLE => {
                lattice(&mut a[..4], q);
                let mut frequency = 1.0_f64;
                for [cell, offset] in &mut a[..4] {
                    cell[3] = frequency as f32;
                    offset[3] = (frequency - f64::from(cell[3])) as f32;
                    frequency *= 2.03;
                }
            }
            SH_BRICK => {
                let brick = V3 { z: q.z * 1.6, ..q };
                lattice(&mut a[..3], brick.mul(Real(3.0)));
                // Mortar repeats every two units, but each brick hashes its absolute row and column.
                let even = |x: Real| (x.get() * 0.5).trunc() * 2.0;
                let base = vf(even(q.x), even(q.y), even(brick.z));
                self.phase = xyz(brick.sub(base), 1.0);
                lattice(&mut a[3..4], base);
            }
            SH_WAVE => {
                self.phase[0] = (q.x.get() % std::f64::consts::PI) as f32;
                lattice(&mut a[..3], q.mul(Real(0.5)));
            }
            SH_MARBLE => {
                self.phase[0] = ((q.x.get() * 0.6 + q.z.get() * 0.4) % std::f64::consts::PI) as f32;
                lattice(&mut a[..6], q.mul(Real(0.8)));
                lattice(&mut a[6..], q.mul(Real(3.0)));
            }
            SH_WOOD => {
                let w = m.snow.get().abs();
                let len = if m.snow.get() < 0.0 { 1e4 } else { 7.0 };
                if w > 0.0 {
                    lattice(&mut self.boards, vf(anchor.x.get() / (len * w), anchor.y.get() / w, 0.0));
                }
                let (y, z) = (q.y.get(), q.z.get() * 1.6);
                let r = y.hypot(z);
                self.rings = [y as f32, z as f32, r as f32, ((r * 8.0).fract() / 8.0) as f32];
                lattice(&mut a[..3], q.hadamard(vf(0.35, 0.7, 0.7)));
                lattice(&mut a[3..4], q.hadamard(vf(0.8, 24.0, 24.0)));
                lattice(&mut a[4..5], q.hadamard(vf(2.0, 80.0, 80.0)));
                lattice(&mut a[5..6], q.hadamard(vf(7.0, 130.0, 130.0)));
                let ring = (r * 8.0) as i64;
                a[6][0][0] = f32::from_bits(ring as u32);
                a[6][0][1] = f32::from_bits((ring >> 32) as u32);
            }
            _ => {}
        }
        if m.fx.y.get() > 0.0 {
            lattice(&mut self.wear[..4], anchor.mul(Real(25.0)));
            lattice(&mut self.wear[4..], super::turn(anchor).mul(Real(250.0)));
        }
        if m.rough_var.get() > 0.0 {
            lattice(&mut self.rough, super::turn(anchor).mul(Real(30.0)));
        }
    }
}

#[repr(C)]
struct RawMat {
    fields: [F4; 15],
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
    assert!(std::mem::size_of::<Config>() == 71 * 16);
    assert!(std::mem::size_of::<RawMat>() == 19 * 16);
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
        rgb: *mut u8,
        alpha: *mut u8,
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

// A positive parameter can consume random draws even when it rounds to zero.
fn sampled(v: Real) -> f32 {
    if v.get() > 0.0 { v.to_f32().max(f32::MIN_POSITIVE) } else { v.to_f32() }
}

fn low(v: V3) -> F4 {
    let residual = |x: Real| (x.get() - f64::from(x.to_f32())) as f32;
    [residual(v.x), residual(v.y), residual(v.z), 0.0]
}

// Use part coordinates only where they are smaller across the entire mesh.
// A long wall can extend back to the scene origin along just one axis.
fn photo_origin(origin: V3, centre: V3, span: V3) -> (V3, u32) {
    let mut axes = 0;
    let mut pick = |k| {
        if (centre.axis(k) - origin.axis(k)).get().abs() > span.axis(k).get() {
            axes |= 1 << k;
            centre.axis(k)
        } else {
            origin.axis(k)
        }
    };
    (V3 { x: pick(0), y: pick(1), z: pick(2) }, axes)
}

#[test]
fn photo_origin_keeps_long_axes_in_scene_space() {
    let c = V3 { x: Real(-100.0), y: Real(50.0), z: Real(100.0) };
    let span = V3 { x: Real(1.0), y: Real(100.0), z: Real(1.0) };
    let (anchor, axes) = photo_origin(V3::zero(), c, span);
    assert_eq!(axes, 0b101);
    assert_eq!(anchor, V3 { y: Real(0.0), ..c });
}

fn material(m: &Material, tex: Place, origin: V3, photo_axes: u32) -> RawMat {
    let centre = tex.0.sub(origin);
    // Window hashes are exactly representable in f32. Round each strict
    // upper bound up so a hash just below it cannot become a tie.
    let cutoff = |v: Real| {
        let x = sampled(v);
        if f64::from(x) < v.get() { x.next_up() } else { x }
    };
    let lit = cutoff(m.lit);
    // Compute the face seeds and both tints before the part centre rounds to f32.
    let (window_faces, tint_pair, floor_cutoff) = if m.sk == super::SH_WINDOWS {
        let f = tex.0.x * 7.3 + tex.0.y * 3.1;
        let faces = [(f - 5.0).to_i64_in(), (f + 5.0).to_i64_in()];
        let tint = faces.map(|n| (super::again(Real(n as f64 * 0.017)).get() * 65535.0).round() as u32);
        (faces, tint[0] | tint[1] << 16, cutoff(if m.lit.get() > 0.0 { m.lit * 0.3 } else { Real(0.15) }))
    } else {
        ([0; 2], 0, 0.0)
    };
    let parameter = match m.sk {
        super::SH_ALPINE if m.snow.get() == 0.0 => (tex.1 * 0.35).to_f32(),
        super::SH_ALPINE => (m.snow - tex.0.z).to_f32(),
        _ => m.snow.to_f32(),
    };
    let unit = |v: Real| sampled(v).clamp(0.0, 1.0);
    // Keep strict comparisons in the glass sampler and denoiser guides on Bob's side of a tie.
    let guide = |v: Real| {
        let x = sampled(v);
        if x == 0.5 && v.get() > 0.5 { x.next_up() } else { x }
    };
    let below = |v: Real, limit: f64| {
        let x = v.to_f32();
        if x == limit as f32 && v.get() < limit { x.next_down() } else { x }
    };
    let mut rough = below(m.roughness, 0.15);
    if rough == 0.03 && m.roughness.get() > 0.03 {
        rough = rough.next_up();
    }
    let c = m.color;
    let alpha = m.alpha.get().clamp(0.0, 1.0);
    // Subtract before rounding so 0.999 alpha stays at the shadow cutoff.
    let uncovered = below(Real(1.0 - alpha), 1e-3);
    let last = ((alpha * 4294967296.0).ceil() - 1.0) as u32;
    let aspect = (1.0 - 0.9 * unit(m.aniso)).sqrt();
    let local = m.fin > 1 || photo_axes != 0 || m.sk != 0 || m.fx.y.get() > 0.0 || m.rough_var.get() > 0.0
        || (aspect < 1.0 && m.brush != 0);
    let mut tex_low = low(centre);
    tex_low[3] = f32::from_bits(photo_axes);
    let r = m.sss_radius;
    let inv_radius = |v: Real| v.get().max(1e-7).recip() as f32;
    // Take the log before a near-white tint rounds to one.
    let (tint, inv_depth) = super::medium(m);
    let absorbing = inv_depth.get() > 0.0;
    let extinction = |x: Real| if absorbing { (-x.get().ln() * inv_depth.get()) as f32 } else { 0.0 };
    let shadow = alpha * m.transmission.get().clamp(0.0, 1.0) * (1.0 - m.metallic.get().clamp(0.0, 1.0));
    RawMat {
        fields: [
            [below(c.x, 0.03), below(c.y, 0.03), below(c.z, 0.03), f32::from(alpha > 0.0)],
            xyz(m.color2, m.shader_scale.to_f32()),
            xyz(m.emissive.mul(m.emission_strength), lit),
            [guide(m.metallic), rough, guide(m.transmission).clamp(0.0, 1.0), m.ior.to_f32().max(1.0001)],
            [unit(m.clearcoat), unit(m.sheen), aspect, f32::from(absorbing)],
            [m.sk as f32, m.bump.to_f32(), parameter, m.tscale.to_f32()],
            [f32::from(local), m.fx.y.to_f32(), sampled(m.fx.z), unit(m.sss)],
            xyz(m.edge, m.rough_var.to_f32()),
            xyz(centre, tex.1.to_f32()),
            [inv_radius(r.x), inv_radius(r.y), inv_radius(r.z), f32::from_bits(last)],
            xyz(m.sss_color, uncovered),
            [extinction(tint.x), extinction(tint.y), extinction(tint.z), shadow as f32],
            xyz(tex.2, m.fin as f32),
            xyz(tex.3, m.fin_k.to_f32()),
            [f32::from(m.rest != 0), r.max_comp().to_f32(), super::head_on(m.ior).to_f32(), floor_cutoff],
        ],
        maps: [m.ti[3] as u32, m.ti[4] as u32, 0, tint_pair],
        images: [m.ti[0] as u32, m.ti[1] as u32, m.ti[2] as u32, m.brush as u32],
        tex_low,
        window_faces,
    }
}

fn light(l: &RLight, origin: V3) -> [F4; 7] {
    // Bob has already collapsed sub-threshold sun disks to delta lights.
    let cap = 1.0 - l.cos_max.get();
    let pdf = if cap > 0.0 { (std::f64::consts::TAU * cap).recip() as f32 } else { 0.0 };
    // Squared chord length is 2(1 - cos). Narrow cones lose their width in f32 cosine space.
    let outer = 2.0 * (1.0 - l.cos_out.get());
    let falloff = 0.5 / (l.cos_in.get() - l.cos_out.get()).max(1e-6);
    [
        xyz(l.pos.sub(origin), l.kind as f32),
        xyz(l.dir, l.size.to_f32()),
        xyz(l.t, sampled(l.radius)),
        xyz(l.b, cap as f32),
        xyz(l.color, l.power.to_f32()),
        xyz(l.le, if l.camera { 1.0 } else { 0.0 }),
        [outer as f32, falloff as f32, l.size2.to_f32(), if l.kind == 3 { pdf } else { f32::from(l.soft) }],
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

// Index the first UV or rest triple. Rounded corners immediately precede it.
// The high bit marks smooth triangles: at most u32::MAX / 3 triples fit.
fn pack_edges(out: &mut Vec<F4>, src: &[V3], m: &Material, centre: V3, t: &super::Tri, area: V3) -> u32 {
    let hard = [0, 1, 2].map(|i| m.fx.x.get() > 0.0 && src[i].len2().get() > 0.0);
    let rounded = hard.contains(&true);
    if rounded {
        let mut corners = [[0.0; 4]; 3];
        // Store altitudes in rounding radii so a hit only needs its barycentric weight.
        let scale = area.len().get() / m.fx.x.get();
        for (k, side) in [t.e2.sub(t.e1), t.e2, t.e1].into_iter().enumerate() {
            if hard[k] {
                let height = (scale / side.len().get().max(1e-30)) as f32;
                corners[k] = xyz(src[k], height.clamp(f32::MIN_POSITIVE, f32::MAX));
            }
        }
        out.extend(corners);
    }
    let edge = (out.len() / 3) as u32;
    if m.tscale.get() < 0.0 {
        let i = (-m.tscale.get()) as usize;
        out.extend(src[i..i + 3].iter().map(|&v| xyz(v, 0.0)));
    }
    if m.rest != 0 {
        let i = m.rest as usize;
        out.extend(src[i..i + 3].iter().map(|&v| xyz(v.sub(centre), 0.0)));
    }
    if rounded { edge } else { edge | (1 << 31) }
}

#[test]
fn smooth_triangles_keep_only_required_edge_records() {
    let zero = V3::zero();
    let x = super::vf(1.0, 0.0, 0.0);
    let t = super::Tri { p0: zero, e1: x, e2: super::vf(0.0, 1.0, 0.0) };
    let mut m = Material::default_mat();
    let mut src = [zero; 15];
    let mut out = Vec::new();
    let mut pack = |m: &Material, src: &[V3]| pack_edges(&mut out, src, m, x, &t, t.e1.cross(t.e2));
    assert_eq!(pack(&m, &src), 1 << 31);
    m.fx.x = Real(0.5);
    src[1] = x;
    assert_eq!(pack(&m, &src), 1);
    src[1] = zero;
    m.tscale = Real(-6.0);
    m.rest = 12;
    src[6] = x;
    assert_eq!(pack(&m, &src), (1 << 31) | 1);
    assert_eq!(out.len(), 9);
    assert_eq!(out[1], xyz(x, 2.0));
    assert_eq!(out[3], xyz(x, 0.0));
    assert_eq!(out[6], xyz(zero.sub(x), 0.0));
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
    (moment, last): (usize, bool),
) -> Result<Image, String> {
    let bounces = u32::try_from(ctx.bounces).map_err(|_| "Metal bounce count exceeds 32 bits".to_owned())?;
    let bloom = if ctx.clear { 0.0 } else { bloom.to_f32().min(1.0) };
    let lens = if ctx.clear { 0.0 } else { rs.lens.to_f32() };
    if w.saturating_mul(h) > 1 << 25 {
        return Err("Metal image exceeds the pixel limit".to_owned());
    }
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
    let aperture = sampled(cam.aperture);
    let floor = ctx.ground.map_or(0.0, |(z, _)| z.get());
    let mut vertices = Vec::with_capacity(n * 3);
    let mut attrs = Vec::with_capacity(n);
    let mut edges = Vec::with_capacity(ctx.edges.len());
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
        let area = t.e1.cross(t.e2);
        let ng = area.norm_in();
        let centre = ctx.tex[a.mat as usize].0;
        let edge = if a.edge == u32::MAX { u32::MAX } else {
            pack_edges(&mut edges, &ctx.edges[3 * a.edge as usize..], &ctx.mats[a.mat as usize], centre, t, area)
        };
        let plane = t.p0.sub(centre).dot(ng);
        attrs.push([
            xyz(a.n0, f32::from_bits(a.mat)), xyz(a.n1, f32::from_bits(edge)),
            xyz(a.n2, t.p0.sub(origin).dot(ng).to_f32()), xyz(ng, plane.to_f32()),
        ]);
    }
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
    let texels = ctx.imgs.iter().fold(0usize, |n, img| n.saturating_add(img.px.len()));
    if texels > u32::MAX as usize {
        return Err("Metal texture index exceeds 32 bits".to_owned());
    }
    let mut offsets = Vec::with_capacity(ctx.imgs.len());
    let mut pixels = Vec::with_capacity(texels);
    let mut hdri = [0; 4];
    for (i, img) in ctx.imgs.iter().enumerate() {
        offsets.push(pixels.len() as u32);
        if i + 1 == ctx.imgs.len() && !ctx.env.img.is_empty() {
            hdri = pack_env(ctx.env, &mut pixels);
        } else {
            pixels.extend(img.px.iter().map(|&p| xyz(p, 0.0)));
        }
    }
    let mut ground = Ground::default();
    let mut anchor = origin;
    if let Some((z, id)) = ctx.ground {
        let m = &ctx.mats[id];
        let extent = cam.pos.x.get().abs().max(cam.pos.y.get().abs()).max(floor.abs());
        // Rebase when float spacing can exceed the pattern's cell boundary bias.
        if extent * m.shader_scale.get().abs().max(1.0) * f32::EPSILON as f64 > 1.234e-4
            && (m.sk != 0 || m.ti != [0; 5] || m.fx.y.get() > 0.0 || m.rough_var.get() > 0.0) {
            anchor = V3 { x: cam.pos.x, y: cam.pos.y, z };
            let height = z - cam.pos.z;
            ground.projection[2] = height.to_f32();
            // Project the centre ray before rounding for long, narrow views.
            if !cam.ortho && cam.aperture.get() == 0.0 && cam.fwd.z.get().abs() > 2.0 * cam.tan_half.get() {
                let shift = cam.fwd.mul(Real(height.get() / cam.fwd.z.get()));
                anchor.x = anchor.x + shift.x;
                anchor.y = anchor.y + shift.y;
                ground.projection = [shift.x.to_f32(), shift.y.to_f32(), height.to_f32(), cam.fwd.z.to_f32()];
            }
            ground.prepare(m, anchor);
            if m.sk == super::SH_RIPPLE {
                // Split the 24-bit significand between screen position and camera steps.
                let bits = 12_u32.saturating_sub(w.max(h).max(1).ilog2()).max(1);
                let grid = (1 << bits) as f32;
                let subpixel = Real(ctx.pix.get() / f64::from(grid));
                let tilt = cam.right.dot(cam.fwd).get() * subpixel.get();
                ground.phase = [grid, 1.0 / (4294967296.0 * grid), tilt as f32, bits as f32];
                // Ripples use four lattice levels. Store projected lens axes for
                // the nearest sixteenth turn in the next four slots.
                if aperture > 0.0 && !cam.ortho {
                    let radius = Real(0.5 * cam.aperture.get() / cam.focus.get());
                    let axis = |v: V3| {
                        let p = v.mul(radius);
                        let [x, y, ..] = low(p);
                        [p.x.to_f32(), p.y.to_f32(), x, y]
                    };
                    for (i, pair) in ground.pattern[4..8].iter_mut().enumerate() {
                        let (s, c) = (i as f64 * std::f64::consts::FRAC_PI_8).sin_cos();
                        *pair = [axis(cam.right.mul(Real(c)).add(cam.up.mul(Real(s)))),
                                 axis(cam.up.mul(Real(c)).sub(cam.right.mul(Real(s))))];
                    }
                }
                let span = 1.0 + ctx.pix.get() * w as f64 + 2.0 * cam.tan_half.get();
                let step = (span.log2().ceil() - 23.0).exp2();
                let split = |v: V3| {
                    let x = (v.x.get() / step).round() * step;
                    let y = (v.y.get() / step).round() * step;
                    [x as f32, y as f32, (v.x.get() - x) as f32, (v.y.get() - y) as f32]
                };
                ground.ripple = [split(cam.right.mul(subpixel)), split(cam.up.mul(subpixel)), split(cam.fwd)];
            }
        }
    }
    // Keep only fractional tile offsets before converting to float. The same
    // image can have different scales on different parts.
    let mut images = Vec::new();
    let mut materials = Vec::with_capacity(ctx.mats.len());
    for (m, &tex) in ctx.mats.iter().zip(ctx.tex) {
        let origin = if m.rest == 0 { origin } else { V3::zero() };
        let (tile, axes) = if m.ti == [0; 5] {
            (V3::zero(), 0)
        } else {
            let (anchor, axes) = match bounds.get(materials.len()) {
                Some(&(lo, hi)) => photo_origin(origin, tex.0, hi.sub(lo)),
                None => (anchor, 0),
            };
            (anchor.mul(Real(if m.tscale.get() < 0.0 { 1.0 } else { m.tscale.get().recip() })), axes)
        };
        let mut raw = material(m, tex, origin, axes);
        if m.ti[2] != 0 && ctx.imgs.get(m.ti[2] as usize - 1).is_some_and(|im| im.slopes) {
            raw.maps[2] = 1;
        }
        for id in raw.images[..3].iter_mut().chain(&mut raw.maps[..2]) {
            if *id == 0 { continue; }
            let i = *id as usize - 1;
            let img = ctx.imgs.get(i).ok_or("missing texture referenced by a material")?;
            if img.px.is_empty() { return Err("empty texture referenced by a material".to_owned()); }
            let aspect = img.w as f64 / img.h as f64;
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
    let sun_z = world.sun_dir.z;
    let sky_scale = 4.0 * world.sun_strength * world.strength * super::smooth_step(Real(-0.12), Real(0.0), sun_z);
    let indirect = if world.physical.get() > 0.0 {
        super::sky_tr(world, sun_z, Real(0.15)).mul(Real(0.2))
    } else {
        V3::zero()
    };
    let (ground_z, ground_id, ground_opaque) = ctx.ground.map_or((0.0, u32::MAX, false), |(z, id)| {
        ((z - origin.z).to_f32(), id as u32, ctx.opaque[id])
    });
    let pos = cam.pos.sub(origin);
    let mut pos_low = low(pos);
    let slope = cam.up.z.get() * cam.tan_half.get();
    let horizon = if slope > 0.0 && cam.fwd.z.get().abs() <= slope {
        (1.0 + cam.fwd.z.get() / slope) * (h as f64 * 0.5)
    } else { -1.0 };
    pos_low[3] = f32::from_bits((horizon.fract() * 4294967296.0).round() as u32);
    let mut forward_low = low(cam.fwd);
    if ctx.ground.is_some() && !cam.ortho && aperture == 0.0 && horizon < 0.0 && ground.phase[3] == 0.0 {
        forward_low[3] = (floor - cam.pos.z.get()) as f32;
    }
    let cfg = Config {
        camera: [
            xyz(pos, cam.tan_half.to_f32()),
            xyz(cam.fwd, if cam.ortho { cam.ortho_h.to_f32() } else { 0.0 }),
            xyz(cam.right, aperture),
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
            xyz(world.sun_dir, sky_scale.to_f32()),
            xyz(world.glow, world.glow_height.to_f32()),
            xyz(world.fog_color.mul(world.strength), world.fog_height.to_f32()),
            [rotation, (world.sweep.x - origin.x).to_f32(), (world.sweep.y - origin.y).to_f32(), world.sweep.z.to_f32()],
            xyz(world.room, exposure as f32),
            xyz(indirect, f32::from(ground_opaque)),
        ],
        image: hdri,
        pos_low,
        forward_low,
        origin: xyz(origin, horizon.floor() as f32),
        ground,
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
    // CUDA and HIP keep intermediate shutter samples on the card.
    let count = if last { w * h } else { 0 };
    let alpha = if ctx.clear { count } else { 0 };
    let mut rgb = Vec::with_capacity(count * 3);
    let mut a = Vec::with_capacity(alpha);
    let mut timing = Timings { build_ms: 0.0, trace_ms: 0.0, finish_ms: 0.0, name: [0; 128] };
    let mut err = [0; 16384];
    // SAFETY: all twelve buffers are live and contain only contiguous initialized
    // scalar data. Bridge.m copies the inputs, waits for completion and returns
    // packed RGB followed by one byte of coverage per pixel for transparent scenes.
    let status = unsafe {
        bob_render(
            SOURCE.as_ptr().cast(),
            buffers.as_ptr(),
            settings.as_ptr(),
            (rs.denoise && spp < 4096) as u32,
            if last { rgb.as_mut_ptr() } else { std::ptr::null_mut() },
            a.as_mut_ptr(),
            &mut timing,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if status != 0 {
        return Err(format!("Metal: {} (use --cpu for the reference renderer)", text(&err)));
    }
    if !last {
        return Ok(Image { w, h: 0, rgb, a, stats: String::new() });
    }
    // SAFETY: bob_render initialized the RGB plane and any requested alpha plane.
    unsafe {
        rgb.set_len(count * 3);
        a.set_len(alpha);
    }
    let spp = spp * (moment + 1);
    let stats = format!(
        "render backend=metal {w}x{h} spp={spp} bounces={} tris={n} lights={nlights} device=\"{}\" as={:.3}ms trace={:.3}ms finish={:.3}ms",
        ctx.bounces, text(&timing.name), timing.build_ms, timing.trace_ms, timing.finish_ms
    );
    Ok(Image { w, h, rgb, a, stats })
}
