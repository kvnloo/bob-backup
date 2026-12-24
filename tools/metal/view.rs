//! `bob-metal view model.pipe`: a native window that draws the scene with Bob's Metal path tracer.
//!
//! This is a submodule of `cli` like frames.rs, so it calls Bob's own evaluation and renderer: the
//! window shows what a final render gives. One thread checks the script and the textures and
//! meshes it names every 30 ms and evaluates it again when they change. While the camera moves,
//! it adapts resolution and samples to hold 30 fps; when the camera stops it adds short
//! full-resolution passes until the image is clean. View.m (AppKit) only shows the image and
//! passes raw input events. What each gesture does comes from ~/.config/bob/view.conf, which is
//! read again whenever it is saved.
use super::{eval_loaded, parse_opts, prepare_frame, read_script, render_image, Interp, Opts};
use crate::math::{vf, V3};
use crate::real::Real;
use crate::text::Fail;
use std::ffi::{c_char, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

extern "C" {
    fn view_main(title: *const c_char);
    fn view_present(rgb: *const u8, w: usize, h: usize);
    fn view_status(text: *const c_char, error: i32);
}

/// Orbit camera, Z up: `yaw` and `pitch` give the direction from the target to the camera.
#[derive(Clone, Copy)]
struct Orbit {
    target: [f64; 3],
    yaw: f64,
    pitch: f64,
    dist: f64,
    fov: f64,
}

impl Orbit {
    fn pos(&self) -> [f64; 3] {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        let t = self.target;
        [t[0] + self.dist * cp * self.yaw.cos(), t[1] + self.dist * cp * self.yaw.sin(), t[2] + self.dist * sp]
    }
    fn from(pos: [f64; 3], target: [f64; 3], fov: f64) -> Orbit {
        let d = [pos[0] - target[0], pos[1] - target[1], pos[2] - target[2]];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
        Orbit { target, yaw: d[1].atan2(d[0]), pitch: (d[2] / dist).clamp(-1.0, 1.0).asin(), dist, fov }
    }
    /// Camera basis as Bob builds it: (position, forward, right, up).
    fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        (self.pos(), [-cp * cy, -cp * sy, -sp], [-sy, cy, 0.0], [-sp * cy, -sp * sy, cp])
    }
}

struct State {
    orbit: Option<Orbit>,
    /// The script's own camera, when it sets one.
    script_cam: Option<Orbit>,
    /// A camera that frames every part, as Bob's frame_camera does.
    framed: Option<Orbit>,
    width: usize,
    height: usize,
    scale: f64,
    generation: u64,
    last_gesture: Instant,
    reload: bool,
    /// Height of Bob's ground plane (below the lowest part), when the script keeps it.
    ground: Option<f64>,
    /// Triangles of the visible parts (9 coordinates each), to find what is under the cursor.
    triangles: Arc<Vec<[f64; 9]>>,
    /// Point to orbit around, picked when a mouse button goes down.
    pivot: Option<[f64; 3]>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

fn shared() -> &'static Shared {
    static S: OnceLock<Shared> = OnceLock::new();
    S.get_or_init(|| Shared {
        state: Mutex::new(State {
            orbit: None,
            script_cam: None,
            framed: None,
            width: 1100,
            height: 800,
            scale: 2.0,
            generation: 0,
            last_gesture: Instant::now(),
            reload: false,
            ground: None,
            triangles: Arc::new(Vec::new()),
            pivot: None,
        }),
        wake: Condvar::new(),
    })
}

fn change(f: impl FnOnce(&mut State)) {
    let s = shared();
    let mut st = s.state.lock().unwrap();
    f(&mut st);
    st.generation += 1;
    st.last_gesture = Instant::now();
    s.wake.notify_all();
}

// --- Controls, configurable in ~/.config/bob/view.conf (read again when saved) ---

#[derive(Clone, Copy, PartialEq, Debug)]
enum Action {
    Orbit,
    Pan,
    Zoom,
    None,
    ScriptCamera,
    FrameAll,
    Reload,
}

impl Action {
    fn parse(s: &str) -> Option<Action> {
        Some(match s {
            "orbit" => Action::Orbit,
            "pan" => Action::Pan,
            "zoom" => Action::Zoom,
            "none" => Action::None,
            "script_camera" => Action::ScriptCamera,
            "frame_all" => Action::FrameAll,
            "reload" => Action::Reload,
            _ => return None,
        })
    }
}

const DEFAULT_CONF: &str = "\
# Controls for `bob view`. Changes apply when you save, without restarting the viewer.
#
# Gestures: drag.left, drag.middle, drag.right, scroll, pinch, rotate.
# Combine them with modifier keys: shift+, ctrl+, alt+, cmd+ (e.g. shift+drag.left).
# Gesture actions: orbit, pan, zoom, none. Orbit turns around the point under the cursor
# and zoom moves toward it.
# Keys (key.X): script_camera, frame_all, reload, none. q and cmd-w always close the window.

drag.left = orbit
drag.middle = pan
drag.right = pan
shift+drag.left = pan
scroll = zoom
pinch = zoom
rotate = orbit

key.c = script_camera
key.f = frame_all
key.r = reload

# Sensitivity (1 = default) and direction
speed.orbit = 1
speed.pan = 1
speed.zoom = 1
invert.zoom = no
invert.orbit_vertical = no
";

struct Controls {
    bindings: Vec<(String, Action)>,
    orbit_speed: f64,
    pan_speed: f64,
    zoom_speed: f64,
    invert_zoom: bool,
    invert_vertical: bool,
}

impl Controls {
    fn parse(text: &str) -> (Controls, Vec<String>) {
        let mut c = Controls {
            bindings: Vec::new(),
            orbit_speed: 1.0,
            pan_speed: 1.0,
            zoom_speed: 1.0,
            invert_zoom: false,
            invert_vertical: false,
        };
        let mut errors = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                errors.push(format!("line {}: missing '='", n + 1));
                continue;
            };
            let (k, v) = (k.trim().to_lowercase(), v.trim().to_lowercase());
            let yes = matches!(v.as_str(), "yes" | "true" | "on" | "1");
            match k.as_str() {
                "speed.orbit" | "speed.pan" | "speed.zoom" => match v.parse::<f64>() {
                    Ok(x) if x > 0.0 => match k.as_str() {
                        "speed.orbit" => c.orbit_speed = x,
                        "speed.pan" => c.pan_speed = x,
                        _ => c.zoom_speed = x,
                    },
                    _ => errors.push(format!("line {}: '{v}' is not a positive number", n + 1)),
                },
                "invert.zoom" => c.invert_zoom = yes,
                "invert.orbit_vertical" => c.invert_vertical = yes,
                _ => match Action::parse(&v) {
                    Some(a) => {
                        let key = binding_key(&k);
                        c.bindings.retain(|(g, _)| *g != key);
                        c.bindings.push((key, a));
                    }
                    None => errors.push(format!("line {}: unknown action '{v}'", n + 1)),
                },
            }
        }
        (c, errors)
    }
    /// The action bound to a gesture with these modifiers, falling back to the bare gesture.
    fn action(&self, gesture: &str, mods: u32) -> Action {
        let with = binding_key(&format!("{}{gesture}", modifier_prefix(mods)));
        let find = |g: &str| self.bindings.iter().find(|(k, _)| k == g).map(|(_, a)| *a);
        find(&with).or_else(|| if mods == 0 { None } else { find(gesture) }).unwrap_or(Action::None)
    }
}

/// "shift+ctrl+drag.left" with its modifiers in a fixed order, so either spelling matches.
fn binding_key(k: &str) -> String {
    let mut parts: Vec<&str> = k.split('+').map(str::trim).collect();
    let gesture = parts.pop().unwrap_or("");
    let mut out: Vec<&str> = ["cmd", "ctrl", "alt", "shift"].into_iter().filter(|m| parts.contains(m)).collect();
    out.push(gesture);
    out.join("+")
}

/// Modifier bits from View.m: 1 shift, 2 ctrl, 4 alt, 8 cmd.
fn modifier_prefix(mods: u32) -> String {
    let mut s = String::new();
    for (bit, name) in [(8, "cmd"), (2, "ctrl"), (4, "alt"), (1, "shift")] {
        if mods & bit != 0 {
            s.push_str(name);
            s.push('+');
        }
    }
    s
}

fn conf_path() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config/bob/view.conf")
}

fn controls() -> &'static Mutex<Controls> {
    static C: OnceLock<Mutex<Controls>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Controls::parse(DEFAULT_CONF).0))
}

/// Reads the controls file, writing the defaults first when it does not exist.
fn load_controls() -> Vec<String> {
    let path = conf_path();
    if !path.exists() {
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&path, DEFAULT_CONF);
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| DEFAULT_CONF.to_owned());
    let (c, errors) = Controls::parse(&text);
    *controls().lock().unwrap() = c;
    errors
}

/// Turns the camera around `pivot` (or the target). Camera and target turn together, so the pivot
/// stays where it is on screen.
fn orbit(o: &mut Orbit, dx: f64, dy: f64, c: &Controls, pivot: Option<[f64; 3]>) {
    let k = 0.008 * c.orbit_speed;
    let dy = if c.invert_vertical { -dy } else { dy };
    let dyaw = -dx * k;
    let pitch = (o.pitch + dy * k).clamp(-1.55, 1.55);
    let dpitch = pitch - o.pitch;
    if let Some(p) = pivot {
        let mut rel = [o.target[0] - p[0], o.target[1] - p[1], o.target[2] - p[2]];
        // Raising the pitch turns around the horizontal axis (sin yaw, -cos yaw, 0).
        rel = rotate(rel, [o.yaw.sin(), -o.yaw.cos(), 0.0], dpitch);
        rel = rotate(rel, [0.0, 0.0, 1.0], dyaw);
        o.target = [p[0] + rel[0], p[1] + rel[1], p[2] + rel[2]];
    }
    o.yaw += dyaw;
    o.pitch = pitch;
}

/// Rodrigues' rotation of `v` by `a` radians around the unit axis `k`.
fn rotate(v: [f64; 3], k: [f64; 3], a: f64) -> [f64; 3] {
    let (s, c) = a.sin_cos();
    let kxv = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
    let kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    [0, 1, 2].map(|i| v[i] * c + kxv[i] * s + k[i] * kv * (1.0 - c))
}

/// The point under the cursor (-1 to 1, y up): the nearest visible part the ray hits, else the
/// ground, else the plane through the target facing the camera.
fn pick(o: &Orbit, cursor: (f64, f64), aspect: f64, tris: &[[f64; 9]], ground: Option<f64>) -> [f64; 3] {
    let (pos, fwd, right, up) = o.basis();
    let t = (o.fov.to_radians() * 0.5).tan();
    let mut d = [0, 1, 2].map(|i| fwd[i] + right[i] * cursor.0 * t * aspect + up[i] * cursor.1 * t);
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    d = d.map(|x| x / n);
    let mut best = f64::INFINITY;
    for tr in tris {
        // Möller-Trumbore
        let e1 = [tr[3] - tr[0], tr[4] - tr[1], tr[5] - tr[2]];
        let e2 = [tr[6] - tr[0], tr[7] - tr[1], tr[8] - tr[2]];
        let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
        if det.abs() < 1e-18 {
            continue;
        }
        let inv = 1.0 / det;
        let s = [pos[0] - tr[0], pos[1] - tr[1], pos[2] - tr[2]];
        let u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let dist = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        if dist > 0.0 && dist < best {
            best = dist;
        }
    }
    if best.is_infinite() {
        if let Some(z) = ground.filter(|&z| (pos[2] - z) * d[2] < 0.0) {
            best = (z - pos[2]) / d[2];
        }
    }
    if best.is_infinite() {
        best = o.dist / (d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]).max(1e-6);
    }
    [0, 1, 2].map(|i| pos[i] + d[i] * best)
}

/// Moves camera and target in the screen plane, scaled at the depth of `grab` (the point picked
/// when the button went down) so that point stays under the cursor.
fn pan(o: &mut Orbit, dx: f64, dy: f64, height_pt: f64, c: &Controls, grab: Option<[f64; 3]>) {
    let (pos, fwd, right, up) = o.basis();
    let depth = grab.map_or(o.dist, |g| (0..3).map(|i| (g[i] - pos[i]) * fwd[i]).sum::<f64>()).max(o.dist * 1e-3);
    let k = 2.0 * depth * (o.fov.to_radians() * 0.5).tan() / height_pt * c.pan_speed;
    for i in 0..3 {
        o.target[i] += (-dx * right[i] + dy * up[i]) * k;
    }
}

/// `amount` > 0 moves closer. Camera and target scale about `point`, which stays put on screen.
fn zoom(o: &mut Orbit, amount: f64, point: Option<[f64; 3]>, c: &Controls) {
    let amount = if c.invert_zoom { -amount } else { amount };
    let f = (-amount * c.zoom_speed).exp();
    if o.dist * f < 1e-5 {
        return;
    }
    if let Some(p) = point {
        for i in 0..3 {
            o.target[i] = p[i] + (o.target[i] - p[i]) * f;
        }
    }
    o.dist *= f;
}

fn gesture(name: &str, mods: u32, dx: f64, dy: f64, zoom_amount: f64, cursor_pt: Option<(f64, f64)>) {
    let ctl = controls().lock().unwrap();
    let a = ctl.action(name, mods);
    if a == Action::None {
        return;
    }
    change(|st| {
        let (w_pt, h_pt) = (st.width.max(1) as f64 / st.scale, st.height.max(1) as f64 / st.scale);
        // Cursor in points (origin top left) to -1..1 with y up.
        let cursor = cursor_pt.map(|(x, y)| (x / w_pt * 2.0 - 1.0, 1.0 - y / h_pt * 2.0));
        let (tris, ground, pivot) = (Arc::clone(&st.triangles), st.ground, st.pivot);
        if let Some(o) = st.orbit.as_mut() {
            match a {
                Action::Orbit => orbit(o, dx, dy, &ctl, pivot),
                Action::Pan => pan(o, dx, dy, h_pt, &ctl, pivot),
                Action::Zoom => {
                    let p = cursor.map(|cur| pick(o, cur, w_pt / h_pt, &tris, ground));
                    zoom(o, zoom_amount, p, &ctl)
                }
                _ => {}
            }
        }
    });
}

// --- Called from View.m on the main thread ---

/// A mouse button went down at (cx, cy) points: orbit around what is under the cursor.
#[no_mangle]
pub extern "C" fn view_press(cx: f64, cy: f64) {
    let mut st = shared().state.lock().unwrap();
    let (w_pt, h_pt) = (st.width.max(1) as f64 / st.scale, st.height.max(1) as f64 / st.scale);
    let cursor = (cx / w_pt * 2.0 - 1.0, 1.0 - cy / h_pt * 2.0);
    let tris = Arc::clone(&st.triangles);
    st.pivot = st.orbit.map(|o| pick(&o, cursor, w_pt / h_pt, &tris, st.ground));
}

/// Drag with button 0 left, 1 right, 2 middle.
#[no_mangle]
pub extern "C" fn view_drag(button: i32, mods: u32, dx: f64, dy: f64) {
    let name = match button {
        0 => "drag.left",
        1 => "drag.right",
        _ => "drag.middle",
    };
    gesture(name, mods, dx, dy, dy * 0.01, None);
}

/// Mouse wheel (lines) or two-finger trackpad scroll (`precise`, points).
#[no_mangle]
pub extern "C" fn view_scroll(mods: u32, dx: f64, dy: f64, precise: i32, cx: f64, cy: f64) {
    let k = if precise != 0 { 0.01 } else { 0.1 };
    gesture("scroll", mods, -dx, -dy, dy * k, Some((cx, cy)));
}

#[no_mangle]
pub extern "C" fn view_pinch(mods: u32, magnification: f64, cx: f64, cy: f64) {
    gesture("pinch", mods, 0.0, 0.0, magnification, Some((cx, cy)));
}

#[no_mangle]
pub extern "C" fn view_rotate(mods: u32, degrees: f64) {
    gesture("rotate", mods, degrees * 3.0, 0.0, 0.0, None);
}

#[no_mangle]
pub extern "C" fn view_resize(width: f64, height: f64, scale: f64) {
    change(|st| {
        st.width = (width * scale).round().max(8.0) as usize;
        st.height = (height * scale).round().max(8.0) as usize;
        st.scale = scale.max(1.0);
    });
}

#[no_mangle]
pub extern "C" fn view_key(c: u32) {
    let ch = char::from_u32(c).unwrap_or(' ');
    let a = controls().lock().unwrap().action(&format!("key.{ch}"), 0);
    if a == Action::None {
        return;
    }
    change(|st| match a {
        Action::ScriptCamera => st.orbit = st.script_cam.or(st.framed),
        Action::FrameAll => st.orbit = st.framed,
        Action::Reload => st.reload = true,
        _ => {}
    });
}

// --- Scene ---

fn stamps(paths: &[PathBuf]) -> Vec<(Option<SystemTime>, u64)> {
    paths.iter().map(|p| std::fs::metadata(p).map_or((None, 0), |m| (m.modified().ok(), m.len()))).collect()
}

/// Image and mesh files the script names in quotes: editing one reloads the scene too.
fn inputs(src: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    for s in src.split('"').skip(1).step_by(2) {
        let l = s.to_ascii_lowercase();
        if [".hdr", ".obj", ".stl"].iter().any(|x| l.ends_with(x)) {
            v.push(PathBuf::from(s));
        }
    }
    v
}

fn f3(v: V3) -> [f64; 3] {
    [v.x.0, v.y.0, v.z.0]
}

/// The script's camera, a camera framing every part (like Bob's frame_camera) and the ground height.
fn cameras(it: &Interp, aspect_hw: f64) -> (Option<Orbit>, Orbit, Option<f64>) {
    let sc = &it.scene;
    let c = &sc.camera;
    let script_cam = if c.set { Some(Orbit::from(f3(c.pos), f3(c.target), c.fov.0)) } else { None };
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for (_, m) in &sc.parts {
        let (a, b) = m.bbox();
        let (a, b) = (f3(a), f3(b));
        for i in 0..3 {
            lo[i] = lo[i].min(a[i]);
            hi[i] = hi[i].max(b[i]);
        }
    }
    if lo[0] > hi[0] {
        (lo, hi) = ([-1.0; 3], [1.0; 3]);
    }
    let center = [0, 1, 2].map(|i| (lo[i] + hi[i]) / 2.0);
    let radius = ([0, 1, 2].map(|i| (hi[i] - lo[i]).powi(2)).iter().sum::<f64>().sqrt() / 2.0).max(1e-3);
    let fov = if c.fov.0 > 0.0 { c.fov.0 } else { 40.0 };
    let half = (fov * 0.5).to_radians();
    let aspect = 1.0 / aspect_hw.max(1e-3);
    let fit = if aspect < 1.0 { (half.tan() * aspect).atan() } else { half };
    let dist = radius / fit.sin() * 1.08;
    let d = [1.0, -1.35, 0.95];
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] as f64).sqrt();
    let pos = [0, 1, 2].map(|i| center[i] + d[i] / n * dist);
    let rs = &sc.render;
    let ground = if rs.ground && !rs.transparent { Some(lo[2]) } else { None };
    (script_cam, Orbit::from(pos, center, fov), ground)
}

/// Triangles of the parts a render shows (parts that only fed another are left out).
fn triangles(it: &Interp) -> Vec<[f64; 9]> {
    let sc = &it.scene;
    let mut v = Vec::new();
    for (name, m) in &sc.parts {
        if sc.used.iter().any(|u| u == name) {
            continue;
        }
        for f in &m.faces {
            for k in 1..f.len().saturating_sub(1) {
                let (a, b, c) = (f3(m.verts[f[0] as usize]), f3(m.verts[f[k] as usize]), f3(m.verts[f[k + 1] as usize]));
                v.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
            }
        }
    }
    v
}

fn summary(it: &Interp, name: &str, ms: f64) -> String {
    let sc = &it.scene;
    let mut s = format!("{name} · {} parts · {:.0} ms", sc.parts.len(), ms);
    for w in &sc.warn {
        s.push_str("\nwarning: ");
        s.push_str(w);
    }
    s
}

fn status(text: &str, error: bool) {
    let c = CString::new(text.replace('\0', " ")).unwrap_or_default();
    // SAFETY: View.m copies the text before returning.
    unsafe { view_status(c.as_ptr(), error as i32) };
}

fn load(path: &Path, o: &Opts) -> Result<(Interp, String), Fail> {
    let src = read_script(&path.to_string_lossy(), &[String::new(), String::new()])?;
    let mut it = Interp::new();
    eval_loaded(&mut it, &src, o, Real(0.0), 1, 30)?;
    prepare_frame(&mut it, &src, o, Real(0.0), 1, 30, false)?;
    Ok((it, src))
}

/// Frame budget while the camera moves (30 fps), and the length of each refining pass once it
/// stops: a new gesture waits at most one pass.
const FRAME_MS: f64 = 33.0;
const PASS_MS: f64 = 80.0;

/// One Bob render from the orbit camera; gives the 8-bit RGB image.
fn render_view(it: &mut Interp, o: &Opts, orb: Orbit, ground: Option<f64>, w: usize, h: usize, spp: usize, seed: u64) -> Result<crate::render::Image, Fail> {
    let sc = &mut it.scene;
    let p = orb.pos();
    sc.camera.set = true;
    sc.camera.pos = vf(p[0], p[1], p[2]);
    sc.camera.target = vf(orb.target[0], orb.target[1], orb.target[2]);
    sc.camera.fov = Real(orb.fov);
    sc.render.width = w.max(8);
    sc.render.height = h.max(8);
    sc.render.spp = spp.max(1);
    sc.render.denoise = true;
    sc.render.seed = seed;
    // From below, the opaque ground would hide everything behind its unlit back face.
    sc.render.ground = ground.is_some_and(|z| p[2] >= z);
    // Every view of a script keeps the exposure of its first one.
    render_image(sc, o, &mut Vec::new(), 0, true, &mut it.held)
}

fn present(rgb: &[u8], w: usize, h: usize) {
    assert_eq!(rgb.len(), w * h * 3);
    // SAFETY: View.m copies the pixels before returning.
    unsafe { view_present(rgb.as_ptr(), w, h) };
}

/// Adaptive quality. While moving, resolution (a linear fraction of the window) and samples adapt
/// to stay within FRAME_MS. When still, PASS_MS passes at full resolution with different seeds are
/// averaged until the target sample count.
struct Quality {
    scale: f64,
    moving_spp: usize,
    ms_per_spp: Option<f64>,
    sum: Vec<f32>,
    size: (usize, usize),
    passes: u32,
    spp_done: usize,
}

impl Quality {
    fn adapt(&mut self, ms: f64) {
        let f = (FRAME_MS / ms.max(1.0)).sqrt().clamp(0.7, 1.3);
        if self.scale >= 1.0 && ms < FRAME_MS * 0.6 {
            self.moving_spp = (self.moving_spp + 1).min(16);
        } else if ms > FRAME_MS && self.moving_spp > 1 {
            self.moving_spp -= 1;
        } else {
            self.scale = (self.scale * f).clamp(0.15, 1.0);
        }
    }
    fn average(&mut self, rgb: &mut [u8], spp: usize) {
        if self.sum.len() != rgb.len() {
            self.restart();
            self.sum.extend(rgb.iter().map(|&v| v as f32));
        } else {
            let (a, b) = (self.spp_done as f32, spp as f32);
            for (acc, v) in self.sum.iter_mut().zip(rgb) {
                *acc = (*acc * a + *v as f32 * b) / (a + b);
                *v = (*acc + 0.5) as u8;
            }
        }
        self.passes += 1;
        self.spp_done += spp;
    }
    fn restart(&mut self) {
        self.sum.clear();
        self.passes = 0;
        self.spp_done = 0;
    }
}

#[test]
fn preview_keeps_unrounded_sample_weights() {
    let mut q = Quality { scale: 1.0, moving_spp: 1, ms_per_spp: None, sum: Vec::new(), size: (1, 1), passes: 0, spp_done: 0 };
    q.average(&mut [0, 3, 255], 1);
    let mut rgb = [1, 0, 0];
    q.average(&mut rgb, 2);
    assert_eq!(rgb, [1, 1, 85]);
    q.average(&mut [0; 3], 1);
    assert_eq!(q.sum[0], 0.5);
    q.restart();
    q.average(&mut rgb, 1);
    assert_eq!(q.sum, [1.0, 1.0, 85.0]);
}

fn render_loop(path: PathBuf, o: Opts) {
    let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let s = shared();
    let mut scene: Option<Interp> = None;
    let mut watched = vec![path.clone()];
    let mut seen = Vec::new();
    let mut script_spp = 128;
    let mut drawn: (u64, usize) = (u64::MAX, 0); // (generation, moving frames drawn)
    let mut q = Quality { scale: 0.5, moving_spp: 1, ms_per_spp: None, sum: Vec::new(), size: (0, 0), passes: 0, spp_done: 0 };
    let mut next_check = Instant::now();
    let mut conf_seen = Vec::new();
    let mut last_status = (String::new(), false);
    loop {
        // 1. Has the script, an input file or the controls changed? (every 30 ms)
        let forced = std::mem::take(&mut s.state.lock().unwrap().reload);
        if forced || Instant::now() >= next_check {
            next_check = Instant::now() + Duration::from_millis(30);
            let cs = stamps(&[conf_path()]);
            if cs != conf_seen {
                conf_seen = cs;
                let errors = load_controls();
                if !errors.is_empty() {
                    status(&format!("{}\n{}", conf_path().display(), errors.join("\n")), true);
                } else if !last_status.0.is_empty() {
                    status(&last_status.0, last_status.1); // clear a fixed config error
                }
            }
            let now = stamps(&watched);
            if forced || now != seen {
                seen = now;
                let t0 = Instant::now();
                match load(&path, &o) {
                    Ok((it, src)) => {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        watched = std::iter::once(path.clone()).chain(inputs(&src)).collect();
                        seen = stamps(&watched);
                        script_spp = it.scene.render.spp.max(1);
                        let mut st = s.state.lock().unwrap();
                        let (script_cam, framed, ground) = cameras(&it, st.height as f64 / st.width.max(1) as f64);
                        if st.orbit.is_none() {
                            st.orbit = script_cam.or(Some(framed));
                        }
                        st.script_cam = script_cam;
                        st.framed = Some(framed);
                        st.ground = ground;
                        st.triangles = Arc::new(triangles(&it));
                        st.generation += 1;
                        drop(st);
                        last_status = (summary(&it, &name, ms), false);
                        status(&last_status.0, false);
                        scene = Some(it);
                    }
                    Err(err) => {
                        last_status = (format!("{name}\n{err}"), true);
                        status(&last_status.0, true);
                    }
                }
            }
        }
        // 2. What to draw?
        let (generation, orb, width, height, moving, ground) = {
            let st = s.state.lock().unwrap();
            (st.generation, st.orbit, st.width, st.height, st.last_gesture.elapsed() < Duration::from_millis(150), st.ground)
        };
        if generation != drawn.0 {
            drawn = (generation, 0);
            q.restart();
        }
        let target_spp = script_spp.max(256);
        if let (Some(it), Some(orb)) = (scene.as_mut(), orb) {
            if moving && drawn.1 == 0 {
                // One fast frame, adapting the quality to the time it took.
                let (w, h) = (((width as f64) * q.scale) as usize, ((height as f64) * q.scale) as usize);
                let t0 = Instant::now();
                match render_view(it, &o, orb, ground, w, h, q.moving_spp, 1) {
                    Ok(img) => {
                        q.adapt(t0.elapsed().as_secs_f64() * 1000.0);
                        present(&img.rgb, img.w, img.h);
                    }
                    Err(err) => status(&format!("{name}\nrender: {err}"), true),
                }
                drawn.1 = 1;
                continue;
            }
            if !moving && q.spp_done < target_spp {
                // One full-resolution pass sized to fit PASS_MS, averaged with the earlier ones.
                if q.size != (width, height) {
                    q.restart();
                    q.size = (width, height);
                }
                let spp = q.ms_per_spp.map_or(1, |m| (PASS_MS / m).floor() as usize).clamp(1, 64).min(target_spp - q.spp_done);
                let t0 = Instant::now();
                match render_view(it, &o, orb, ground, width, height, spp, 1 + q.passes as u64) {
                    Ok(mut img) => {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0 / spp as f64;
                        q.ms_per_spp = Some(q.ms_per_spp.map_or(ms, |m| m * 0.5 + ms * 0.5));
                        q.average(&mut img.rgb, spp);
                        present(&img.rgb, img.w, img.h);
                    }
                    Err(err) => {
                        status(&format!("{name}\nrender: {err}"), true);
                        q.spp_done = target_spp;
                    }
                }
                continue;
            }
        }
        // 3. Nothing to do: wait for a gesture or the next file check.
        let st = s.state.lock().unwrap();
        let wait = if moving { Duration::from_millis(20) } else { next_check.saturating_duration_since(Instant::now()) };
        let _ = s.wake.wait_timeout_while(st, wait, |st| st.generation == generation && !st.reload);
    }
}

/// `bob-metal view model.pipe`
pub(super) fn run(args: &Vec<String>) -> Result<(), Fail> {
    if args.len() < 3 {
        return Err(crate::text::fail("view needs a script: bob-metal view model.pipe".to_owned()));
    }
    let path = std::fs::canonicalize(&args[2]).map_err(|e| format!("{}: {e}", args[2]))?;
    // Textures and meshes are read relative to the script.
    if let Some(dir) = path.parent() {
        std::env::set_current_dir(dir).map_err(|e| e.to_string())?;
    }
    let o = parse_opts(&vec!["bob".to_owned(), "eval".to_owned(), path.to_string_lossy().into_owned()], 2)?;
    let title = CString::new(format!("bob · {}", path.file_name().unwrap_or_default().to_string_lossy())).unwrap_or_default();
    std::thread::spawn(move || render_loop(path, o));
    // SAFETY: view_main runs the AppKit event loop on this, the main, thread and never returns.
    unsafe { view_main(title.as_ptr()) };
    Ok(())
}
