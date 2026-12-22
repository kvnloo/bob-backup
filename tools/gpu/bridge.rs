//! The host side of the CUDA and HIP build: finds the card's own driver library when the program
//! runs, loads the kernels and drives them. Nothing of either maker is linked, so one program runs
//! with both and starts without either. `bob_render` has the C interface of ../metal/Bridge.m, and
//! ../metal/gpu.rs packs the scene for both. It is synchronous and keeps no pointer it is given.
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Made by build.py beside this file and packed: PTX for every NVIDIA card (the driver compiles it), and one
/// file with the code for each kind of AMD card, see `object`. A scene loads one of four sets: the plain one,
/// that with the strands of fur, that with these and weather, and one for NVIDIA cards and simple scenes
/// with the step of a path inlined into its loop. That is quicker until lanes wait for each other, as they do with glass, water
/// and very many triangles.
static CODE: [(&[u8], &[u8]); 4] = [(include_bytes!("kernels.ptx"), include_bytes!("kernels.amd")),
    (include_bytes!("fur.ptx"), include_bytes!("fur.amd")), (include_bytes!("inline.ptx"), &[]),
    (include_bytes!("air.ptx"), include_bytes!("air.amd"))];
const PLAIN: usize = 0;
const FUR: usize = 1;
const INLINE: usize = 2;
const AIR: usize = 3;

const KERNELS: [&str; 12] = ["bob_trace", "bob_prepare", "bob_paint", "bob_filter", "bob_resolve", "bob_bloom_start", "bob_bloom_pass",
    "bob_finish", "bob_moment", "bob_flakes", "bob_strew", "bob_fall"];
const TRACE: usize = 0;
const PREPARE: usize = 1;
const PAINT: usize = 2;
const FILTER: usize = 3;
const RESOLVE: usize = 4;
const BLOOM_START: usize = 5;
const BLOOM_PASS: usize = 6;
const FINISH: usize = 7;
const MOMENTS: usize = 8;
/// The set with weather alone has these: the light of what falls, adding it up, and putting it over the picture.
const FLAKES: usize = 9;
const STREW: usize = 10;
const FALL: usize = 11;

#[repr(C)]
pub struct Blob {
    bytes: *const c_void,
    length: usize,
}

#[repr(C)]
pub struct Timings {
    build_ms: f64,
    trace_ms: f64,
    finish_ms: f64,
    name: [u8; 128],
}

type Ptr = u64;

thread_local! {
    /// Which moment of a frame with motion blur bob_render gets.
    pub static MOMENT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

const CONFIG_WORDS: usize = std::mem::size_of::<super::gpu::Config>() / 4;

/// `Job` in kernels.cpp.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Job {
    config: [u32; CONFIG_WORDS],
    /// The buffers of gpu.rs after the first, which is `config`.
    inputs: [Ptr; 8],
    nodes: Ptr,
    corners: Ptr,
    /// The tree of the strands of fur, their pieces and the looks of these.
    hair: [Ptr; 3],
    outputs: Ptr,
    images: [Ptr; 4],
    size: [u32; 2],
    knobs: [u32; 2],
    settings: [f32; 4],
    batch: [u32; 4],
    air: Ptr,
    depth: Ptr,
}
const _: () = assert!(std::mem::size_of::<Job>() == 1344);

// ---- Shared libraries.
#[cfg(unix)]
mod library {
    use super::*;
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    // The driver's own folders under WSL and the usual ones of ROCm may not be on the search path.
    pub const CUDA: &[&str] = &["libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1", "libcuda.so"];
    pub const HIP: &[&str] = &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5", "/opt/rocm/lib/libamdhip64.so",
        "libamdhip64.so"];
    pub fn open(name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap_or_default();
        unsafe { dlopen(name.as_ptr(), 2) } // RTLD_NOW
    }
    pub fn find(lib: *mut c_void, name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap_or_default();
        unsafe { dlsym(lib, name.as_ptr()) }
    }
}
#[cfg(windows)]
mod library {
    use super::*;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const CUDA: &[&str] = &["nvcuda.dll"];
    pub const HIP: &[&str] = &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];
    pub fn open(name: &str) -> *mut c_void {
        // The drivers are in Windows' own folder, and are taken from nowhere else.
        let flags = if name.contains(['/', '\\']) { 0 } else { 0x800 };
        let name = CString::new(name).unwrap_or_default();
        unsafe { LoadLibraryExA(name.as_ptr(), null_mut(), flags) }
    }
    pub fn find(lib: *mut c_void, name: &str) -> *mut c_void {
        let name = CString::new(name).unwrap_or_default();
        unsafe { GetProcAddress(lib, name.as_ptr()) }
    }
}

// ---- The two drivers. HIP was made after CUDA, so every call used here takes the same arguments
// in both, but for making a device current and for how an error is named.
type Fn1 = unsafe extern "C" fn(u64) -> i32;
type Launch = unsafe extern "C" fn(u64, u32, u32, u32, u32, u32, u32, u32, u64, *mut *mut c_void, *mut *mut c_void) -> i32;

#[derive(Clone, Copy)]
struct Driver {
    cuda: bool,
    lib: *mut c_void,
    count: unsafe extern "C" fn(*mut i32) -> i32,
    name: unsafe extern "C" fn(*mut c_char, i32, i32) -> i32,
    memory: unsafe extern "C" fn(*mut usize, i32) -> i32,
    attribute: unsafe extern "C" fn(*mut i32, i32, i32) -> i32,
    version: unsafe extern "C" fn(*mut i32) -> i32,
    function: unsafe extern "C" fn(*mut u64, u64, *const c_char) -> i32,
    alloc: unsafe extern "C" fn(*mut Ptr, usize) -> i32,
    free: Fn1,
    upload: unsafe extern "C" fn(Ptr, *const c_void, usize) -> i32,
    download: unsafe extern "C" fn(*mut c_void, Ptr, usize) -> i32,
    launch: Launch,
    wait: unsafe extern "C" fn() -> i32,
}
unsafe impl Send for Driver {}

macro_rules! entry {
    ($lib:expr, $name:expr) => {{
        let p = library::find($lib, $name);
        if p.is_null() {
            return Err(format!("the driver library has no {}: it is too old", $name));
        }
        // SAFETY: the C declaration of this function in the maker's header has the field's type.
        unsafe { std::mem::transmute(p) }
    }};
}

impl Driver {
    fn open(cuda: bool) -> Result<Driver, String> {
        let (maker, names) = if cuda { ("NVIDIA", library::CUDA) } else { ("AMD", library::HIP) };
        // For the checks: another library in place of both, see standin.cpp.
        let other = std::env::var("BOB_GPU_LIB").ok();
        let lib = match &other {
            Some(path) => library::open(path),
            None => names.iter().map(|n| library::open(n)).find(|p| !p.is_null()).unwrap_or(null_mut()),
        };
        if lib.is_null() {
            let from = if cuda { "NVIDIA's driver" } else if cfg!(windows) { "AMD's Adrenalin driver" } else { "ROCm" };
            return Err(format!("{maker}: no {} on this machine (it comes with {from})", names.last().unwrap_or(&"library")));
        }
        let start: unsafe extern "C" fn(u32) -> i32 = entry!(lib, if cuda { "cuInit" } else { "hipInit" });
        let n = |c, h| if cuda { c } else { h };
        let d = Driver {
            cuda,
            lib,
            count: entry!(lib, n("cuDeviceGetCount", "hipGetDeviceCount")),
            name: entry!(lib, n("cuDeviceGetName", "hipDeviceGetName")),
            memory: entry!(lib, n("cuDeviceTotalMem_v2", "hipDeviceTotalMem")),
            attribute: entry!(lib, n("cuDeviceGetAttribute", "hipDeviceGetAttribute")),
            version: entry!(lib, n("cuDriverGetVersion", "hipRuntimeGetVersion")),
            function: entry!(lib, n("cuModuleGetFunction", "hipModuleGetFunction")),
            alloc: entry!(lib, n("cuMemAlloc_v2", "hipMalloc")),
            free: entry!(lib, n("cuMemFree_v2", "hipFree")),
            upload: entry!(lib, n("cuMemcpyHtoD_v2", "hipMemcpyHtoD")),
            download: entry!(lib, n("cuMemcpyDtoH_v2", "hipMemcpyDtoH")),
            launch: entry!(lib, n("cuLaunchKernel", "hipModuleLaunchKernel")),
            wait: entry!(lib, n("cuCtxSynchronize", "hipDeviceSynchronize")),
        };
        d.ok(unsafe { start(0) }, "the driver did not start").map_err(|e| format!("{maker}: {e}"))?;
        Ok(d)
    }

    fn ok(&self, code: i32, what: &str) -> Result<(), String> {
        if code == 0 {
            return Ok(());
        }
        let mut word = String::new();
        if self.cuda {
            let p = library::find(self.lib, "cuGetErrorName");
            let mut s: *const c_char = null();
            if !p.is_null() {
                let f: unsafe extern "C" fn(i32, *mut *const c_char) -> i32 = unsafe { std::mem::transmute(p) };
                unsafe { f(code, &mut s) };
            }
            if !s.is_null() {
                word = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
            }
        } else {
            let p = library::find(self.lib, "hipGetErrorName");
            if !p.is_null() {
                let f: unsafe extern "C" fn(i32) -> *const c_char = unsafe { std::mem::transmute(p) };
                let s = unsafe { f(code) };
                if !s.is_null() {
                    word = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
                }
            }
        }
        // Most of these numbers are the same in both makers' headers.
        let hint = match code {
            2 => "\nAnother program may have the card's memory. A smaller picture needs less.",
            702 => "\nThe system stops a card that works too long without a pause. BOB_GPU_SLICE=30 gives it one every 30 ms.",
            700 | 709 | 710 | 719 => "\nThe card gave up on this picture. It may work the next time.",
            218 | 222 if self.cuda => "\nThe driver may be too old for these kernels: a newer one from NVIDIA should take them.",
            _ => "",
        };
        Err(format!("{what} (error {code}{}{word}){hint}", if word.is_empty() { "" } else { " " }))
    }

    /// The free memory of the card in use, for a message.
    fn free_memory(&self) -> String {
        let p = library::find(self.lib, if self.cuda { "cuMemGetInfo_v2" } else { "hipMemGetInfo" });
        if p.is_null() {
            return String::new();
        }
        // SAFETY: both makers declare it so.
        let f: unsafe extern "C" fn(*mut usize, *mut usize) -> i32 = unsafe { std::mem::transmute(p) };
        let (mut free, mut all) = (0, 0);
        if unsafe { f(&mut free, &mut all) } != 0 {
            return String::new();
        }
        format!(": {:.0} of its {:.0} MB are free", free as f64 / 1e6, all as f64 / 1e6)
    }

    /// Makes device `id` the one the calls of this thread go to.
    fn select(&self, id: i32) -> Result<(), String> {
        if !self.cuda {
            let set: unsafe extern "C" fn(i32) -> i32 = entry!(self.lib, "hipSetDevice");
            return self.ok(unsafe { set(id) }, "cannot use the card");
        }
        let set: unsafe extern "C" fn(u64) -> i32 = entry!(self.lib, "cuCtxSetCurrent");
        let retain: unsafe extern "C" fn(*mut u64, i32) -> i32 = entry!(self.lib, "cuDevicePrimaryCtxRetain");
        let flags = library::find(self.lib, "cuDevicePrimaryCtxSetFlags_v2"); // since CUDA 11
        if !flags.is_null() {
            // SAFETY: NVIDIA declares it so.
            let flags: unsafe extern "C" fn(i32, u32) -> i32 = unsafe { std::mem::transmute(flags) };
            unsafe { flags(id, 4) }; // sleep while waiting, not spin; refused if already in use
        }
        let mut ctx = 0;
        self.ok(unsafe { retain(&mut ctx, id) }, "cannot use the card")?;
        self.ok(unsafe { set(ctx) }, "cannot use the card")
    }

    fn load(&self, id: i32, set: usize) -> Result<[u64; 12], String> {
        let (ptx, amd) = CODE[set];
        let mut module = 0u64;
        if self.cuda {
            let f: unsafe extern "C" fn(*mut u64, *const c_void, u32, *const i32, *const usize) -> i32 =
                entry!(self.lib, "cuModuleLoadDataEx");
            let code = [&unpacked(ptx)[..], b"\0"].concat();
            let mut log = vec![0u8; 8192];
            // CU_JIT_ERROR_LOG_BUFFER and its size.
            let (keys, values) = ([5, 6], [log.as_mut_ptr() as usize, log.len()]);
            let e = unsafe { f(&mut module, code.as_ptr().cast(), 2, keys.as_ptr(), values.as_ptr()) };
            self.ok(e, "the driver did not take the kernels").map_err(|m| format!("{m}\n{}", text(&log).trim_end()))?;
        } else {
            let f: unsafe extern "C" fn(*mut u64, *const c_void) -> i32 = entry!(self.lib, "hipModuleLoadData");
            let code = object(amd, &self.kind(id))?;
            // The runtime reads the file in place, and wants it on a page of its own.
            let mut room = vec![0u8; code.len() + 4096];
            let at = room.as_ptr().align_offset(4096);
            room[at..at + code.len()].copy_from_slice(&code);
            let e = unsafe { f(&mut module, room[at..].as_ptr().cast()) };
            std::mem::forget(room);
            self.ok(e, "the driver did not take the kernels")?;
        }
        let mut found = [0; 12];
        for (i, f) in found.iter_mut().enumerate().take(if set == AIR { 12 } else { FLAKES }) {
            let name = match (set, KERNELS[i]) {
                (FUR, "bob_trace") => "bob_trace_fur",
                (AIR, "bob_trace") => "bob_trace_air",
                (_, name) => name,
            };
            let c = CString::new(name).unwrap_or_default();
            self.ok(unsafe { (self.function)(f, module, c.as_ptr()) }, name)?;
        }
        Ok(found)
    }

    /// AMD's name for the kind of card, as gfx1100.
    fn kind(&self, id: i32) -> String {
        let p = ["hipGetDevicePropertiesR0600", "hipGetDeviceProperties"].iter().map(|n| library::find(self.lib, n)).find(|p| !p.is_null());
        let (Some(p), false) = (p, self.cuda) else { return String::new() };
        let f: unsafe extern "C" fn(*mut u8, i32) -> i32 = unsafe { std::mem::transmute(p) };
        // The layout differs between versions, the name does not: about 1500 bytes in all of them.
        let mut b = vec![0u8; 16384];
        if unsafe { f(b.as_mut_ptr(), id) } != 0 {
            return String::new();
        }
        b.windows(3).position(|w| w == b"gfx").map_or(String::new(), |i| text(&b[i..]))
    }
}

/// Whether to say what the card does and how long it takes: with BOB_GPU_TIMES set.
fn told() -> bool {
    std::env::var_os("BOB_GPU_TIMES").is_some()
}

/// What build.py has packed: the size, then zlib data.
fn unpacked(file: &[u8]) -> Vec<u8> {
    crate::uv::inflate(&file[4..], u32::from_le_bytes([file[0], file[1], file[2], file[3]]) as usize)
}

/// The code that differs from `near` by these runs, each of which has a number of new bytes, then where in `near` to go
/// on and for how many bytes, then the new bytes.
fn differing(runs: &[u8], near: &[u8]) -> Vec<u8> {
    let (mut code, mut runs) = (Vec::with_capacity(near.len()), runs);
    while runs.len() >= 12 {
        let [new, from, n] = [0, 4, 8].map(|i| u32::from_le_bytes([runs[i], runs[i + 1], runs[i + 2], runs[i + 3]]) as usize);
        code.extend_from_slice(&runs[12..12 + new]);
        code.extend_from_slice(&near[from..from + n]);
        runs = &runs[12 + new..];
    }
    code
}

/// The code for one kind of AMD card, as gfx1036 or gfx90a:sramecc+:xnack-. Many kinds share their code but for
/// the kind's name and number in it. The file begins with a list: name, number, place and end of the packed code, and
/// the name of the kind that this code is only the difference from, if any.
fn object(file: &[u8], kind: &str) -> Result<Vec<u8>, String> {
    let kind = kind.split(':').next().unwrap_or_default();
    let number = |at: usize| u32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]]);
    let word = |at: usize| text(&file[at..at + 8]);
    let find = |kind: &str| (0..number(0) as usize).map(|i| 4 + i * 28).find(|&at| word(at) == kind);
    let part = |at: usize| unpacked(&file[number(at + 12) as usize..number(at + 16) as usize]);
    let Some(at) = find(kind) else {
        return Err(if kind.is_empty() { "the driver does not say what kind of card it is".to_owned() }
            else { format!("this kind of AMD card ({kind}) has no kernels in this build") });
    };
    let mut code = part(at);
    if let Some(near) = find(&word(at + 20)) {
        code = differing(&code, &part(near));
    }
    // In the head of the file, and in its note about the target.
    code[48] = number(at + 8) as u8;
    let name = b"amdgcn-amd-amdhsa--gfx";
    if let Some(n) = code.windows(name.len()).position(|w| w == name) {
        let n = n + name.len() - 3;
        code[n..n + kind.len()].copy_from_slice(kind.as_bytes());
    }
    Ok(code)
}

fn text(buf: &[u8]) -> String {
    String::from_utf8_lossy(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(buf.len())]).into_owned()
}

// ---- Cards.
#[derive(Clone)]
struct Card {
    /// Its line in the list of `devices`.
    number: i32,
    driver: Driver,
    id: i32,
    name: String,
    detail: String,
    score: f64,
    /// Whether the step inlined is faster with many triangles too: on an A10 it is, on a T4 it is not.
    recent: bool,
    /// How long a launch may take, in seconds. A card that also draws the screen cannot do so meanwhile,
    /// and the system resets one that is busy for some seconds.
    busy: f64,
}

/// Every card of both makers, and why a maker has none.
fn cards() -> (Vec<Card>, Vec<String>) {
    let (mut found, mut why) = (Vec::new(), Vec::new());
    for cuda in [true, false] {
        // The stand-in is one library with both sets of calls: BOB_GPU_API picks the set.
        let api = std::env::var("BOB_GPU_API").unwrap_or_default();
        if std::env::var_os("BOB_GPU_LIB").is_some() && cuda == (api == "hip") {
            continue;
        }
        let maker = if cuda { "NVIDIA" } else { "AMD" };
        let driver = match Driver::open(cuda) {
            Ok(d) => d,
            Err(e) => {
                why.push(e);
                continue;
            }
        };
        let (mut n, mut version) = (0, 0);
        if let Err(e) = driver.ok(unsafe { (driver.count)(&mut n) }, "cannot count the cards") {
            why.push(format!("{maker}: {e}"));
        } else if n < 1 {
            why.push(format!("{maker}: the driver is there but finds no card"));
        }
        unsafe { (driver.version)(&mut version) };
        for id in 0..n {
            let mut b = [0u8; 256];
            let mut memory = 0;
            unsafe { (driver.name)(b.as_mut_ptr().cast(), 255, id) };
            unsafe { (driver.memory)(&mut memory, id) };
            let ask = |a| {
                let mut v = 0;
                unsafe { (driver.attribute)(&mut v, a, id) };
                v as f64
            };
            // Integrated, units, kHz, and below whether launches have a time limit: their numbers in the two headers.
            let (shared, units, clock) = if cuda { (ask(18), ask(16), ask(13)) } else { (ask(16), ask(63), ask(5)) };
            let limited = cfg!(windows) || shared > 0.0 || ask(if cuda { 17 } else { 18 }) > 0.0;
            let kind = driver.kind(id);
            let api = if cuda { format!("CUDA {}.{}", version / 1000, version / 10 % 100) }
                else { format!("HIP {}.{}", version / 10_000_000, version / 100_000 % 100) };
            found.push(Card {
                number: found.len() as i32,
                driver,
                id,
                name: format!("{maker} {}", text(&b).trim_start_matches("NVIDIA ").trim_start_matches("AMD ")),
                detail: format!("{}{:.0} GB, {api}", if kind.is_empty() { kind } else { kind + ", " }, memory as f64 / 1_073_741_824.0),
                score: units * clock * if cuda { 2.0 } else { 1.0 } * if shared > 0.0 { 0.01 } else { 1.0 } + memory as f64 * 1e-12,
                busy: std::env::var("BOB_GPU_SLICE").ok().and_then(|s| s.parse().ok()).unwrap_or(if limited { 100.0 } else { 400.0 }) / 1e3,
                recent: cuda && ask(75) >= 8.0, // the major number of its compute capability
            });
        }
    }
    (found, why)
}

/// The card asked for with `--device`, or -1 for the fastest.
static CHOICE: AtomicI32 = AtomicI32::new(-1);
pub fn choose(n: i32) {
    CHOICE.store(n, Ordering::Relaxed);
}

/// The cards to try, the best first, or only the one asked for.
fn pick() -> Result<Vec<Card>, String> {
    let (mut found, why) = cards();
    let n = CHOICE.load(Ordering::Relaxed);
    if found.is_empty() {
        return Err(format!("no usable GPU\n  {}", why.join("\n  ")));
    }
    if n >= found.len() as i32 {
        return Err(format!("there is no device {n}: `devices` lists 0 to {}", found.len() - 1));
    }
    if n >= 0 {
        return Ok(vec![found.swap_remove(n as usize)]);
    }
    let ours = super::select::shared();
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    if let Some(i) = ours {
        found.sort_by_key(|c| c.number != i);
    }
    Ok(found)
}

/// The numbers of the cards that share a batch: all that are at least half as fast as the best.
pub fn team() -> Vec<i32> {
    let n = CHOICE.load(Ordering::Relaxed);
    if n >= 0 {
        return vec![n];
    }
    let found = cards().0;
    let best = found.iter().fold(0.0, |a: f64, c| a.max(c.score));
    (0..found.len()).filter(|&i| found[i].score * 2.0 >= best).map(|i| i as i32).collect()
}

/// One line per card, with the one `--gpu` takes marked, then why a maker has none.
pub fn devices() -> String {
    let (found, why) = cards();
    let best = (0..found.len()).fold(0, |a, b| if found[b].score > found[a].score { b } else { a });
    let mut s = String::new();
    for (i, c) in found.iter().enumerate() {
        s += &format!("{i}      {} ({}){}\n", c.name, c.detail, if i == best { "  used by --gpu" } else { "" });
    }
    for w in why {
        s += &format!("-      {}\n", w.replace('\n', " "));
    }
    s
}

/// Whether there is any card to render on.
pub fn ready() -> Result<(), String> {
    pick().map(|_| ())
}

// ---- The tree the kernels walk (include/metal_raytracing). After BenjaminHornung's in pull request 104.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Node {
    /// The low corner of a child's box and its high one, for both children, with the children's
    /// references as the fourth numbers of the first box.
    boxes: [[f32; 4]; 4],
}
/// A box: its low corner and its high one. In front of a tree, the number of what lies in it is the
/// fourth of the first; the fourth of the second is not used.
type Space = [[f32; 4]; 2];
const EMPTY: Space = [[f32::INFINITY; 4], [f32::NEG_INFINITY; 4]];
const LEAF: usize = 4;
const BINS: usize = 16;

#[inline(always)]
fn join(a: &mut Space, b: &Space) {
    for k in 0..4 {
        a[0][k] = if b[0][k] < a[0][k] { b[0][k] } else { a[0][k] };
        a[1][k] = if b[1][k] > a[1][k] { b[1][k] } else { a[1][k] };
    }
}
fn area(b: &Space) -> f32 {
    let d = [b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]];
    if d[0] < 0.0 { 0.0 } else { d[0] * d[1] + d[1] * d[2] + d[2] * d[0] }
}
/// Twice the middle.
#[inline(always)]
fn middle(b: &Space) -> [f32; 4] {
    std::array::from_fn(|k| b[0][k] + b[1][k])
}

/// Orders `items` into the leaves of a tree at most `depth` nodes deep, which is what the walk's stack
/// holds. Gives the root's reference and box; `first` is where `items` begins in the whole order.
fn grow(items: &mut [Space], first: usize, depth: u32, tasks: usize, nodes: &mut Vec<Node>) -> (u32, Space) {
    let n = items.len();
    let mut all = EMPTY;
    let mut mids = EMPTY;
    for b in items.iter() {
        join(&mut all, b);
        let c = middle(b);
        join(&mut mids, &[c, c]);
    }
    if n <= LEAF {
        return (0x8000_0000 | ((n as u32 - 1) << 29) | first as u32, all);
    }
    let size = |k: usize| mids[1][k] - mids[0][k];
    let axis = (1..3).fold(0, |a, k| if size(k) > size(a) { k } else { a });
    let scale = BINS as f32 / size(axis);
    let bin = |b: &Space| (((b[0][axis] + b[1][axis] - mids[0][axis]) * scale) as usize).min(BINS - 1);
    let mut cut = 0;
    if size(axis) > 0.0 && scale.is_finite() {
        let mut bins = [(0usize, EMPTY); BINS];
        for b in items.iter() {
            let to = &mut bins[bin(b)];
            to.0 += 1;
            join(&mut to.1, b);
        }
        let mut right = [(0usize, EMPTY); BINS + 1];
        for k in (0..BINS).rev() {
            right[k] = (right[k + 1].0 + bins[k].0, right[k + 1].1);
            join(&mut right[k].1, &bins[k].1);
        }
        let (mut left, mut best) = ((0usize, EMPTY), f32::INFINITY);
        for k in 1..BINS {
            left.0 += bins[k - 1].0;
            join(&mut left.1, &bins[k - 1].1);
            let cost = area(&left.1) * left.0 as f32 + area(&right[k].1) * right[k].0 as f32;
            // Both sides must still fit under the levels that are left.
            let room = LEAF << (depth - 1).min(40);
            if left.0 > 0 && right[k].0 > 0 && left.0 <= room && right[k].0 <= room && cost < best {
                (best, cut) = (cost, k);
            }
        }
    }
    let mid = if cut > 0 {
        let mut m = 0;
        for i in 0..n {
            if bin(&items[i]) < cut {
                items.swap(i, m);
                m += 1;
            }
        }
        m
    } else {
        items.select_nth_unstable_by(n / 2, |a, b| middle(a)[axis].total_cmp(&middle(b)[axis]).then(a[0][3].total_cmp(&b[0][3])));
        n / 2
    };
    let at = nodes.len();
    nodes.push(Node { boxes: [[0.0; 4]; 4] });
    let (l, r) = items.split_at_mut(mid);
    let (a, b) = if tasks > 1 && n > 1 << 14 {
        let mut more = Vec::new();
        let (a, mut b) = std::thread::scope(|s| {
            let more = &mut more;
            let t = s.spawn(move || grow(r, first + mid, depth - 1, tasks / 2, more));
            let a = grow(l, first, depth - 1, tasks - tasks / 2, nodes);
            (a, t.join().expect("tree builder panicked"))
        });
        let shift = |c: u32| if c >> 31 == 0 { c + nodes.len() as u32 } else { c };
        b.0 = shift(b.0);
        for m in &mut more {
            let m: &mut Node = m;
            for i in 0..2 {
                m.boxes[i][3] = f32::from_bits(shift(m.boxes[i][3].to_bits()));
            }
        }
        nodes.append(&mut more);
        (a, b)
    } else {
        (grow(l, first, depth - 1, 1, nodes), grow(r, first + mid, depth - 1, 1, nodes))
    };
    nodes[at] = pair(a, b);
    (at as u32, all)
}

fn pair(a: (u32, Space), b: (u32, Space)) -> Node {
    let with = |p: [f32; 4], w: u32| [p[0], p[1], p[2], f32::from_bits(w)];
    Node { boxes: [with(a.1[0], a.0), with(a.1[1], b.0), with(b.1[0], 0), with(b.1[1], 0)] }
}

/// The tree over things in these boxes, and their numbers in the order of its leaves.
fn tree(mut items: Vec<Space>) -> (Vec<Node>, Vec<u32>) {
    for (i, b) in items.iter_mut().enumerate() {
        b[0][3] = f32::from_bits(i as u32);
    }
    let mut nodes = Vec::with_capacity(items.len() / 2 + 1);
    let tasks = std::thread::available_parallelism().map_or(1, |n| n.get());
    if !items.is_empty() {
        let root = grow(&mut items, 0, 32, tasks, &mut nodes);
        if nodes.is_empty() {
            // So few that the root is a leaf: the walk starts at a node.
            nodes.push(pair(root, (root.0, EMPTY)));
        }
    }
    (nodes, items.iter().map(|b| b[0][3].to_bits()).collect())
}

/// The box round points that are `r` wide.
fn around(points: &[[f32; 4]], r: f32) -> Space {
    let mut b = EMPTY;
    for p in points {
        join(&mut b, &[[p[0] - r, p[1] - r, p[2] - r, 0.0], [p[0] + r, p[1] + r, p[2] + r, 0.0]]);
    }
    b
}

/// For every 8 by 8 pixels, a row of them after the other, where its part of the second list begins: the
/// numbers of the flakes (`Flake` in fall.h) that may be seen there.
fn tiles(flakes: &[[f32; 4]], w: usize, h: usize) -> (Vec<u32>, Vec<u32>) {
    let (wide, high) = (w.div_ceil(8), h.div_ceil(8));
    let each = |f: &mut dyn FnMut(usize, u32)| {
        for (i, k) in flakes.chunks_exact(4).enumerate() {
            let ([x0, y0, x1, y1], far) = (k[0], k[1][0] + k[1][1] + 1.0);
            let to = |v: f32, n: usize| (v.max(0.0) as usize / 8).min(n - 1);
            for y in to(y0.min(y1) - far, high)..=to(y0.max(y1) + far, high) {
                for x in to(x0.min(x1) - far, wide)..=to(x0.max(x1) + far, wide) {
                    f(y * wide + x, i as u32);
                }
            }
        }
    };
    let mut first = vec![0u32; wide * high + 1];
    each(&mut |tile, _| first[tile + 1] += 1);
    for i in 1..first.len() {
        first[i] += first[i - 1];
    }
    let mut next = first.clone();
    let mut list = vec![0; first[wide * high] as usize];
    each(&mut |tile, i| {
        list[next[tile] as usize] = i;
        next[tile] += 1;
    });
    (first, list)
}

fn vectors(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes.chunks_exact(16).map(|c| [0, 4, 8, 12].map(|i| f32::from_ne_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]))).collect()
}

// ---- Rendering.
struct Loaded {
    card: Card,
    /// Of the sets of `CODE`; 0 for those not loaded yet.
    kernels: [[u64; 12]; 4],
    /// The last geometry, kept for the next frame: its corners as given, and its buffers.
    corners: Vec<u8>,
    held: Vec<Ptr>,
    /// The sums of the moments so far of a frame with motion blur, and their pixels.
    sums: Vec<Ptr>,
    summed: usize,
}
static LOADED: Mutex<Option<Loaded>> = Mutex::new(None);

impl Loaded {
    /// Makes the card current for this thread and has it take this set of kernels.
    fn ready(&mut self, set: usize) -> Result<(), String> {
        let (d, start) = (self.card.driver, Instant::now());
        let name = |e| format!("{}: {e}", self.card.name);
        d.select(self.card.id).map_err(name)?;
        if self.kernels[set][0] == 0 {
            self.kernels[set] = d.load(self.card.id, set).map_err(name)?;
            if told() {
                eprintln!("gpu: kernels {set} ready after {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
            }
        }
        Ok(())
    }
}

/// Buffers on the card, freed when the frame is done or fails.
struct Memory {
    driver: Driver,
    held: Vec<Ptr>,
}
impl Memory {
    fn room(&mut self, bytes: usize, what: &str) -> Result<Ptr, String> {
        let mut p = 0;
        let code = unsafe { (self.driver.alloc)(&mut p, bytes.max(256)) };
        if code != 0 {
            let what = format!("the card has no room for {what}, {:.1} MB{}", bytes as f64 / 1e6, self.driver.free_memory());
            self.driver.ok(code, &what)?;
        }
        self.held.push(p);
        Ok(p)
    }
    fn put(&mut self, bytes: &[u8], what: &str) -> Result<Ptr, String> {
        // Never empty: a kernel may look at the first record of a list before it asks how many there are.
        let bytes = if bytes.is_empty() { &[0; 304] } else { bytes };
        let p = self.room(bytes.len(), what)?;
        self.driver.ok(unsafe { (self.driver.upload)(p, bytes.as_ptr().cast(), bytes.len()) }, what)?;
        Ok(p)
    }
}
impl Drop for Memory {
    fn drop(&mut self) {
        for &p in &self.held {
            unsafe { (self.driver.free)(p) };
        }
    }
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

unsafe fn frame(blobs: &[&[u8]; 12], settings: [f32; 4], denoise: bool, rgb: *mut u8, alpha: *mut u8, timings: &mut Timings) -> Result<(), String> {
    if blobs[0].len() != CONFIG_WORDS * 4 {
        return Err("invalid scene configuration".to_owned());
    }
    // Config.frame and Config.counts follow five float4s in Shared.metal.
    let word = |i: usize| u32::from_ne_bytes([blobs[0][80 + i * 4], blobs[0][81 + i * 4], blobs[0][82 + i * 4], blobs[0][83 + i * 4]]);
    let (w, h, samples, bounces, triangles) = (word(0), word(1), word(2), word(3), word(7) as usize);
    let transparent = word(11) != 0; // Config.options.w
    let count = w as usize * h as usize;
    if count == 0 || count > 1 << 25 || blobs[1].len() < triangles * 48 || triangles >= 1 << 29 {
        return Err("invalid picture size or incomplete triangles".to_owned());
    }
    let (start, told) = (Instant::now(), told());
    // RawMat: its fourth vector has the metal and the glass.
    let number = |m: &[u8], i: usize| f32::from_ne_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]]);
    let clear = blobs[4].chunks_exact(304).any(|m| number(m, 56) > 0.0 && number(m, 48) < 1.0);
    let set = |card: &Card| if !blobs[10].is_empty() { AIR } else if !blobs[9].is_empty() { FUR }
        else if !card.driver.cuda || clear || triangles > 100_000 && !card.recent { PLAIN } else { INLINE };
    let mut slot = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        // The best card that takes the kernels.
        let mut why = Vec::new();
        for card in pick()? {
            let mut gpu = Loaded { card, kernels: [[0; 12]; 4], corners: Vec::new(), held: Vec::new(), sums: Vec::new(), summed: 0 };
            match gpu.ready(set(&gpu.card)) {
                Ok(()) => {
                    if !why.is_empty() {
                        eprintln!("note: rendering on {}, because of\n  {}", gpu.card.name, why.join("\n  "));
                    }
                    *slot = Some(gpu);
                    break;
                }
                Err(e) => why.push(e),
            }
        }
        if slot.is_none() {
            return Err(why.join("\n"));
        }
    }
    let Some(gpu) = slot.as_mut() else { return Err("no usable GPU".to_owned()) };
    let set = set(&gpu.card);
    gpu.ready(set)?;
    let d = gpu.card.driver;
    let kernels = gpu.kernels[set];
    for (t, c) in timings.name.iter_mut().zip(gpu.card.name.bytes()) {
        *t = c;
    }

    // Free a shutter sum abandoned by CPU replay before uploading the next scene.
    let (moment, last) = (MOMENT.get(), !rgb.is_null());
    let mut sums = Memory { driver: d, held: std::mem::take(&mut gpu.sums) };
    if moment == 0 {
        sums.held.drain(..).for_each(|p| unsafe { (d.free)(p); });
        gpu.summed = count;
    }

    let mut job = Job { config: [0; CONFIG_WORDS], inputs: [0; 8], nodes: 0, corners: 0, hair: [0; 3], outputs: 0, images: [0; 4], settings,
        batch: [0; 4], size: [0; 2], knobs: [0; 2], air: 0, depth: 0 };
    for (to, from) in job.config.iter_mut().zip(blobs[0].chunks_exact(4)) {
        *to = u32::from_ne_bytes([from[0], from[1], from[2], from[3]]);
    }
    if gpu.held.len() != 3 || gpu.corners != blobs[1] {
        drop(Memory { driver: d, held: std::mem::take(&mut gpu.held) });
        let mut kept = Memory { driver: d, held: Vec::new() };
        let corners = vectors(&blobs[1][..triangles * 48]);
        let (nodes, ids) = tree(corners.chunks_exact(3).map(|t| around(t, 0.0)).collect());
        // In the order of the leaves, each triangle's number beside its first corner.
        let mut order = Vec::with_capacity(corners.len());
        for i in ids {
            let t = &corners[i as usize * 3..i as usize * 3 + 3];
            order.extend([[t[0][0], t[0][1], t[0][2], f32::from_bits(i)], t[1], t[2]]);
        }
        kept.put(blobs[1], "the triangles")?;
        kept.put(bytes_of(&nodes), "the tree")?;
        kept.put(bytes_of(&order), "the triangles of the tree")?;
        gpu.corners = blobs[1].to_vec();
        gpu.held = std::mem::take(&mut kept.held);
    }
    (job.nodes, job.corners) = (gpu.held[1], gpu.held[2]);
    let mut memory = Memory { driver: d, held: Vec::new() };
    const WHAT: [&str; 8] = ["", "the normals", "the rounded edges", "the materials", "the lights", "the emitters", "the textures", "the pixels of the textures"];
    for i in 0..8 {
        job.inputs[i] = if i == 0 { gpu.held[0] } else { memory.put(blobs[i + 1], WHAT[i])? };
    }
    if !blobs[9].is_empty() {
        // Strands change with every view (`grow` in render.rt), so nothing is kept.
        let hair = vectors(blobs[9]);
        if hair.len() / 3 >= 1 << 29 {
            return Err("more strands than fit on a card".to_owned());
        }
        let boxes: Vec<_> = hair.chunks_exact(3).map(|p| {
            let (a, e) = (p[0], p[1]);
            let far = a[0].abs().max(a[1].abs()).max(a[2].abs());
            around(&[a, [a[0] + e[0], a[1] + e[1], a[2] + e[2], 0.0]], a[3].max(a[3] + e[3]) + far * 5e-7)
        }).collect();
        let (nodes, ids) = tree(boxes);
        let (pieces, looks): (Vec<_>, Vec<_>) = ids.iter().map(|&i| i as usize * 3).map(|i| ([hair[i], hair[i + 1]], hair[i + 2])).unzip();
        if told {
            eprintln!("gpu: {} pieces of fur after {:.0} ms", pieces.len(), start.elapsed().as_secs_f64() * 1e3);
        }
        job.hair = [memory.put(bytes_of(&nodes), "the tree of the fur")?, memory.put(bytes_of(&pieces), "the fur")?,
            memory.put(bytes_of(&looks), "the colours of the fur")?];
    }
    // Motion blur: every moment is a scene of its own, with other random numbers. The sums stay on the card.
    let seed = u64::from(job.config[29]) << 32 | u64::from(job.config[28]);
    let seed = seed.wrapping_add(u64::from(moment).wrapping_mul(0x5851_F42D_4C95_7F2D));
    (job.config[28], job.config[29]) = (seed as u32, (seed >> 32) as u32);
    if !last && moment == 0 {
        sums.room(count * 64, "the moments of the frame")?;
        if set == AIR {
            sums.room(count * 16, "the moments of what falls")?;
        }
    }
    if moment > 0 && (gpu.summed != count || sums.held.is_empty()) {
        return Err("the first moments of this frame are lost".to_owned());
    }
    job.outputs = memory.room(count * 64, "the samples")?;
    // What falls: the flakes, for every 8 by 8 pixels which of them lie there, and their sum.
    let mut falls = [0; 4];
    let flakes = blobs[11].len() / 64;
    if set == AIR {
        let at = blobs[10].len() - 4;
        let depths = u32::from_ne_bytes([blobs[10][at], blobs[10][at + 1], blobs[10][at + 2], blobs[10][at + 3]]) as usize;
        job.air = memory.put(blobs[10], "the weather")?;
        job.depth = memory.room(count * 4 * depths, "the depths of the samples")?;
        if flakes > 0 {
            let (first, list) = tiles(&vectors(blobs[11]), w as usize, h as usize);
            falls = [memory.put(blobs[11], "what falls")?, memory.put(bytes_of(&first), "what falls")?, memory.put(bytes_of(&list), "what falls")?,
                match sums.held.get(1) { Some(&p) => p, None => memory.room(count * 16, "what falls")? }];
        }
    }
    timings.build_ms = start.elapsed().as_secs_f64() * 1e3;

    let spent: [std::cell::Cell<(u32, f64, f64)>; 12] = Default::default();
    // A launch is kept to a fraction of a second, or a card that also draws the screen would freeze
    // it and be reset. Samples and pixels per launch do not change the picture.
    let busy = gpu.card.busy;
    let run = |kernel: usize, job: &Job, wait: bool| {
        let mut job = *job;
        let (x, high) = ((job.size[0] + 7) / 8, (job.size[1] + 7) / 8);
        // The first pixel row of those that trace is in the job already, the others start at the top.
        let most = if kernel == TRACE { high } else { ((1 << 15) / x).max(1) };
        for first in (0..high).step_by(most as usize) {
            let start = told.then(Instant::now);
            if kernel != TRACE {
                job.batch[3] = first * 8;
            }
            let mut args = [&job as *const Job as *mut c_void];
            d.ok(unsafe { (d.launch)(kernels[kernel], x, most.min(high - first), 1, 64, 1, 1, 0, 0, args.as_mut_ptr(), null_mut()) }, KERNELS[kernel])?;
            // Windows hands launches on in one lump if nothing waits for them.
            if wait || told || busy < 0.4 {
                d.ok(unsafe { (d.wait)() }, KERNELS[kernel])?;
            }
            if let Some(start) = start {
                let (n, all, most) = spent[kernel].get();
                let t = start.elapsed().as_secs_f64() * 1e3;
                spent[kernel].set((n + 1, all + t, most.max(t)));
            }
        }
        Ok::<(), String>(())
    };

    let turn = super::select::turn();
    let start = Instant::now();
    let tell = |what: &str, n: usize| if told {
        eprintln!("gpu: {what} ({n}) done after {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    let mut budget = (1usize << if busy < 0.4 { 18 } else { 20 }) * 6 / bounces.max(6) as usize;
    let mut s = 0;
    while s < samples {
        // All pixels at once, and only as many samples of each as that leaves room for: a card has work for
        // 100,000 lanes and more, and a launch lasts as long as its slowest pixel.
        let batch = ((budget / count).clamp(1, 64) as u32).min(samples - s);
        let mut y = 0;
        while y < h {
            let rows = ((budget / (batch as usize * w as usize)) as u32).max(8).min(h - y);
            let rows = if rows < h - y { rows & !7 } else { rows };
            job.batch = [s, batch, 0, y];
            job.size = [w, rows];
            let t = Instant::now();
            run(TRACE, &job, true)?;
            y += rows;
            let t = t.elapsed().as_secs_f64();
            // Within a pass the batch is fixed, so only the rows follow the new budget.
            if t < busy / 4.0 && budget < 1 << 28 {
                budget *= 2;
            } else if t > busy {
                budget = (budget / 2).max(1 << 12);
            }
        }
        s += batch;
    }
    if let Some(&all) = sums.held.first() {
        (job.size, job.images, job.knobs) = ([w, h], [all, 0, 0, 0], [moment, u32::from(last)]);
        run(MOMENTS, &job, true)?;
    }
    if flakes > 0 {
        let mut job = job;
        job.images = falls;
        // Their light need not come far, and what comes to it by way of other things must not flash.
        job.config[17] = (0.4 / settings[0]).to_bits();
        job.config[23] = bounces.min(1);
        // So that Random.metal starts as Rng::new(moment ^ number, number) on the CPU.
        let seed = u64::from(moment).wrapping_mul(0xF1DE_83E1_9937_733D);
        job.knobs = [seed as u32, (seed >> 32) as u32];
        job.size = [1024, flakes.div_ceil(1024) as u32];
        // One path each will do for a moment.
        job.batch = [flakes as u32, if moment == 0 && last { 6 } else { 1 }, 0, 0];
        tell("samples", samples as usize);
        run(FLAKES, &job, true)?;
        tell("light of flakes", flakes);
        job.size = [w, h];
        job.knobs = [moment, 0];
        run(STREW, &job, true)?;
        tell("flakes in the picture", flakes);
    }
    timings.trace_ms = start.elapsed().as_secs_f64() * 1e3;
    drop(turn);
    if !last {
        gpu.sums = std::mem::take(&mut sums.held);
        return Ok(());
    }
    let total = samples * (moment + 1);
    job.config[22] = total;
    let denoise = denoise && total < 4096;

    let start = Instant::now();
    let stride = count * 16;
    // The last moment has resolved the sums into job.outputs, freeing four planes.
    let a = match sums.held.first() {
        Some(&p) => p,
        None => memory.room(if denoise { 4 * stride } else { stride }, "the picture")?,
    };
    // Bloom reuses filter scratch or, after resolve, the sample buffer.
    let b = if denoise { a + stride as Ptr } else { job.outputs };
    job.size = [w, h];
    let mut step = |kernel: usize, images: [Ptr; 4], knobs: [u32; 2]| {
        (job.images, job.knobs) = (images, knobs);
        run(kernel, &job, false)?;
        if kernel == FALL {
            job.config[22] = 65536; // the samples that it counts from then on
        }
        Ok::<(), String>(())
    };
    if denoise {
        let (paint, guides) = (b + stride as Ptr, b + 2 * stride as Ptr);
        step(PREPARE, [a, paint, guides, 0], [0; 2])?;
        // Two passes over the albedo, the light divided by it, four over the light, and back.
        for pass in 0..6u32 {
            let side = if pass < 2 { paint } else { a };
            if pass == 2 {
                step(PAINT, [a, paint, 0, 0], [0; 2])?;
            }
            let (from, to) = if pass & 1 == 1 { (b, side) } else { (side, b) };
            // The second and last passes over the light allow for more noise.
            step(FILTER, [from, to, guides, 0], [1 << if pass < 2 { pass } else { pass - 2 }, u32::from(pass == 3 || pass == 5)])?;
        }
        step(PAINT, [a, paint, 0, 0], [1, 0])?;
    } else {
        step(RESOLVE, [a, 0, 0, 0], [0; 2])?;
    }
    if flakes > 0 {
        step(FALL, [a, 0, 0, falls[3]], [moment + 1, 0])?;
    }
    if settings[2] > 0.0 {
        step(BLOOM_START, [a, b, 0, 0], [0; 2])?;
        for pass in 0..12u32 {
            step(BLOOM_PASS, [a, b, 0, 0], [pass, 0])?;
        }
    }
    step(FINISH, [a, 0, 0, 0], [0; 2])?;
    d.ok((d.download)(rgb.cast(), job.outputs, count * 3), "the picture did not come back")?;
    if transparent {
        d.ok((d.download)(alpha.cast(), job.outputs + (count * 3) as Ptr, count), "the alpha plane did not come back")?;
    }
    timings.finish_ms = start.elapsed().as_secs_f64() * 1e3;
    if told {
        for (name, (n, all, most)) in KERNELS.iter().zip(spent.map(|x| x.get())).filter(|x| x.1.0 > 0) {
            eprintln!("gpu: {name} ran {n} times, {all:.1} ms, the longest {most:.1} ms");
        }
    }
    Ok(())
}

/// # Safety
/// The pointers are those of ../metal/gpu.rs: twelve buffers, four settings, and `error` with
/// room for `error_cap` bytes. A null RGB pointer keeps the sums on the card until the last
/// moment, which supplies packed RGB and optional alpha planes.
#[no_mangle]
pub unsafe extern "C" fn bob_render(_: *const c_char, buffers: *const Blob, settings: *const f32, denoise: u32, rgb: *mut u8, alpha: *mut u8,
    timings: *mut Timings, error: *mut u8, error_cap: usize) -> i32 {
    let mut blobs: [&[u8]; 12] = [&[]; 12];
    for (i, b) in blobs.iter_mut().enumerate() {
        let from = &*buffers.add(i);
        if from.length > 0 {
            *b = std::slice::from_raw_parts(from.bytes.cast(), from.length);
        }
    }
    let settings = [*settings, *settings.add(1), *settings.add(2), *settings.add(3)];
    match frame(&blobs, settings, denoise != 0, rgb, alpha, &mut *timings) {
        Ok(()) => 0,
        Err(e) => {
            let n = e.len().min(error_cap.saturating_sub(1));
            std::ptr::copy_nonoverlapping(e.as_ptr(), error, n);
            *error.add(n) = 0;
            1
        }
    }
}

/// The first line of `devices`, for ../metal/gpu.rs.
/// # Safety
/// `name` has room for `capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn bob_device(name: *mut u8, capacity: usize) -> i32 {
    let (s, code) = match pick() {
        Ok(c) => (c[0].name.clone(), 0),
        Err(e) => (e, 1),
    };
    let n = s.len().min(capacity - 1);
    std::ptr::copy_nonoverlapping(s.as_ptr(), name, n);
    *name.add(n) = 0;
    code
}
