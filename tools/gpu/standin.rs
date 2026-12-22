//! A driver library without a card, for the checks: the calls of CUDA and of HIP that bridge.rs makes,
//! carried out by running the same kernels as ordinary C++ on the CPU (standin.cpp). It shows that the
//! kernels are right and that the calls fit together. It cannot show that a real card's compiler and driver
//! agree. `build.py --standin` makes it, and it fits only the bob-gpu of the same sources.
//!   BOB_GPU_LIB=target/libstandin.so target/bob-gpu render --gpu ...      (BOB_GPU_API=hip for the other half)
//! What it pretends: BOB_STANDIN_CARDS, how many cards; BOB_STANDIN_MB, their memory; BOB_STANDIN_KIND, AMD's
//! name for them; BOB_STANDIN_FAIL, the error that every wait gives. BOB_STANDIN_SAVE names a folder for AMD's code
//! as it was handed over, a file for each set of kernels. BOB_STANDIN_THREADS is how many it works on.
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]
use std::alloc::{alloc, dealloc, Layout};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

extern "C" {
    fn standin_kernels(kernel: u32, job: *const c_void, x: u32, y: u32);
    fn standin_fur(kernel: u32, job: *const c_void, x: u32, y: u32);
    fn standin_air(kernel: u32, job: *const c_void, x: u32, y: u32);
}
/// `Job` in kernels.cpp.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Job([u8; 1344]);

const KERNELS: [&str; 12] = ["trace", "prepare", "paint", "filter", "resolve", "bloom_start", "bloom_pass", "finish", "moment", "flakes", "strew", "fall"];

static BLOCKS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// The code handed over: a handle is a place in this list, plus one.
static MODULES: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

fn told(name: &str, or: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(or)
}
fn memory() -> usize {
    told("BOB_STANDIN_MB", 8192) << 20
}
fn layout(n: usize) -> Layout {
    Layout::from_size_align(n, 256).unwrap()
}
/// A copy must lie within one block, as on a card.
fn inside(p: usize, n: usize) -> bool {
    BLOCKS.lock().unwrap().range(..=p).next_back().is_some_and(|(at, size)| p + n <= at + size)
}
unsafe fn write_text(to: *mut u8, room: usize, s: &str) {
    let n = s.len().min(room - 1);
    std::ptr::copy_nonoverlapping(s.as_ptr(), to, n);
    *to.add(n) = 0;
}

/// The same call under both makers' names.
macro_rules! both {
    ($($cu:ident $hip:ident($($a:ident: $t:ty),*) $body:block)*) => {$(
        #[no_mangle]
        pub unsafe extern "C" fn $cu($($a: $t),*) -> i32 $body
        #[no_mangle]
        pub unsafe extern "C" fn $hip($($a: $t),*) -> i32 { $cu($($a),*) }
    )*};
}
both! {
    cuInit hipInit(_flags: u32) { 0 }
    cuDeviceGetCount hipGetDeviceCount(n: *mut i32) { *n = told("BOB_STANDIN_CARDS", 1) as i32; 0 }
    cuDeviceGetName hipDeviceGetName(s: *mut u8, n: i32, _card: i32) { write_text(s, n as usize, "stand-in on the CPU, not a card"); 0 }
    cuDeviceTotalMem_v2 hipDeviceTotalMem(n: *mut usize, _card: i32) { *n = memory(); 0 }
    cuDeviceGetAttribute hipDeviceGetAttribute(v: *mut i32, _what: i32, _card: i32) { *v = 1; 0 }
    cuDriverGetVersion hipRuntimeGetVersion(v: *mut i32) { *v = 12040; 0 }
    cuMemGetInfo_v2 hipMemGetInfo(free: *mut usize, all: *mut usize) {
        *all = memory();
        *free = *all - BLOCKS.lock().unwrap().values().sum::<usize>();
        0
    }
    cuModuleGetFunction hipModuleGetFunction(f: *mut u64, module: u64, name: *const c_char) {
        let name = CStr::from_ptr(name).to_str().unwrap();
        let modules = MODULES.lock().unwrap();
        // On a card it has to be in the code: as a text in an AMD file, declared in one for NVIDIA.
        let code = &modules[module as usize - 1];
        let there = if code.starts_with(b"\x7fELF") { format!("\0{name}\0") } else { format!(".entry {name}(") };
        if !code.windows(there.len()).any(|w| w == there.as_bytes()) {
            return 500;
        }
        let bare = name.trim_start_matches("bob_").trim_end_matches("_fur").trim_end_matches("_air");
        let Some(i) = KERNELS.iter().position(|k| *k == bare) else { return 500 };
        let set = if name.ends_with("_fur") { 1 } else if name.ends_with("_air") || i > 8 { 2 } else { 0 };
        *f = (set << 8 | i as u64) + 1;
        0
    }
    cuMemAlloc_v2 hipMalloc(p: *mut usize, n: usize) {
        let mut blocks = BLOCKS.lock().unwrap();
        if n == 0 || blocks.values().sum::<usize>() + n > memory() {
            return if n == 0 { 1 } else { 2 };
        }
        let at = alloc(layout(n));
        at.write_bytes(0xc5, n); // a card's memory is not cleared either
        *p = at as usize;
        blocks.insert(*p, n);
        0
    }
    cuMemFree_v2 hipFree(p: usize) {
        match BLOCKS.lock().unwrap().remove(&p) {
            Some(n) => dealloc(p as *mut u8, layout(n)),
            None => return 1,
        }
        0
    }
    cuMemcpyHtoD_v2 hipMemcpyHtoD(to: usize, from: *const u8, n: usize) {
        if !inside(to, n) { return 1 }
        std::ptr::copy_nonoverlapping(from, to as *mut u8, n);
        0
    }
    cuMemcpyDtoH_v2 hipMemcpyDtoH(to: *mut u8, from: usize, n: usize) {
        if !inside(from, n) { return 1 }
        std::ptr::copy_nonoverlapping(from as *const u8, to, n);
        0
    }
    cuLaunchKernel hipModuleLaunchKernel(f: u64, wide: u32, high: u32, deep: u32, x: u32, y: u32, z: u32, _more: u32,
                                         _stream: *mut c_void, args: *mut *mut c_void, _extra: *mut *mut c_void) {
        if f == 0 || deep != 1 || [x, y, z] != [64, 1, 1] { return 1 }
        // Read at once: a launch may outlive what it was given.
        let job = &*(*args as *const Job);
        let job = *job;
        let (set, kernel, next) = ([standin_kernels, standin_fur, standin_air][(f - 1 >> 8) as usize], (f - 1 & 255) as u32, AtomicU32::new(0));
        let threads = told("BOB_STANDIN_THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()));
        std::thread::scope(|s| {
            let work: Vec<_> = (0..threads).map(|_| {
                s.spawn(|| loop {
                    let y = next.fetch_add(1, Ordering::Relaxed);
                    if y >= high { break }
                    for x in 0..wide {
                        // SAFETY: the kernels write each pixel once, and the buffers live until the launch is over.
                        unsafe { set(kernel, (&job as *const Job).cast(), x, y) };
                    }
                })
            }).collect();
            // Until the threads are gone, not only done: Wine loses the exit code of a program that ends before that.
            work.into_iter().for_each(|w| w.join().unwrap());
        });
        0
    }
    cuCtxSynchronize hipDeviceSynchronize() { told("BOB_STANDIN_FAIL", 0) as i32 }
}

unsafe fn keep(module: *mut u64, code: Vec<u8>) -> i32 {
    let mut modules = MODULES.lock().unwrap();
    modules.push(code);
    *module = modules.len() as u64;
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadDataEx(module: *mut u64, code: *const c_char, _n: u32, _keys: *const i32, _values: *const usize) -> i32 {
    keep(module, CStr::from_ptr(code).to_bytes().to_vec())
}
/// Takes the code object of one kind of card.
#[no_mangle]
pub unsafe extern "C" fn hipModuleLoadData(module: *mut u64, code: *const u8) -> i32 {
    let head = std::slice::from_raw_parts(code, 64);
    if !head.starts_with(b"\x7fELF\x02\x01") || head[18] != 224 || code as usize % 4096 != 0 {
        return 200;
    }
    let number = |at: usize, n: usize| (0..n).fold(0, |sum, i| sum | (head[at + i] as usize) << (8 * i));
    let code = std::slice::from_raw_parts(code, number(40, 8) + number(58, 2) * number(60, 2)).to_vec();
    if let Some(folder) = std::env::var_os("BOB_STANDIN_SAVE") {
        let set = [&b"bob_trace_air"[..], b"bob_trace_fur"].iter().position(|name| code.windows(name.len()).any(|w| w == *name));
        if std::fs::write(std::path::Path::new(&folder).join(["air", "fur", "kernels"][set.unwrap_or(2)]), &code).is_err() {
            return 999;
        }
    }
    keep(module, code)
}
#[no_mangle]
pub unsafe extern "C" fn hipGetDevicePropertiesR0600(to: *mut u8, _card: i32) -> i32 {
    write_text(to, 256, "stand-in on the CPU, not a card");
    write_text(to.add(1160), 256, &std::env::var("BOB_STANDIN_KIND").unwrap_or("gfx1100".to_owned()));
    0
}
#[no_mangle]
pub extern "C" fn hipSetDevice(_card: i32) -> i32 { 0 }
#[no_mangle]
pub extern "C" fn cuCtxSetCurrent(_context: *mut c_void) -> i32 { 0 }
#[no_mangle]
pub extern "C" fn cuDevicePrimaryCtxSetFlags_v2(_card: i32, _flags: u32) -> i32 { 0 }
#[no_mangle]
pub unsafe extern "C" fn cuDevicePrimaryCtxRetain(context: *mut u64, _card: i32) -> i32 { *context = 0; 0 }
