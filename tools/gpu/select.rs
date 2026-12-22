//! Which renderer a scene gets: the cards, the choice on the command line, and what still needs the CPU.
use super::bridge;
use crate::process;
use super::{Held, Image, Mesh, Real, Rows, Scene};
use std::sync::atomic::{AtomicBool, Ordering};

/// Without a flag, a GPU renders if there is one.
pub fn wanted() -> bool {
    bridge::ready().is_ok()
}

/// Whether the command line asks for a card: then one that fails is an error.
static ASKED: AtomicBool = AtomicBool::new(false);

/// `--gpu` (an empty name) or `--device N`.
pub fn choose(n: &str) -> Result<(), String> {
    ASKED.store(true, Ordering::Relaxed);
    if !n.is_empty() {
        bridge::choose(n.parse().map_err(|_| "--device expects gpu, cpu or a number from `devices`".to_owned())?);
    }
    bridge::ready().map_err(|e| format!("{e}\nUse --cpu to render without one."))
}

pub fn devices() -> String {
    bridge::devices()
}

static LOST: AtomicBool = AtomicBool::new(false);

/// A precision loss affects one frame. A driver failure rules out the card for the rest.
pub fn fallback(e: &str) -> bool {
    static SAID: AtomicBool = AtomicBool::new(false);
    if e == super::gpu::FLAT {
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("note: rendering on the CPU, because a part is too small this far from the origin for the GPU");
        }
    } else if ASKED.load(Ordering::Relaxed) {
        return false;
    } else {
        LOST.store(true, Ordering::Relaxed);
        eprintln!("note: rendering on the CPU, because the GPU did not\n  {e}");
    }
    true
}

/// Bob's `render`. If nobody asked for a card, one that fails leaves this picture and the rest to the CPU.
#[allow(clippy::too_many_arguments)]
pub fn render(sc: &Scene, parts: &Vec<&Mesh>, gpu: bool, clock: &dyn Fn() -> Real, sum: &mut Rows, moment: usize, last: bool, held: &mut Held) -> Result<Image, String> {
    // Once the CPU has accumulated a shutter sample, it must finish the frame.
    let gpu = gpu && sum.is_empty() && !LOST.load(Ordering::Relaxed);
    bridge::MOMENT.set((moment as u32, last));
    match super::render_on(sc, parts, gpu, clock, sum, moment, last, held) {
        Err(e) if gpu && moment == 0 && fallback(&e) => {
            super::render_on(sc, parts, false, clock, sum, moment, last, held)
        }
        image => image,
    }
}

/// Set for the processes that share a batch: the number of the card, then the file whose lock is the turn.
const MARK: &str = "BOB_GPU_SHARE";
fn mark() -> Option<(i32, std::ffi::OsString)> {
    let s = std::env::var_os(MARK)?.into_string().ok()?;
    let (card, file) = s.split_once(' ')?;
    Some((card.parse().ok()?, file.into()))
}

/// Renders the scripts of a batch in two processes for every card: one reads its next scene while the other
/// has the card. None if this is one of them, or there is nothing to share.
pub fn halves(scripts: &[String], variants: usize, exts: &[String]) -> Option<Result<(), String>> {
    if scripts.len() < 2 || scripts.iter().any(|s| s == "-") || std::env::var_os(MARK).is_some() {
        return None;
    }
    // Workers cannot see each other's output paths. Leave possible clashes to the
    // single-process check, which knows how many frames each script actually wrote.
    // cup with --ext alt.glb and cup.alt with --ext glb write the same file.
    if exts.iter().any(|e| e.contains('.')) {
        return None;
    }
    let mut stems = std::collections::HashSet::new();
    for script in scripts {
        let stem = std::path::Path::new(script).file_stem()?.to_str()?;
        if !stems.insert(stem) {
            return None;
        }
    }
    for stem in &stems {
        if let Some((base, suffix)) = stem.rsplit_once('_') {
            // A still can be a numbered frame. With variants it can also be
            // <base>_<variant>_<frame> when the still's own index has four digits.
            let frame = variants == 0 && suffix.len() == 4 && suffix.bytes().all(|b| b.is_ascii_digit());
            let variant = variants > 1000 && suffix.parse::<usize>().is_ok_and(|i| i < variants);
            if stems.contains(base) && (frame || variant) {
                return None;
            }
        }
    }
    // Filtering by name is ambiguous if a command or option value is also a
    // script (e.g. --ext png with a script called png). Keep all arguments then.
    let args = process::args();
    let names: std::collections::HashSet<_> = scripts.iter().collect();
    if args.iter().filter(|a| names.contains(*a)).ne(scripts) {
        return None;
    }
    let team = bridge::team();
    // Who holds the lock on its card's file has the card: two at once would only slow each other down.
    let turns: Vec<_> = team.iter().map(|n| std::env::temp_dir().join(format!("bob-gpu-{}-{n}", std::process::id()))).collect();
    for turn in &turns {
        std::fs::File::create(turn).ok()?;
    }
    let several = (team.len() * 2).min(scripts.len());
    let all: Vec<_> = (0..several).map(|k| {
        let mut n = 0;
        let args = args.iter().filter(|a| {
            let script = names.contains(*a);
            n += usize::from(script);
            !script || (n - 1) % several == k
        }).cloned().collect();
        std::env::set_var(MARK, format!("{} {}", team[k % team.len()], turns[k % team.len()].display()));
        process::start(args, None)
    }).collect();
    let mut result = Ok(());
    for one in all {
        match one.map(|p| p.end(None) == Some(true)) {
            Err(e) => result = Err(format!("cannot start another bob-gpu: {e}")),
            Ok(false) => result = Err(String::new()), // it has said why
            Ok(true) => {}
        }
    }
    for turn in turns {
        let _ = std::fs::remove_file(turn);
    }
    Some(result)
}

/// Waits until the other process of a shared batch is done with the card, and has it until this is dropped.
pub(super) fn turn() -> Option<std::fs::File> {
    let file = std::fs::File::open(mark()?.1).ok()?;
    file.lock().ok()?;
    Some(file)
}

/// The card that a process of a shared batch has.
pub(super) fn shared() -> Option<i32> {
    mark().map(|m| m.0)
}
