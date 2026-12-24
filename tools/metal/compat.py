"""Translate Bob's Rattle modules to Rust 2021 in a disposable build directory.

This is specific to Bob. The Rust build keeps the runtime checks and does
not run Rattle's prover. The original .rt files remain the source of truth.
The builds for Metal, for graphics cards (../gpu) and for Windows and macOS (../native) start here.
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def translate(work: Path, *, backend="cpu") -> None:
    """Every module of Bob as Rust in `work`, with the functions of Rattle's library that Rust's differ from."""
    modules = {p.stem: p for p in (ROOT / "src").glob("*.rt")}
    modules["kernel"] = ROOT / "kernel/src/lib.rt"
    for name, path in modules.items():
        (work / f"{name}.rs").write_text(convert(name, path.read_text(encoding="utf-8"), backend=backend), encoding="utf-8", newline="\n")
    shutil.copy(ROOT / "tools/native/elementary.rs", work)

_DELIMITERS = re.compile(r"""//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[(){}\[\];]""")


def convert(name: str, source: str, *, backend="metal") -> str:
    """Adapt one module by stem, using 'kernel' for kernel/src/lib.rt."""
    def sub(pattern: str, replacement, expected: int = 1, label: str = "") -> None:
        nonlocal source
        source, count = re.subn(pattern, replacement, source, flags=re.M)
        if count != expected:
            raise ValueError(f"{name}: expected {expected} match(es) for {label or pattern!r}, found {count}")

    def edit(old: str, new: str, expected: int = 1) -> None:
        sub(re.escape(old), lambda _: new, expected)

    def binding(var: str, replace=None, prefix: str = "") -> str:
        return statement(rf"let\s+{var}\s*(?::[^=;]+)?=\s*" + prefix, replace)

    def statement(head: str, replace=None) -> str:
        # A semicolon inside a block, string or line comment does not end a statement.
        nonlocal source
        (start,) = re.finditer(r"^[ \t]*" + head, source, re.M)
        depth = 0
        for token in _DELIMITERS.finditer(source, start.start()):
            ch = token[0]
            if ch == ";" and depth == 0:
                expr = source[start.end():token.start()]
                if replace:
                    source = source[:start.start()] + replace(start[0], expr) + source[token.end():]
                return start[0] + expr + ";"
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                if not depth:
                    break
                depth -= 1
        raise ValueError(f"{name}: unterminated statement matching {head!r}")

    gap = r"(?:\s|//[^\n]*\n)*"

    def pattern(code: str) -> str:
        # Match literal code tokens across whitespace, line comments and trailing commas.
        parts = []
        tokens = re.findall(r"\w+|::|->|&&|\+=|\S", code)
        for i, token in enumerate(tokens):
            part = rf"\b{token}\b" if token.isidentifier() else re.escape(token)
            if token in (")", "}") and (tokens[i - 1].isidentifier() or tokens[i - 1] == ">"):
                part = r"(?:," + gap + ")?" + part
            parts.append(part)
        return gap.join(parts)

    def hook(code: str, replacement: str, prefix: str = r"^[ \t]*") -> None:
        sub(prefix + pattern(code), replacement, label=code)

    # These attributes and the Drop derive are specific to Rattle. Restrict
    # substitutions to whole attribute lines, leaving strings/comments alone.
    source = re.sub(r"^#\[(?:total|unconfined|derive\(Drop\))\]$", "", source, flags=re.M)
    source = re.sub(r"^#\[derive\(Drop, (\w+(?:, \w+)*)\)\]$", r"#[derive(\1)]", source, flags=re.M)
    # Rattle only: a function that asks nothing of its arguments.
    if name != "render":
        source = source.replace(" + Unconditional)", ")")
    # Unstable in rustc. The room is there, so it is the same as push.
    source = re.sub(r"let _ = (\w+)\.push_within_capacity\(", r"\1.push(", source)
    if name in ("main", "kernel"):
        edit('#![targets("x86_64-linux")]', "")
    if name == "kernel":
        edit("ghost { from std.List use Mem, Nodup };", "")
        # Bob's contracts are single-line annotations immediately before a body.
        source = re.sub(r"^    ensures \{ [^{}\n]+ \}$(?=\n\{)", "", source, flags=re.M)
    elif name == "main":
        edit("mod at;", "mod kernel;\nmod elementary;\nmod at;")
    elif name in ("mesh", "export"):
        edit("kernel::", "crate::kernel::")
        if name == "export" and backend == "metal":
            for fn in ("crc_table", "crc", "adler"):
                sub(rf"^((?:pub\s+)?fn\s+){fn}(?=\s*\()", rf"\1bob_{fn}")
            source += """
#[path = "render/checksum.rs"]
mod checksum;
use checksum::{crc, crc_table};
pub use checksum::adler;
"""
    elif name == "cli":
        # Rattle's write-failure handler takes a message and a source location.
        edit("core::panicking::abort_at(", "write_failed(", 2)
        source += '\nfn write_failed(msg: &str, _: &[u8]) -> ! { panic!("{msg}") }\n'
    if name == "cli" and backend != "cpu":
        hook("if sc.render.width.saturating_mul(sc.render.height)", "    if sc.render.width.max(8).saturating_mul(sc.render.height.max(8))")
        source += "mod frames;\n"
        edit("struct Opts {", "struct Opts {\n    metal: bool,")
        if backend == "metal":
            default = "true"
            gpu = "o.metal = auto::ask(),"
            device = '''"metal" | "gpu" => auto::ask(),
                    "cpu" => false,
                    _ => return Err(fail(st("--device expects metal or cpu"))),'''
            devices = r'say(&format!("metal  {}\n", render::device().map_or_else(|e| e, |d| d + " (ray tracing)")));'
            usage = r"view FILE.pipe   (live 3D window)\n  {p} devices\n  render and eval accept --gpu (default) or --cpu"
        else:
            default = "render::wanted()"
            gpu = '{ o.metal = true; render::choose("")?; }'
            device = '''"gpu" => { render::choose("")?; true }
                    "cpu" => false,
                    n => { render::choose(n)?; true }'''
            devices = "say(&render::devices());"
            usage = r"devices\n  render and eval accept --gpu (the default when there is a card), --device N or --cpu"
            edit("/* spec */", '_ if is(&args[1], "check") => crate::check::run(&args[2..], VERSION, PROJECT_URL).map_err(fail),\n        /* spec */')
        edit("= Opts {", "= Opts { metal: " + default + ",")
        edit('"--json" =>', '''"--cpu" => o.metal = false,
            "--gpu" => %s
            "--device" => {
                o.metal = match next(i)?.as_str() {
                    %s
                };
                i += 1;
            }
            "--json" =>''' % (gpu, device))
        edit("/* spec */", r'''_ if is(&args[1], "devices") => {
            say(&format!("cpu    {} threads\n", std::thread::available_parallelism().map_or(1, |x| x.get())));
            %s
            Ok(())
        }
        /* spec */''' % devices)
        edit(r"""say_s(words!("bob ", VERSION, '\n', PROJECT_URL, '\n'));""", r'say(&format!("{} {}\n{}\n", render::program(), VERSION, PROJECT_URL));')
        edit("spec_text(t)", 'spec_text(t).replace("bob ", &format!("{} ", render::program()))')
        edit("fn usage()", r"""fn usage() -> String {
    let p = render::program();
    bob_usage().replace("bob ", &format!("{p} ")) + &format!("\n  {p} %s")
}

fn bob_usage()""" % usage)
        if backend == "metal":
            source += "mod auto;\nmod view;\n"
            edit("/* spec */", '_ if is(&args[1], "view") => view::run(&args),\n        /* spec */')
            hook("load_images(sc)", """    if o.metal {
        auto::check(sc).map_err(fail)?;
    }
    load_images(sc)""")
            hook("Ok(render::render(sc, &all,", r"    let mut on = |metal| render::render(sc, &all, metal,")
            hook("sum, moment, last, held))", r"""sum, moment, last, held);
    let metal = o.metal && last && moment == 0 && auto::metal(sc);
    match on(metal) {
        Err(e) if metal && auto::instead(&e) => on(false),
        image => image,
    }.map_err(fail)""", prefix="")
        else:
            hook("Ok(render::render(sc, &all,", "    render::render(sc, &all, o.metal,")
            hook("sum, moment, last, held))", "sum, moment, last, held).map_err(fail)", prefix="")
            # After the first moment the card owns the partial sum. Replay from the original camera.
            edit("struct Opts {", "#[derive(Clone)]\nstruct Opts {")
            hook("let mut sum = Vec::new();", r"\g<0>\n    let held = it.held;\n    let mut cpu = None;")
            binding("img", lambda head, args: "        let o = cpu.as_ref().unwrap_or(o);\n" + head + "match " + args.removesuffix("?") + """ {
            Err(e) if j > 1 && o.metal && sum.is_empty() && render::fallback(&e) => {
                cpu = Some(Opts { metal: false, ..o.clone() });
                it.held = held;
                j = 0;
                continue;
            }
            image => image?,
        };""", prefix=rf"(?={pattern('render_image(')})")
        # Keep Bob's loop for serial frames, but fail if the pipeline would bypass new work.
        init = pattern("let mut render_stats = String::new(); let mut k = 0;")
        loop = pattern("""while k < n && !o.renders.is_empty() {
            render_stats = render_frame(&mut it, &src, o, k, n, fps, &mut written)?;
            k += 1;
        }""")
        sub(r"^[ \t]*" + init + "(?=" + gap + loop + ")",
            "    let (mut render_stats, mut k) = frames::run(&mut it, &src, o, n, fps, &mut written)?;", label="frame loop")
    elif name == "lang":
        edit("asked.span(", "asked.as_str().span(")
    elif name == "render":
        # Bob 1.0 uses portable SIMD, still unstable in rustc. Keep stable Rust installs working.
        edit("use std::simd::cmp::SimdPartialOrd;", "mod lanes;")
        edit("use std::simd::{f32x8, f64x2, f64x4, Select};", "use lanes::{f32x8, f64x2, f64x4};")
        edit("use std::simd::num::SimdFloat;", "")
        edit("use std::simd::StdFloat;", "")
        edit("(dyn Fn() -> Real + Unconditional)", "dyn Fn() -> Real")
        edit("Rows + Sync + Unconditional", "Rows + Sync")
        edit("hd.join()", 'hd.join().expect("render worker panicked")')

    if name == "render" and backend != "cpu":
        # Restrict the dispatch edits to render's body, which closes at column zero.
        before, source, after = re.split(r"(?ms)(^pub fn render\b.*?^\})", source)
        hook("clock: &dyn Fn() -> Real", r"metal: bool, \g<0>", prefix="")
        hook("held: &mut Held) -> Image", "held: &mut Held) -> Result<Image, String>", prefix="")
        hook("let rs = &sc.render;", r"\g<0>\n    let mut metal_bounds = Vec::new();")
        statement(pattern("pieces("), lambda head, args: head + args + """;
        if metal { metal_bounds.resize(mats.len(), if bent { extent(&m.verts) } else { (plo, phi) }); }""")
        binding(r"\w+", lambda head, build: head + """if metal
        && !(rs.photo && sc.camera.focus <= rl(0.0) && rs.frames <= rl(1.0))
        && (held.gain > rl(0.0) || !rs.meter || rs.tonemap > 2 && rs.tonemap < 6) {
        Bvh { wides: Vec::new(), quads: Vec::new(), tris, attrs, hair: false }
    } else {
        %s
    };""" % build, prefix=rf"(?={pattern('Bvh::build(')})")
        # Reuse Bob's exposure and automatic bloom expressions for Metal.
        binding("exp", lambda head, value: head + value + """;
    if metal {
    %s
        return gpu::render(&ctx, &cam, &metal_bounds, rs, [w, h, spp], exp, bl, nlights, (moment, last));
    }""" % binding("bl"))
        hook("Image { w, h, rgb, a, stats }", '    Ok(Image { w, h, rgb, a, stats: cat!(stats, " backend=cpu") })')
        source = before + source + after + "\nmod gpu;\npub use gpu::{device, program};\n"
    elif name == "text":
        edit("use std::simd::cmp::SimdPartialEq;", '#[path = "render/lanes.rs"]\nmod wide;')
        edit("use std::simd::u8x32;", "use wide::u8x32;")
    elif name == "math":
        edit("while out.len() < n && out.push_within_capacity(v).is_ok() {", "while out.len() < n {\n        out.push(v);")
        edit("use std::simd::u32x8;", '#[path = "render/lanes.rs"]\nmod lanes;\nuse lanes::u32x8;')
        # Rattle's Drop bound means "owns a destructor"; Rust's Drop trait does not.
        edit("pub fn discard<T: Drop>(x: T)", "pub fn discard<T>(x: T)")
        # What `put` promises to the prover.
        edit("    ghost with_last: { Self → T → Self };\n\n", "")
        edit("    ghost with_last = { λ old x. old ++ [ x ] };\n\n", "")
        edit("x: T)\n        ensures { self.new ≡ with_last self.old x };", "x: T);")
    elif name == "real":
        # Rust f64 already admits NaNs and float-to-integer casts saturate.
        edit("use std::num::MaybeNan;", "")
        edit("fn wide(x: f64) -> MaybeNan<f64>", "fn wide(x: f64) -> f64")
        edit("MaybeNan::new(x)", "x")
        edit("fn narrow(x: MaybeNan<f64>)", "fn narrow(x: f64)")
        edit("std::num::casts::FloatCast::cast(x)", "x as i64")
        edit("std::num::casts::FloatCast::cast(self.0)", "self.0 as _", 2)
        # As Rattle works them out: the system's own differ in the last bit.
        for f in ("sin", "cos", "tan", "asin", "acos", "atan", "exp", "ln"):
            edit(f"self.0.{f}()", f"crate::elementary::{f}(self.0)")
        for f, e in (("atan2", "x.0"), ("powf", "e.0"), ("powi", "e")):
            edit(f"self.0.{f}({e})", f"crate::elementary::{f}(self.0, {e})")

    # Keep rustc style allowances local to translated modules.
    if name != "main":
        source = "#![allow(unused_parens, unused_imports, unused_assignments, unused_comparisons, dead_code)]\n" + source
    return source
