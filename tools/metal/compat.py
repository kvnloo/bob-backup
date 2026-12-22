"""Translate Bob's Rattle modules to Rust 2021 in a disposable build directory.

This is specific to Bob. The Rust build keeps the runtime checks and does
not run Rattle's prover. The original .rt files remain the source of truth.
"""
import re

_DELIMITERS = re.compile(r"""//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|[(){}\[\];]""")


def convert(name: str, source: str) -> str:
    """Adapt one module by stem, using 'kernel' for kernel/src/lib.rt."""
    def sub(pattern: str, replacement, expected: int = 1, label: str = "") -> None:
        nonlocal source
        source, count = re.subn(pattern, replacement, source, flags=re.M)
        if count != expected:
            raise ValueError(f"{name}: expected {expected} match(es) for {label or pattern!r}, found {count}")

    def edit(old: str, new: str, expected: int = 1) -> None:
        sub(re.escape(old), lambda _: new, expected)

    def binding(var: str, replace=None, prefix: str = "") -> str:
        # A semicolon inside a block, string or line comment does not end a let.
        nonlocal source
        pattern = rf"^[ \t]*let\s+{var}\s*(?::[^=;]+)?=\s*" + prefix
        (start,) = re.finditer(pattern, source, re.M)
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
        raise ValueError(f"{name}: unterminated let {var}")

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
    if name in ("main", "kernel"):
        edit('#![targets("x86_64-linux")]', "")
    if name == "kernel":
        edit("ghost { from std.List use Mem, Nodup };", "")
        # Bob's contracts are single-line annotations immediately before a body.
        source = re.sub(r"^    ensures \{ [^{}\n]+ \}$(?=\n\{)", "", source, flags=re.M)
    elif name == "main":
        edit("mod at;", "mod kernel;\nmod at;")
    elif name in ("mesh", "export"):
        edit("kernel::", "crate::kernel::")
        if name == "export":
            edit("(dyn Fn(usize) -> [Real; 4] + Unconditional)", "dyn Fn(usize) -> [Real; 4]")
    elif name == "cli":
        # Rattle's write-failure handler takes a message and a source location.
        edit("core::panicking::abort_at(", "write_failed(", 2)
        source += '\nfn write_failed(msg: &str, _: &[u8]) -> ! { panic!("{msg}") }\n'
        source += "mod frames;\nmod view;\n"
        edit("struct Opts {", "struct Opts {\n    metal: bool,")
        edit("= Opts {", "= Opts { metal: true,")
        edit('"--json" =>', '''"--cpu" => o.metal = false,
            "--gpu" => o.metal = true,
            "--device" => {
                o.metal = match next(i)?.as_str() {
                    "metal" | "gpu" => true,
                    "cpu" => false,
                    _ => return Err(st("--device expects metal or cpu")),
                };
                i += 1;
            }
            "--json" =>''')
        edit("/* spec */", r'''_ if is(&args[1], "view") => view::run(&args),
        _ if is(&args[1], "devices") => {
            say(&format!("cpu    {} threads\n", std::thread::available_parallelism().map_or(1, |x| x.get())));
            say(&format!("metal  {} (ray tracing)\n", render::device()?));
            Ok(())
        }
        /* spec */''')
        edit('cat!("bob ", VERSION,', 'cat!(render::program(), " ", VERSION,')
        edit("spec_text(t)", 'spec_text(t).replace("bob ", &format!("{} ", render::program()))')
        edit("fn usage()", r"""fn usage() -> String {
    let p = render::program();
    bob_usage().replace("bob ", &format!("{p} ")) + &format!("\n  {p} view FILE.pipe   (live 3D window)\n  {p} devices\n  render and eval accept --gpu (default) or --cpu")
}

fn bob_usage()""")
        hook("if sc.render.width.saturating_mul(sc.render.height)",
             "    if sc.render.width.max(8).saturating_mul(sc.render.height.max(8))")
        hook("load_images(sc)", """    if o.metal && sc.has_coat_map() {
        return Err(st("Metal does not support clearcoat_tex; use --cpu"));
    }
    if o.metal && sc.uv_maps() {
        return Err(st("Metal does not support pictures on by UVs; use --cpu"));
    }
    load_images(sc)""")
        sub(r"(^fn render_image\s*\([^)]+\)\s*->\s*)render::Image", r"\1Result<render::Image, String>")
        hook("render::render(sc, &all,", r"\g<0> o.metal,")
        binding("img", lambda head, args: head + args + "?;", prefix=pattern("render_image("))
        # Keep Bob's loop for serial frames, but fail if the pipeline would bypass new work.
        init = pattern("let mut render_stats = String::new(); let mut k = 0;")
        loop = pattern("""while k < n && !o.renders.is_empty() {
            render_stats = render_frame(&mut it, &src, o, k, n, fps, &mut written)?;
            k += 1;
        }""")
        sub(r"^[ \t]*" + init + "(?=" + gap + loop + ")",
            "    let (mut render_stats, mut k) = frames::run(&mut it, &src, o, n, fps, &mut written)?;", label="frame loop")
    elif name == "lang":
        source = source.replace("#[inline(never)]\n#[inline(never)]", "#[inline(never)]")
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

        # Restrict the dispatch edits to render's body, which closes at column zero.
        before, source, after = re.split(r"(?ms)(^pub fn render\b.*?^\})", source)
        hook("clock: &dyn Fn() -> Real", r"metal: bool, \g<0>", prefix="")
        hook("held: &mut Held) -> Image", "held: &mut Held) -> Result<Image, String>", prefix="")
        hook("let rs = &sc.render;", r"\g<0>\n    let metal = metal && last && moment == 0;\n    let mut metal_bounds = Vec::new();")
        sub(r"^[ \t]*pieces\([^;]+;", r"\g<0>\n        if metal { metal_bounds.resize(mats.len(), if bent { extent(&m.verts) } else { (plo, phi) }); }")
        binding(r"\w+", lambda head, build: head + """if metal
        && !(rs.photo && sc.camera.focus <= rl(0.0) && rs.frames <= rl(1.0))
        && (held.gain > rl(0.0) || !rs.meter || rs.tonemap > 2 && rs.tonemap < 6) {
        Bvh { pairs: Vec::new(), quads: Vec::new(), root: (0, 0), tris, attrs }
    } else {
        %s
    };""" % build, prefix=rf"(?={pattern('Bvh::build(')})")
        # Reuse Bob's exposure and automatic bloom expressions for Metal.
        binding("exp", lambda head, value: head + value + """;
    if metal {
    %s
        return gpu::render(&ctx, &cam, &metal_bounds, rs, [w, h, spp], exp, bl, nlights);
    }""" % binding("bl"))
        hook("Image { w, h, rgb, a, stats }", '    Ok(Image { w, h, rgb, a, stats: cat!(stats, " backend=cpu") })')
        source = before + source + after + "\nmod gpu;\npub use gpu::{device, program};\n"
    elif name == "math":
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

    # Keep rustc style allowances local to translated modules.
    if name != "main":
        source = "#![allow(unused_parens, unused_imports, unused_assignments, unused_comparisons, dead_code)]\n" + source
    return source
