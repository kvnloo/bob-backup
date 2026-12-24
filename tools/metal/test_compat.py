"""The Metal adapter translates the current sources."""
import importlib.util
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from compat import convert, translate  # noqa: E402
from build import prepare  # noqa: E402


class Compat(unittest.TestCase):
    def test_real_and_text_convert(self):
        for name in ("real", "text"):
            with self.subTest(name=name):
                source = (ROOT / "src" / (name + ".rt")).read_text(encoding="utf-8")
                code = convert(name, source)
                self.assertIn("pub ", code)
                self.assertNotIn("#[unconfined]", code)

    def test_prepare_applies_to_current_sources(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            prepare(work)
            for name in ("main.rs", "cli.rs", "render.rs", "real.rs", "text.rs"):
                self.assertTrue((work / name).is_file(), name)
            self.assertTrue((work / "main.rs").stat().st_size > 0)

    def test_the_hooks_for_windows_find_their_places(self):
        spec = importlib.util.spec_from_file_location("native", HERE.parent / "native/build.py")
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            translate(work)
            native.host(work)
            native.words(work)
            native.windows(work)
            self.assertIn("crate::host::args()", (work / "cli.rs").read_text(encoding="utf-8"))

    def test_checksum_hooks(self):
        source = (ROOT / "src/export.rt").read_text()
        convert("export", source.replace("fn ", "fn  "))
        with self.assertRaises(ValueError):
            convert("export", source.replace("crc_table", "crc"))

    def test_dispatch_preserves_bob_expressions(self):
        source = (ROOT / "src" / "render.rt").read_text()
        source = source.replace("held: &mut Held)", "held: &mut Held,\n)")
        source = re.sub(r"Bvh\s*::\s*build\s*\(", "Bvh :: build ( // test; keep arguments\n        extra_arg, ", source)
        pieces = "pieces( // mesh; keep arguments\n        "
        source = re.sub(r"(?m)^[ \t]*pieces\s*\(", "        " + pieces, source)
        bloom = 'let bl: Real = { let mode = ";"; custom_bloom(mode) };'
        source = re.sub(r"let\s+bl\s*=\s*[^;]+;", "// Bvh::build(old);\n    " + bloom, source)
        source = re.sub(r"(?m)^    let (?:rs|exp) = .*", r"    //\g<0>\n\g<0>", source)
        source = source.replace("let (plo, phi)", "let (plo,phi)").replace("a, stats }", "a, stats,\n    }")
        source += "\nfn unrelated() {\n    let bl = 0;\n}\n"
        setup, _ = convert("render", source).split("gpu::render")
        self.assertIn("extra_arg", setup)
        self.assertIn(bloom, setup)
        self.assertIn(pieces, setup)

    def test_frame_hooks(self):
        source = (ROOT / "src" / "cli.rt").read_text() + "\n// load_images(sc)\n"
        formatted = re.sub(r"while\s+k\s*<\s*n\s*&&", "while k<n &&", source)
        formatted = re.sub(r"&\s*mut\s+written\s*,?\s*\)\s*\?;", "&mut written, // outputs\n        )?;", formatted)
        formatted = re.sub(r"width\s*\.\s*saturating_mul", "width\n        .saturating_mul", formatted)
        formatted = re.sub(r"&\s*all\s*,\s*", "& all , // timer; keep closure\n        ", formatted)
        for backend in ("metal", "gpu"):
            code = convert("cli", formatted, backend=backend)
            self.assertIn("frames::run", code)
            self.assertIn("timer; keep closure", code)
            self.assertIn("// outputs", code)
        for case, invalid in {
            "missing": source.replace("load_images", "skip_images"),
            "duplicate": source + "\nload_images( sc )",
            "changed argument": re.sub(r"(=\s*render_frame\s*\()", r"\1extra, ", source),
            "changed loop": re.sub(r"while\s+k\s*<\s*n\s*&&", "while k<=n &&", formatted),
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                convert("cli", invalid)


if __name__ == "__main__":
    unittest.main()
