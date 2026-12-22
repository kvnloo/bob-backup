"""The FBX build's lines find their places in the current sources, on Linux, Windows and macOS."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fbx = load("fbx_build", HERE / "build.py")


class Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name) / "fbx"
        cls.work.mkdir()
        fbx.prepare(cls.work)

    def test_the_lines_are_in_place(self):
        src = self.work / "src"
        for file, text in (("main.rt", "mod fbx_shape;"), ("export.rt", "pub fn part_pivot"), ("cli.rt", "match fbx_main(&args)"),
                           ("cli.rt", "if fbx_wanted(o, path) {"), ("cli.rt", "fn fbx_main("), ("spec.txt", "\n@fbx\n")):
            self.assertIn(text, (src / file).read_text(encoding="utf-8"))
        subprocess.run([sys.executable, "tools/text/pack.py", "--check"], cwd=self.work, check=True, stdout=subprocess.DEVNULL)

    def test_a_lost_place_stops_the_build(self):
        file = self.work / "lost.rt"
        for text in ("mod other;\n", "mod export;\nmod export;\n"):
            file.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lost.rt: expected once"):
                fbx.edit(file, "^mod export;$", "")

    def test_windows_and_linux(self):
        native = load("fbx_native", self.work / "tools/native/build.py")
        with TemporaryDirectory() as directory:
            work = Path(directory)
            native.translate(work)
            native.host(work)
            native.words(work)
            native.windows(work)
            code = (work / "cli.rs").read_text(encoding="utf-8")
            self.assertIn("fn fbx_main(", code)
            self.assertNotIn("std::env::args()", code)

    def test_macos(self):
        # In a process of its own: these modules have the names of this folder's.
        (self.work / "mac").mkdir()
        subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'tools/metal'); import build, pathlib; build.prepare(pathlib.Path('mac'))"],
                       cwd=self.work, check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertTrue((self.work / "mac/fbx_shape.rs").is_file())


if __name__ == "__main__":
    unittest.main()
