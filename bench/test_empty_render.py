"""A picture of nothing is an error with a message, and a film may have frames without a part."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
EMPTY = {
    "empty": "",
    "comment": "# nothing yet\n",
    "underscore": "_a = box(1,1,1)\n",
    "light": 'light("point", at=(0,0,3), power=100)\n',
    "weather": "rain()\n",
    "no faces": "a = box(1,1,1) - box(3,3,3)\n",
}
SMALL = "render(size=(32,24), spp=1%s)\n"
GOES = "a = box(4,4,1) if t < 0.05 else box(4,4,1) - box(8,8,8)\n"
COMES = "a = box(4,4,1) - box(8,8,8) if t < 0.05 else box(4,4,1)\n"


class EmptyRender(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def run_bob(self, *args, source=None):
        return subprocess.run([BOB, *map(str, args)], input=source, text=True, capture_output=True, timeout=60, cwd=self.dir)

    def test_a_picture_of_nothing_is_an_error(self):
        png = self.dir / "a.png"
        for name, source in EMPTY.items():
            for args in (["eval", "--render", png], ["render", "--out", png], ["eval", "--frames", "3", "--render", png]):
                with self.subTest(name=name, args=args[:2]):
                    r = self.run_bob(*args, "-", source=SMALL % "" + source)
                    self.assertEqual(r.returncode, 1)
                    self.assertIn("nothing to render", r.stderr)
                    r = self.run_bob(*args, "--json", "-", source=SMALL % "" + source)
                    self.assertEqual(r.returncode, 1)
                    out = json.loads(r.stdout)
                    self.assertFalse(out["ok"])
                    self.assertIn("nothing to render", out["error"])
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_without_a_picture_it_is_fine(self):
        for name, source in EMPTY.items():
            with self.subTest(name=name):
                r = self.run_bob("eval", "--json", "--visibility", "-", source=source)
                self.assertEqual(r.returncode, 0)
                self.assertTrue(json.loads(r.stdout)["ok"])

    def test_what_a_picture_of_nothing_would_show(self):
        # The rays of --visibility had no tree to go through, which was a crash in 1.2.1.
        for source, parts in (("_helper = box(1)\n", []), ("a = box(1,1,1) - box(3,3,3)\n", ["a"])):
            for ground in ("", "ground()\n"):
                r = self.run_bob("eval", "--json", "--visibility", "--size", "64x48", "-", source=ground + source)
                self.assertEqual(r.returncode, 0, r.stderr)
                got = json.loads(r.stdout)["visibility"]
                self.assertEqual((got["width"], got["height"], list(got["parts"])), (64, 48, parts))
                self.assertTrue(all(p["visible_pixels"] == 0 for p in got["parts"].values()))

    def test_the_other_scripts_and_values_of_a_batch_go_on(self):
        (self.dir / "a.pipe").write_text(SMALL % "")
        (self.dir / "b.pipe").write_text(SMALL % "" + "b = box(1)\n")
        r = self.run_bob("eval", "--json", "--ext", "png", self.dir / "a.pipe", self.dir / "b.pipe")
        self.assertEqual(r.returncode, 1)
        self.assertEqual([json.loads(x)["ok"] for x in r.stdout.splitlines()], [False, True])
        (self.dir / "c.pipe").write_text(SMALL % "" + "s = 1\nc = box(1) - box(s)\n")
        r = self.run_bob("eval", "--json", "--ext", "png", "--variant", "s=3", "--variant", "s=0.5", self.dir / "c.pipe")
        self.assertEqual([json.loads(x)["ok"] for x in r.stdout.splitlines()], [False, True])
        r = self.run_bob("eval", "--set", "s=3", "--render", self.dir / "c.png", self.dir / "c.pipe")
        self.assertEqual(r.returncode, 1)
        self.assertIn("nothing to render", r.stderr)

    def test_size_limit_includes_the_minimum_width(self):
        r = self.run_bob("render", "--out", self.dir / "a.png", "-", source="render(size=(1,4194305))\n")
        self.assertIn("size is at most", r.stderr)

    def test_a_part_can_enter_while_the_shutter_is_open(self):
        scene = "render(size=(16,12), spp=4, fps=10, shutter=1, threads=1)\n"
        for parts in (COMES, GOES, ""):
            r = self.run_bob("render", "--out", self.dir / "a.png", "-", source=scene + parts)
            self.assertEqual(r.returncode, 0 if parts else 1, r.stderr)

    def test_a_film_may_have_frames_without_a_part(self):
        for source in (GOES, COMES):
            for more in ("", ", transparent=true", ', shutter=0.5', ", ground=false"):
                for extra in ("", "rain()\n", "fog(0.02)\n"):
                    with self.subTest(source=source, more=more, extra=extra):
                        r = self.run_bob("eval", "--json", "--frames", "4", "--fps", "30", "--render", self.dir / "f.png", "-", source=SMALL % more + extra + source)
                        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                        self.assertEqual(len(json.loads(r.stdout)["written"]), 4)


if __name__ == "__main__":
    unittest.main()
