"""Convex bevel regressions. Run with BOB=/path/to/bob python3 bench/test_convex_bevel.py."""
import json
import os
from pathlib import Path
import subprocess
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")


class ConvexBevelTests(unittest.TestCase):
    def check_solid(self, expression, bounds, volume, genus=0):
        run = subprocess.run(
            [BOB, "eval", "--full", "-"], input=f"piece = {expression}\n",
            text=True, capture_output=True, check=True,
        )
        result = json.loads(run.stdout)
        self.assertTrue(result["ok"])
        part = result["parts"]["piece"]
        self.assertTrue(part["watertight"])
        self.assertEqual(part["components"], 1)
        self.assertEqual(part["genus"], genus)
        self.assertEqual(part["boundary_edges"], 0)
        self.assertEqual(part["non_manifold_edges"], 0)
        self.assertAlmostEqual(part["volume"], volume, delta=volume * 1e-7)
        for i, radius in enumerate(bounds):
            self.assertAlmostEqual(part["bbox_min"][i], -radius, places=7)
            self.assertAlmostEqual(part["bbox_max"][i], radius, places=7)

    def test_inner_and_outer_corners_of_a_frame(self):
        frame = "box(4,4,2) | cut(box(2,2,4))"
        # Four triangular prisms fill the inside corners or trim the outside ones.
        for edges, volume in [("concave", 24.16), ("vertical", 23.84)]:
            self.check_solid(f"{frame} | bevel({edges},0.2,segs=1)", (2, 2, 1), volume, genus=1)

    def test_many_successive_rim_planes(self):
        self.check_solid("cyl(2,1,segs=96) | bevel(rim,0.1,segs=3)",
                         (2, 2, 0.5), 12.4953160973)

    def test_three_chamfers_meet_at_a_corner(self):
        self.check_solid("box(1,1,1) | bevel(all,0.15,segs=1)",
                         (0.5, 0.5, 0.5), 0.883)

    def test_corner_of_an_outline_that_is_not_square(self):
        # The cut across the corner starts where two chamfers meet on a face, at the full width from
        # both edges. Sculta has the same volume. Short edges beside the corners used to stop an inset.
        for turn in ("", " | rot(0,90,0)", " | rot(20,30,40)"):
            for then in ("", " | inset(all,0.036)"):
                with self.subTest(turn=turn, then=then):
                    run = subprocess.run(
                        [BOB, "eval", "--full", "-"], text=True, capture_output=True,
                        input=f"piece = extrude2d([(0,0),(4,0),(4,3),(0,2)],0,1){turn} | bevel(all,0.1){then}\n",
                    )
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    part = json.loads(run.stdout)["parts"]["piece"]
                    self.assertTrue(part["watertight"])
                    self.assertAlmostEqual(part["volume"], 9.8544020773, places=8)

    def test_clip_only_the_top_rim(self):
        self.check_solid("cyl(1,2,segs=40) | bevel(top_rim,0.8,segs=4)",
                         (1, 1, 1), 5.4924974183)

    def test_all_edges_on_the_rims(self):
        # On a smooth prism all sharp edges are its rims: all takes the full width on the
        # wall and the cap, as rim does. 1.0.3 gave these volumes too.
        for shape, op, volume in [
            ("cyl(0.75,1.5)", "bevel(%s,0.2)", 2.4622905),
            ("cyl(0.75,1.5)", "fillet(%s,0.2)", 2.5508845),
            ("cyl(0.75,1.5,segs=128)", "bevel(%s,0.2)", 2.4779),
            ("cyl(1,1) | scale(2,1,1)", "bevel(%s,0.1)", 6.1483),
            ("polygon(24,1,1)", "bevel(%s,0.1)", 3.0453),
            ("revolve([(0,0),(1,0),(1,1),(.98,1.3),(.9,1.6),(.7,1.8),(.4,1.95),(0,2)])", "bevel(%s,0.3)", 5.1684),
        ]:
            with self.subTest(shape=shape, op=op):
                run = subprocess.run(
                    [BOB, "eval", "--full", "-"], text=True, capture_output=True, check=True,
                    input="".join(f"{n} = {shape} | {op % s}\n" for n, s in [("a", "all"), ("r", "rim")]),
                )
                parts = json.loads(run.stdout)["parts"]
                self.assertTrue(parts["a"]["watertight"])
                self.assertAlmostEqual(parts["a"]["volume"], volume, places=3)
                self.assertAlmostEqual(parts["a"]["volume"], parts["r"]["volume"], places=9)

    def test_a_cylinder_that_lies_or_leans(self):
        # Whichever way it is turned, all and convex cut it like the rims of the upright one.
        for op in ("bevel(%s,0.2)", "fillet(%s,0.2)", "bevel(%s,0.9)"):
            shapes = ["cyl(0.75,1.5) | " + op % "rim"]
            shapes += ["cyl(0.75,1.5%s) | %s%s" % (axis, turn, op % s) for s in ("all", "convex")
                       for axis, turn in (("", ""), (",axis=x", ""), (",axis=y", ""), ("", "rot(30,0,20) | "))]
            run = subprocess.run([BOB, "eval", "--full", "-"], text=True, capture_output=True, check=True,
                                 input="".join(f"p{i} = {s}\n" for i, s in enumerate(shapes)))
            parts = json.loads(run.stdout)["parts"]
            for i, s in enumerate(shapes):
                with self.subTest(shape=s):
                    p = parts[f"p{i}"]
                    self.assertTrue(p["watertight"])
                    self.assertAlmostEqual(p["volume"], parts["p0"]["volume"], places=6)

    def test_no_width_changes_nothing(self):
        for op, edges, shape in [("bevel", "all", "box(1,1,1)"), ("fillet", "rim", "cyl(1,1)"),
                                 ("bevel", "all", "cyl(1,1)"), ("fillet", "vertical", "box(1,1,1)")]:
            with self.subTest(op=op, shape=shape):
                run = subprocess.run([BOB, "eval", "--full", "-"], text=True, capture_output=True, check=True,
                                     input=f"a = {shape}\nb = {shape} | {op}({edges}, 0)\n")
                parts = json.loads(run.stdout)["parts"]
                self.assertEqual(parts["a"], parts["b"])
                for w in ("-0.1", "1e999", "-1e999"):
                    run = subprocess.run([BOB, "eval", "-"], text=True, capture_output=True,
                                         input=f"b = {shape} | {op}({edges}, {w})\n")
                    self.assertEqual(run.returncode, 1, run.stdout)
                    self.assertIn("error: line 1 ", run.stderr)


if __name__ == "__main__":
    unittest.main()
