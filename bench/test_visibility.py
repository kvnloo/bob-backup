"""Opt-in visible pixel counts and screen bounds for named parts."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")

PANEL = """
panel = box(2,0.2,2)
button = box(.3,.2,.3) | move(0,{y},0)
camera((0,-5,0),(0,0,0),fov=40{ortho})
render(size=(128,128),ground=false,spp=1)
"""


class Visibility(unittest.TestCase):
    def run_bob(self, source, *flags):
        return subprocess.run([BOB, "eval", "--json", *flags, "-"], input=source,
                              text=True, capture_output=True, timeout=10)

    def visibility(self, source, *flags):
        result = self.run_bob(source, "--visibility", *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)
        self.assertTrue(doc["ok"])
        return doc["visibility"]

    def assert_bounds(self, bounds, width, height):
        left, top, right, bottom = bounds
        self.assertTrue(0 <= left < right <= width, bounds)
        self.assertTrue(0 <= top < bottom <= height, bounds)

    def panel(self, y=1, ortho=False):
        return PANEL.format(y=y, ortho=",ortho=true" if ortho else "")

    def test_repro_button_behind_panel_is_hidden(self):
        vis = self.visibility(self.panel())
        self.assertEqual((vis["width"], vis["height"]), (128, 128))
        self.assertEqual(list(vis["parts"]), ["panel", "button"])
        panel = vis["parts"]["panel"]
        self.assertGreater(panel["visible_pixels"], 0)
        self.assert_bounds(panel["visible_bbox_px"], 128, 128)
        self.assertEqual(vis["parts"]["button"],
                         {"visible_pixels": 0, "visible_bbox_px": None})

    def test_button_in_front_is_visible(self):
        for ortho in (False, True):
            with self.subTest(ortho=ortho):
                vis = self.visibility(self.panel(y=-1, ortho=ortho))
                button = vis["parts"]["button"]
                self.assertGreater(button["visible_pixels"], 0)
                self.assert_bounds(button["visible_bbox_px"], 128, 128)
                self.assertGreater(vis["parts"]["panel"]["visible_pixels"], 0)

    def test_button_outside_frame_has_no_bounds(self):
        vis = self.visibility(self.panel(y=1).replace("move(0,1,0)", "move(5,1,0)"))
        self.assertEqual(vis["parts"]["button"],
                         {"visible_pixels": 0, "visible_bbox_px": None})

    def test_seed_spp_and_lighting_do_not_change_result(self):
        base = self.panel(y=-1)
        changed = base.replace(
            "render(size=(128,128),ground=false,spp=1)",
            'light("point",at=(0,-3,3),power=100)\n'
            "render(size=(128,128),ground=false,spp=9,seed=777)")
        self.assertEqual(self.visibility(base), self.visibility(changed))

    def test_parts_sharing_a_material_count_separately(self):
        vis = self.visibility("""
a = box(1,1,1) | mat("steel")
b = box(1,1,1, at=(2,0,0)) | mat("steel")
camera((0,-8,0),(1,0,0),fov=40)
render(size=(80,60),ground=false,spp=1)
""")
        self.assertGreater(vis["parts"]["a"]["visible_pixels"], 0)
        self.assertGreater(vis["parts"]["b"]["visible_pixels"], 0)
        self.assertNotEqual(vis["parts"]["a"]["visible_bbox_px"],
                            vis["parts"]["b"]["visible_bbox_px"])

    def test_joined_mesh_counts_as_one_part(self):
        vis = self.visibility("""
p1 = box(1,1,1)
p2 = box(1,1,1, at=(1.2,0,0))
j = join(p1, [p2])
camera((0.5,-6,0),(0.5,0,0),fov=40)
render(size=(64,64),ground=false,spp=1)
""")
        self.assertGreater(vis["parts"]["j"]["visible_pixels"], 0)
        self.assertEqual(vis["parts"]["p1"]["visible_pixels"], 0)
        self.assertEqual(vis["parts"]["p2"]["visible_pixels"], 0)

    def test_glass_counts_as_a_surface(self):
        vis = self.visibility("""
g = box(1,0.1,1) | mat("glass", transmission=1, alpha=0.2)
b = box(.4,.4,.4) | move(0,1,0)
camera((0,-5,0),(0,0,0),fov=40)
render(size=(64,64),ground=false,spp=1)
""")
        self.assertGreater(vis["parts"]["g"]["visible_pixels"], 0)
        self.assertEqual(vis["parts"]["b"]["visible_pixels"], 0)

    def test_scene_includes_helpers_and_reports_frame_zero(self):
        src = """
p = box(6) | move(0 if frame == 0 and frames == 2 and fps == 10 else 10,0,0)
q = p | move(10,0,0)
light("point",at=(0,-3,3),power=100) if t == 0 else 0
camera((0,-10,0),(0,0,0),fov=10)
render(size=(8,8),spp=1,ground=false,frames=2,fps=10)
"""
        self.assertEqual(self.visibility(src)["parts"]["p"]["visible_pixels"], 0)
        visible = self.visibility(src, "--scene")
        self.assertEqual(visible["parts"]["p"]["visible_pixels"], 64)
        with TemporaryDirectory() as d:
            result = self.run_bob(src, "--scene", "--visibility", "--render", Path(d) / "f.png")
        doc = json.loads(result.stdout)
        self.assertEqual(doc["lights"], 1)
        self.assertEqual(doc["visibility"], visible)

    def test_visibility_uses_film_bounds(self):
        film = "render(size=(32,32),frames=2,ground=false)\n"
        moving = self.visibility(film + "p = box(1) | move(10*frame,0,0)\n")
        both = self.visibility(film + "p = box(1)\nq = box(1) | move(10,0,0)\n")
        self.assertEqual(moving["parts"]["p"], both["parts"]["p"])

    def test_ground_contact_depends_on_which_face_the_ray_hits(self):
        for z, pixels in ((100, 64), (-100, 64), (0.000004, 0)):
            vis = self.visibility(f"""
p = box(6,6,8e-6,z0=0)
camera((0,0,{z}),(0,0,0),fov=1)
render(size=(8,8),ground=true)
""")
            self.assertEqual(vis["parts"]["p"]["visible_pixels"], pixels, z)

    def test_ground_can_occlude_but_is_not_a_part(self):
        vis = self.visibility("""
p = sphere(0.5) | move(0,0,2)
camera((0,-5,-2),(0,0,2),fov=40)
render(size=(64,64),ground=true,spp=1)
""")
        self.assertEqual(list(vis["parts"]), ["p"])
        self.assertEqual(vis["parts"]["p"]["visible_pixels"], 0)
        self.assertIsNone(vis["parts"]["p"]["visible_bbox_px"])

    def test_visibility_alone_obeys_the_render_size_limit(self):
        for size in ("1,4194305", "4194305,1"):
            result = self.run_bob(f"render(size=({size}))\n", "--visibility")
            self.assertIn("size is at most", json.loads(result.stdout)["error"])

    def test_size_option_and_normal_output_unchanged(self):
        vis = self.visibility(self.panel(), "--size", "64x48")
        self.assertEqual((vis["width"], vis["height"]), (64, 48))
        self.assert_bounds(vis["parts"]["panel"]["visible_bbox_px"], 64, 48)
        plain = self.run_bob(self.panel())
        self.assertEqual(plain.returncode, 0)
        self.assertNotIn("visibility", json.loads(plain.stdout))
        text = subprocess.run([BOB, "eval", "--visibility", "-"], input=self.panel(),
                              text=True, capture_output=True, timeout=10)
        self.assertEqual(text.returncode, 0)
        self.assertTrue(text.stdout.startswith("OK "))


if __name__ == "__main__":
    unittest.main()
