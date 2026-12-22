#!/usr/bin/env python3
"""Pictures on OBJ parts by their own UVs: rendering, operations, skeletons and GLB, with synthetic
geometry and tiles.

Set BOB_RENDER_LOCK=/path/to/lock on POSIX if multiple test processes must serialize renders.
Run with: BOB=/path/to/bob python3 bench/test_obj_uv.py
"""

import contextlib
try:
    import fcntl
except ImportError:  # Windows native Python has no fcntl; serialization lock is POSIX-only.
    fcntl = None
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin/bob")).resolve()
LOCK_ENV = os.environ.get("BOB_RENDER_LOCK", "").strip()
WIDTH, HEIGHT = 48, 48


@contextlib.contextmanager
def render_lock():
    """Optionally serialize renders when BOB_RENDER_LOCK is explicitly set on POSIX."""
    if fcntl is None or not LOCK_ENV:
        yield
        return
    lock_path = Path(LOCK_ENV)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def write_hdr_grid(path, w, h, rgb_fn):
    """Write a Radiance 32-bit RLE RGBE file (-Y h +X w) with exponent 128 (byte / 256)."""
    data = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
    for y in range(h):
        data.extend((2, 2, (w >> 8) & 0xFF, w & 0xFF))
        row = [(*rgb_fn(x, y), 128) for x in range(w)]
        for ch in range(4):
            # Literal run packets of up to 128 bytes.
            i = 0
            while i < w:
                chunk = row[i:i + 128]
                data.append(len(chunk))
                for px in chunk:
                    data.append(px[ch])
                i += len(chunk)
    path.write_bytes(data)


def write_quadrant_hdr(path, w=8, h=8):
    """Top-left red, top-right green, bottom-left blue, bottom-right yellow (linear RGB)."""
    def rgb(x, y):
        top = y < h // 2
        left = x < w // 2
        if top and left:
            return (200, 16, 16)
        if top and not left:
            return (16, 200, 16)
        if not top and left:
            return (16, 16, 200)
        return (200, 200, 16)
    write_hdr_grid(path, w, h, rgb)


def write_split_hdr(path, w=8, h=4):
    """Non-square image: left half pure red, right half pure blue."""
    write_hdr_grid(path, w, h, lambda x, y: (220, 12, 12) if x < w // 2 else (12, 12, 220))


def write_rough_split_hdr(path, w=8, h=4):
    """Left half rough (0.875), right half glossy (0.0625)."""
    write_hdr_grid(path, w, h, lambda x, y: (224, 224, 224) if x < w // 2 else (16, 16, 16))


def read_y4m_y_rgb(data, width, height):
    """Decode YUV4MPEG2 C420jpeg frame into an approximate list of (Y, Cb, Cr) per pixel."""
    header, marker, pixels = data.split(b"\n", 2)
    assert header.startswith(f"YUV4MPEG2 W{width} H{height} ".encode()), header
    assert marker == b"FRAME", marker
    ysize = width * height
    uvsize = (width // 2) * (height // 2)
    assert len(pixels) == ysize + 2 * uvsize, len(pixels)
    y = pixels[:ysize]
    cb = pixels[ysize:ysize + uvsize]
    cr = pixels[ysize + uvsize:]
    return y, cb, cr


def sample_region_rgb(y4m_planes, width, height, x0, y0, x1, y1):
    """Average BT.601-ish RGB over a rectangle [x0, x1) x [y0, y1) from 4:2:0 planes."""
    y_p, cb_p, cr_p = y4m_planes
    rs = gs = bs = n = 0.0
    for yy in range(y0, y1):
        for xx in range(x0, x1):
            yv = y_p[yy * width + xx]
            cbi = (yy // 2) * (width // 2) + (xx // 2)
            cbv = cb_p[cbi] - 128.0
            crv = cr_p[cbi] - 128.0
            r = yv + 1.402 * crv
            g = yv - 0.344136 * cbv - 0.714136 * crv
            b = yv + 1.772 * cbv
            rs += max(0.0, min(255.0, r))
            gs += max(0.0, min(255.0, g))
            bs += max(0.0, min(255.0, b))
            n += 1.0
    return (rs / n, gs / n, bs / n)


UNIT_QUAD_OBJ = """\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
"""


class ObjUvTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_quadrant_hdr(self.dir / "quad.hdr", 8, 8)
        write_quadrant_hdr(self.dir / "quad_rect.hdr", 16, 4)
        write_split_hdr(self.dir / "split.hdr", 8, 4)
        write_rough_split_hdr(self.dir / "rough.hdr", 8, 4)
        (self.dir / "quad.obj").write_text(UNIT_QUAD_OBJ, encoding="utf-8")

    def run_bob(self, *args):
        return subprocess.run(
            [str(BOB), *args],
            cwd=self.dir,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def render_y4m(self, pipe_src, name="scene.pipe", width=WIDTH, height=HEIGHT, expect_ok=True):
        script = self.dir / name
        script.write_text(pipe_src, encoding="utf-8")
        frame = self.dir / (Path(name).stem + ".y4m")
        frame.unlink(missing_ok=True)
        with render_lock():
            run = self.run_bob("render", "-q", "--out", frame.name, script.name)
        if not expect_ok:
            self.assertNotEqual(run.returncode, 0, f"expected error but succeeded:\n{pipe_src}")
            self.assertFalse(frame.exists(), "output file should not be written on UV error")
            return run
        self.assertEqual(run.returncode, 0, f"render failed: {run.stderr}\n{pipe_src}")
        return read_y4m_y_rgb(frame.read_bytes(), width, height)

    def quad_scene(self, mat_args, obj_name="quad.obj", extra_ops=""):
        return f"""\
p = load("{obj_name}"){extra_ops} | mat("sample", {mat_args})
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,3.2),(0,0,0),fov=42)
render(size=({WIDTH},{HEIGHT}),spp=8,bounces=1,seed=11,threads=1,denoise=false,ground=false)
"""

    def test_uv_enabled_when_the_shutter_opens(self):
        write_quadrant_hdr(self.dir / "large.hdr", 128, 128)
        scene = self.quad_scene('texture="large.hdr",uv=true') + "render(shutter=1,spp=4)\n"
        self.assertEqual(self.render_y4m(scene), self.render_y4m(scene.replace("uv=true", "uv=t>0")))

    def test_uv_orientation_and_non_square_no_aspect_warp(self):
        # Camera at +Z looking at origin with Z-up: +X is right, +Y is up.
        # OBJ v-up: vt (0,1)=top-left(red), (1,1)=top-right(green), (0,0)=bot-left(blue), (1,0)=bot-right(yellow).
        for tex in ("quad.hdr", "quad_rect.hdr"):
            planes = self.render_y4m(self.quad_scene(f'texture="{tex}",uv=true'))
            tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
            tr = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 12, 36, 20)
            bl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 28, 20, 36)
            br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
            self.assertGreater(tl[0], max(tl[1], tl[2]) + 40, (tex, "tl", tl))
            self.assertGreater(tr[1], max(tr[0], tr[2]) + 40, (tex, "tr", tr))
            self.assertGreater(bl[2], max(bl[0], bl[1]) + 40, (tex, "bl", bl))
            self.assertGreater(min(br[0], br[1]), br[2] + 40, (tex, "br", br))

    def test_ignored_short_faces_leave_valid_uvs_intact(self):
        mat = 'texture="quad.hdr",uv=true'
        expected = self.render_y4m(self.quad_scene(mat))
        for face in ("f 1 2", "f 1/0", "f 1/x 2/1", "f 1/1 2/99 bad"):
            with self.subTest(face=face):
                (self.dir / "short.obj").write_text(UNIT_QUAD_OBJ + face + "\n", encoding="utf-8")
                self.assertEqual(self.render_y4m(self.quad_scene(mat, "short.obj")), expected)

    def test_uvs_are_the_default_and_tscale_boxes(self):
        tri_default = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",tscale=1'))
        tri_explicit = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",uv=false'))
        uv_mapped = self.render_y4m(self.quad_scene('texture="quad_rect.hdr",tscale=1,uv=true'))
        self.assertEqual(tri_default, tri_explicit)
        self.assertEqual(uv_mapped, self.render_y4m(self.quad_scene('texture="quad_rect.hdr"')))
        (self.dir / "bare.obj").write_text("v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nf 1 2 3 4\n", encoding="utf-8")
        self.assertEqual(tri_default, self.render_y4m(self.quad_scene('texture="quad_rect.hdr"', obj_name="bare.obj")))
        diffs = sum(a != b for a, b in zip(tri_default[0], uv_mapped[0]))
        self.assertGreater(diffs, 100)

    def test_uv_seam_survives_weld_and_smooth_normals(self):
        # Two quads share vertices 2 and 3 (x=0). Left quad maps UV [0.6, 0.9] (blue half of split.hdr);
        # right quad maps UV [0.1, 0.4] (red half of split.hdr). Smooth normals must not blur the seam.
        (self.dir / "seam.obj").write_text("""\
v -1 -1 0
v  0 -1 0
v  0  1 0
v -1  1 0
v  1 -1 0
v  1  1 0
vt 0.6 0.0
vt 0.9 0.0
vt 0.9 1.0
vt 0.6 1.0
vt 0.1 0.0
vt 0.4 0.0
vt 0.4 1.0
vt 0.1 1.0
f 1/1 2/2 3/3 4/4
f 2/5 5/6 6/7 3/8
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="seam.obj", extra_ops=" | smooth(180)"))
        left = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 20, 36, 28)
        self.assertGreater(left[2], left[0] + 40, ("seam left should be blue", left))
        self.assertGreater(right[0], right[2] + 40, ("seam right should be red", right))

    def test_negative_vt_indices_and_3_component_vt(self):
        (self.dir / "neg.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.0 0.0 0.5
vt 1.0 0.0 0.5
vt 1.0 1.0 0.5
vt 0.0 1.0 0.5
f 1/-4 2/-3 3/-2 4/-1
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="neg.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

    def test_uv_repeat_wrapping_matches_unit_square(self):
        (self.dir / "wrap.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt  1.0 -1.0
vt  2.0 -1.0
vt  2.0  0.0
vt  1.0  0.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        unit = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="quad.obj"))
        wrapped = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="wrap.obj"))
        tl = sample_region_rgb(wrapped, WIDTH, HEIGHT, 12, 12, 20, 20)
        tr = sample_region_rgb(wrapped, WIDTH, HEIGHT, 28, 12, 36, 20)
        bl = sample_region_rgb(wrapped, WIDTH, HEIGHT, 12, 28, 20, 36)
        br = sample_region_rgb(wrapped, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], max(tl[1], tl[2]) + 40, tl)
        self.assertGreater(tr[1], max(tr[0], tr[2]) + 40, tr)
        self.assertGreater(bl[2], max(bl[0], bl[1]) + 40, bl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)
        # Wrapped coordinates should match unit UV closely (up to fp rounding in floor).
        max_diff = max(abs(a - b) for a, b in zip(unit[0], wrapped[0]))
        self.assertLessEqual(max_diff, 1, max_diff)

    def test_negative_scale_winding_reversal_keeps_corner_uvs(self):
        # scale(-1, 1, 1) flips left/right AND reverses face winding in lockstep.
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', extra_ops=" | scale(-1, 1, 1)"))
        left = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 20, 36, 28)
        # Original: left=red, right=blue. Mirrored across X: left=blue, right=red.
        self.assertGreater(left[2], left[0] + 40, left)
        self.assertGreater(right[0], right[2] + 40, right)

    def test_nonconvex_ear_clip_warped_quad_and_collinear_fan(self):
        # L-shaped non-convex polygon (ear_clip path) using split.hdr.
        (self.dir / "lshape.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  0 0
v  0  0 0
v  0  1 0
v -1  1 0
vt 0.1 0.1
vt 0.9 0.1
vt 0.9 0.5
vt 0.5 0.5
vt 0.5 0.9
vt 0.1 0.9
f 1/1 2/2 3/3 4/4 5/5 6/6
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="lshape.obj"))
        left_top = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        right_bot = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(left_top[0], left_top[2] + 40, left_top)
        self.assertGreater(right_bot[2], right_bot[0] + 40, right_bot)

        # Convex quad with collinear midpoint on bottom edge (centroid fan path).
        (self.dir / "tjunc.obj").write_text("""\
v -1 -1 0
v  0 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0 0
vt 0.5 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4 5/5
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="tjunc.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

        # Warped (non-planar) quad (quad_halves path).
        (self.dir / "warped.obj").write_text("""\
v -1 -1  0.0
v  1 -1  0.3
v  1  1  0.0
v -1  1  0.3
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        planes = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="warped.obj"))
        tl = sample_region_rgb(planes, WIDTH, HEIGHT, 12, 12, 20, 20)
        br = sample_region_rgb(planes, WIDTH, HEIGHT, 28, 28, 36, 36)
        self.assertGreater(tl[0], tl[2] + 40, tl)
        self.assertGreater(min(br[0], br[1]), br[2] + 40, br)

    def test_uv_roughness_map_and_mixed_scene(self):
        src = f"""\
p = load("quad.obj") | move(-0.6, 0, 0) | scale(0.5, 0.9, 1) | mat("metal", color=(0.9,0.9,0.9), metallic=1, rough_tex="rough.hdr", uv=true)
q = box(0.8, 1.4, 0.1, at=(0.8, 0, 0)) | mat("tri", texture="split.hdr", tscale=0.5)
world(color=(0.3,0.3,0.3),strength=0.4)
light("area",at=(0,-1.5,2.5),look=(0,0,0),size=1.2,power=40)
camera((0,-1.2,3.0),(0,0,0),fov=48)
render(size=({WIDTH},{HEIGHT}),spp=8,bounces=2,seed=5,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src)
        # Just check both sides render distinctly from a uniform-roughness control.
        src_flat = src.replace('rough_tex="rough.hdr", uv=true', "roughness=0.875")
        flat = self.render_y4m(src_flat, name="flat.pipe")
        self.assertGreater(sum(a != b for a, b in zip(planes[0], flat[0])), 80)

    def test_errors(self):
        need = "need a part with UVs"
        for obj, mat in (("box(1,1,1)", 'texture="quad.hdr", uv=true'), ("box(1,1,1)", 'normal_tex="quad.hdr"'),
                         ('load("quad.obj")', 'normal_tex="quad.hdr", tscale=1')):
            r = self.render_y4m(f'b = {obj} | mat("m", {mat})\n', expect_ok=False)
            self.assertIn(need, r.stderr)
        r = self.render_y4m('p = load("quad.obj")\nground(texture="quad.hdr", uv=true)\n', expect_ok=False)
        self.assertIn(need, r.stderr)
        png = png_bytes(4, 4, 2, 8, lambda x, y: (9, 9, 9))
        bad = {"empty": b"", "text": b"hello", "cut": png[:-30], "header": png[:20],
               "size": png[:16] + b"\x7f\xff\xff\xff" * 2 + png[24:], "adam7": png[:28] + b"\1" + png[29:],
               "noise": png[:43] + bytes(x ^ 0x5a for x in png[43:])}
        for name, data in bad.items():
            (self.dir / "bad.png").write_bytes(data)
            for arg in ("texture", "normal_tex", "rough_tex"):
                r = self.render_y4m(self.quad_scene(f'{arg}="bad.png"'), expect_ok=False)
                self.assertIn("can't read the picture bad.png: not a whole", r.stderr, name)
        for args in (("render", "--out", "x.png", "-"), ("eval", "--out", "x.glb", "-")):
            r = subprocess.run([str(BOB), *args], cwd=self.dir, capture_output=True, text=True, timeout=60,
                               input='p = load("quad.obj") | mat("m", texture="none.png")\n')
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("can't read the picture none.png: ", r.stderr)

    def test_faces_without_uvs_are_boxed(self):
        # The second quad has no vt, or a number out of range.
        for tail in ("f 2 5 6 3", "f 2/1 5/99 6/3 3/4"):
            (self.dir / "partial.obj").write_text(f"""\
v -1 -1 0
v  0 -1 0
v  0  1 0
v -1  1 0
v  1 -1 0
v  1  1 0
vt 0.6 0
vt 0.9 0
vt 0.9 1
vt 0.6 1
vt nan 0
f 1/1 2/2 3/3 4/4
{tail}
""", encoding="utf-8")
            got = self.render_y4m(self.quad_scene('texture="split.hdr"', obj_name="partial.obj"))
            box = self.render_y4m(self.quad_scene('texture="split.hdr",uv=false', obj_name="partial.obj"))
            left = sample_region_rgb(got, WIDTH, HEIGHT, 8, 20, 22, 28)
            self.assertGreater(left[2], left[0] + 40, left)
            right = [sample_region_rgb(p, WIDTH, HEIGHT, 26, 8, 40, 40) for p in (got, box)]
            for a, b in zip(*right):
                self.assertAlmostEqual(a, b, delta=3)

    def test_same_path_cache_reuse_and_bvh_reordered_grid(self):
        # Same OBJ path loaded three ways in one scene: UV-mapped, triplanar, and yup+UV.
        src = f"""\
a = load("quad.obj") | move(-1.3, 0, 0) | scale(0.55, 0.55, 1) | mat("uv", texture="quad.hdr", uv=true)
b = load("quad.obj") | move(0.0, 0, 0) | scale(0.55, 0.55, 1) | mat("tri", texture="quad.hdr", tscale=0.5)
c = load("quad.obj", yup=true) | move(1.3, 0, 0) | rot(90, 0, 0) | scale(0.55, 0.55, 1) | mat("yupuv", texture="quad.hdr", uv=true)
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,4.5),(0,0,0),fov=48)
render(size=({WIDTH},{HEIGHT}),spp=4,bounces=1,seed=13,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src, name="cache_mix.pipe")
        src_all_tri = src.replace(", uv=true", ", uv=false")
        all_tri = self.render_y4m(src_all_tri, name="cache_tri.pipe")
        self.assertGreater(sum(x != y for x, y in zip(planes[0], all_tri[0])), 80)

        # 4x4 grid of quads (32 triangles) so BVH SAH splits and reorders tris/attrs/uvs together.
        lines = []
        vidx = 1
        tidx = 1
        faces = []
        for gy in range(4):
            for gx in range(4):
                x0 = -1.0 + 0.5 * gx
                y0 = -1.0 + 0.5 * gy
                x1, y1 = x0 + 0.5, y0 + 0.5
                # Checkerboard quadrant selection: even cells map blue-ish [0.1,0.4], odd cells red-ish [0.6,0.9]
                if (gx + gy) % 2 == 0:
                    u0, u1 = 0.6, 0.9
                else:
                    u0, u1 = 0.1, 0.4
                lines += [
                    f"v {x0} {y0} 0",
                    f"v {x1} {y0} 0",
                    f"v {x1} {y1} 0",
                    f"v {x0} {y1} 0",
                    f"vt {u0} 0.1",
                    f"vt {u1} 0.1",
                    f"vt {u1} 0.9",
                    f"vt {u0} 0.9",
                ]
                faces.append(f"f {vidx}/{tidx} {vidx+1}/{tidx+1} {vidx+2}/{tidx+2} {vidx+3}/{tidx+3}")
                vidx += 4
                tidx += 4
        (self.dir / "grid16.obj").write_text("\n".join(lines + faces) + "\n", encoding="utf-8")
        gp = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="grid16.obj"), name="grid16.pipe")
        # Cell (0, 3) top-left -> even? 0+3=3 (odd) -> red. Cell (3, 3) top-right -> 3+3=6 (even) -> blue.
        tl = sample_region_rgb(gp, WIDTH, HEIGHT, 10, 10, 15, 15)
        tr = sample_region_rgb(gp, WIDTH, HEIGHT, 33, 10, 38, 15)
        self.assertGreater(tl[0], tl[2] + 35, ("grid top-left should be red", tl))
        self.assertGreater(tr[2], tr[0] + 35, ("grid top-right should be blue", tr))

    def test_empty_vt_and_inline_comment_preserve_indices(self):
        # Empty `vt` line must keep an invalid slot so later 1-based indices do not shift.
        (self.dir / "empty_vt_shift.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/2 2/3 3/4 4/5
""", encoding="utf-8")
        ref = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="quad.obj"), name="ev_ref.pipe")
        shifted = self.render_y4m(self.quad_scene('texture="quad.hdr",uv=true', obj_name="empty_vt_shift.obj"), name="ev_ok.pipe")
        self.assertEqual(ref, shifted)

        # Inline `#` comment on 1-component `vt u # note` must still parse as (u, 0).
        (self.dir / "vt_comment.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.1 # left u
vt 0.9 # right u
vt 0.9 1.0 # top right
vt 0.1 1.0 # top left
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        cp = self.render_y4m(self.quad_scene('texture="split.hdr",uv=true', obj_name="vt_comment.obj"), name="vt_cmt.pipe")
        left = sample_region_rgb(cp, WIDTH, HEIGHT, 12, 20, 20, 28)
        right = sample_region_rgb(cp, WIDTH, HEIGHT, 28, 20, 36, 28)
        self.assertGreater(left[0], left[2] + 40, left)
        self.assertGreater(right[2], right[0] + 40, right)

    def test_periodic_wrap_border_and_non_square_tiles(self):
        # Note: decode_hdr requires w.min(h) >= 2, so use 2x2 / 4x2 repeating tiles.
        write_hdr_grid(self.dir / "row2.hdr", 2, 2, lambda x, y: (220, 12, 12) if x == 0 else (12, 12, 220))
        write_hdr_grid(self.dir / "col2.hdr", 4, 2, lambda x, y: (220, 12, 12) if y == 0 else (12, 12, 220))
        # Centered on u=0 ([-0.5, 0.5]) so the exact middle must blend red and blue (no clamp cliff).
        (self.dir / "u0.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt -0.5 0.0
vt  0.5 0.0
vt  0.5 1.0
vt -0.5 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        p_u0 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="u0.obj"), name="wrap_u0.pipe")
        mid = sample_region_rgb(p_u0, WIDTH, HEIGHT, WIDTH // 2 - 1, HEIGHT // 2 - 1, WIDTH // 2 + 1, HEIGHT // 2 + 1)
        self.assertGreater(mid[0], 70, mid)
        self.assertGreater(mid[2], 70, mid)
        # Integer boundary u=1.0 must match u=0.0 identically.
        (self.dir / "u1.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.5 0.0
vt 1.5 0.0
vt 1.5 1.0
vt 0.5 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        p_u1 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="u1.obj"), name="wrap_u1.pipe")
        self.assertEqual(p_u0, p_u1)
        # Non-square 4x2 tile must still render cleanly without indexing errors.
        p_c2 = self.render_y4m(self.quad_scene('texture="col2.hdr",uv=true', obj_name="quad.obj"), name="col2.pipe")
        top = sample_region_rgb(p_c2, WIDTH, HEIGHT, 20, 12, 28, 20)
        bot = sample_region_rgb(p_c2, WIDTH, HEIGHT, 20, 28, 28, 36)
        self.assertGreater(top[0], top[2] + 40, top)
        self.assertGreater(bot[2], bot[0] + 40, bot)

        # Roughness map with periodic wrap across u=0 must differ from uniform rough=0.875.
        write_hdr_grid(self.dir / "rrow2.hdr", 2, 2, lambda x, y: (224, 224, 224) if x == 0 else (24, 24, 24))
        rp = self.render_y4m(self.quad_scene('metallic=1,rough_tex="rrow2.hdr",uv=true', obj_name="u0.obj"), name="rwrap_u0.pipe")
        rf = self.render_y4m(self.quad_scene("metallic=1,roughness=0.875", obj_name="u0.obj"), name="rwrap_flat.pipe")
        self.assertGreater(sum(a != b for a, b in zip(rp[0], rf[0])), 60)

        # Constant boundary U=0.0 across a 2x2 red/blue tile matches uniform midpoint (116, 12, 116).
        write_hdr_grid(self.dir / "mid_rb.hdr", 2, 2, lambda x, y: (116, 12, 116))
        (self.dir / "const_u0.obj").write_text("""\
v -1 -1 0
v  1 -1 0
v  1  1 0
v -1  1 0
vt 0.0 0.0
vt 0.0 0.0
vt 0.0 1.0
vt 0.0 1.0
f 1/1 2/2 3/3 4/4
""", encoding="utf-8")
        cu0 = self.render_y4m(self.quad_scene('texture="row2.hdr",uv=true', obj_name="const_u0.obj"), name="cu0.pipe")
        cmid = self.render_y4m(self.quad_scene('texture="mid_rb.hdr",uv=true', obj_name="quad.obj"), name="cmid.pipe")
        self.assertEqual(cu0, cmid)

    def test_join_isolation_and_linear_accumulation_states(self):
        # Cache isolation: reversing and joining copies must leave the cached original untouched.
        src = f"""\
a = load("quad.obj")
b = join([a | scale(-1, 1, 1) | move(-1.2, 0, 0), a | move(1.2, 0, 0)]) | mat("m", texture="split.hdr", uv=true)
c = a | move(0, 0, 0) | scale(0.4, 0.4, 1) | mat("orig", texture="split.hdr", uv=true)
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,5.2),(0,0,0),fov=46)
render(size=({WIDTH},{HEIGHT}),spp=4,bounces=1,seed=17,threads=1,denoise=false,ground=false)
"""
        planes = self.render_y4m(src, name="join_iso.pipe")
        # Left copy (mirrored X): left edge blue, right edge red.
        # Middle copy (original a): left red, right blue.
        # Right copy (normal): left red, right blue.
        left_copy_l = sample_region_rgb(planes, WIDTH, HEIGHT, 5, 22, 8, 26)
        left_copy_r = sample_region_rgb(planes, WIDTH, HEIGHT, 15, 22, 18, 26)
        right_copy_l = sample_region_rgb(planes, WIDTH, HEIGHT, 30, 22, 33, 26)
        right_copy_r = sample_region_rgb(planes, WIDTH, HEIGHT, 40, 22, 43, 26)
        self.assertGreater(left_copy_l[2], left_copy_l[0] + 25, ("mirrored left copy should have blue on left", left_copy_l))
        self.assertGreater(left_copy_r[0], left_copy_r[2] + 25, ("mirrored left copy should have red on right", left_copy_r))
        self.assertGreater(right_copy_l[0], right_copy_l[2] + 25, ("right copy should have red on left", right_copy_l))
        self.assertGreater(right_copy_r[2], right_copy_r[0] + 25, ("right copy should have blue on right", right_copy_r))

    def test_operations_keep_the_picture(self):
        # Each map shows red to the left of x = 0 and blue to the right, before and after.
        (self.dir / "slab.obj").write_text(slab(1), encoding="utf-8")
        (self.dir / "fine.obj").write_text(slab(40), encoding="utf-8")
        for obj in ("slab", "fine"):
            for op in ("", " | cut(cyl(0.3, 3))", " | bevel(top_rim, 0.1)", " | add(box(0.3,0.3,0.9))", " | array(1)",
                       " | cut([box(0.2,0.2,3,at=(0.6,0.6,0)), box(0.2,0.2,3,at=(-0.6,0.6,0))])", " | bisect((1,1,0), 1.2)",
                       " | subsurf(1, crease=30)", " | decimate(0.4)", " | deform(twist, axis=z, angle=0)", " | rot(0,0,90) | rot(0,0,-90)"):
                if (obj, op[3:11]) in (("fine", "subsurf("), ("slab", "decimate")):
                    continue
                with self.subTest(obj=obj, op=op):
                    p = self.render_y4m(self.quad_scene('texture="split.hdr"', f"{obj}.obj", op))
                    for x0, red in ((13, True), (28, False)):
                        c = sample_region_rgb(p, WIDTH, HEIGHT, x0, 14, x0 + 8, 34)
                        self.assertGreater((c[0] - c[2]) * (1 if red else -1), 40, (op, x0, c))
        # Bending by a quarter turn takes the picture along: the end of the bar comes up.
        bent = self.render_y4m(self.quad_scene('texture="split.hdr"', "fine.obj", " | deform(bend, axis=x, angle=60)"))
        self.assertGreater(sample_region_rgb(bent, WIDTH, HEIGHT, 14, 20, 20, 28)[0], 60)

    def test_mirror_and_join_with_a_plain_part(self):
        p = self.render_y4m(f"""\
a = load("quad.obj") | scale(0.4) | move(0.5,0,0)
b = a | mirror(x)
c = join(b, box(0.4, 0.4, 0.1, at=(0,0.8,0))) | mat("m", texture="split.hdr")
world(color=(0.7,0.7,0.7),strength=0.8)
camera((0,0,3.2),(0,0,0),fov=42)
render(size=({WIDTH},{HEIGHT}),spp=8,bounces=1,threads=1,denoise=false,ground=false)
""")
        got = [sample_region_rgb(p, WIDTH, HEIGHT, x, 21, x + 4, 27) for x in (9, 16, 27, 34)]
        self.assertEqual([c[0] > c[2] + 30 for c in got], [False, True, True, False], got)

    def test_bound_part_keeps_its_uvs(self):
        (self.dir / "fine.obj").write_text(slab(16), encoding="utf-8")
        rig = """\
r = skeleton([("a", (-1,0,0), (0,0,0)), ("b", (0,0,0), (1,0,0), "a")])
"""
        flat = self.quad_scene('texture="split.hdr"', "fine.obj")
        rest = rig + self.quad_scene('texture="split.hdr"', "fine.obj", " | bind(r)")
        a, b = self.render_y4m(flat), self.render_y4m(rest)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(a[0], b[0])), 2)
        posed = rig + self.quad_scene('texture="split.hdr"', "fine.obj", ' | bind(pose(r, b=(0,-70,0)))')
        c = self.render_y4m(posed)
        left = sample_region_rgb(c, WIDTH, HEIGHT, 13, 20, 20, 28)
        mid = sample_region_rgb(c, WIDTH, HEIGHT, 26, 20, 28, 28)
        self.assertGreater(left[0], left[2] + 40, left)
        self.assertGreater(mid[2], mid[0] + 20, mid)
        counts = []
        for tail in ("", " | decimate(0.5)"):
            with self.subTest(tail=tail):
                doc, bin_, prim = self.glb(posed.replace("b=(0,-70,0)))", "b=(0,-70,0)))" + tail))
                at = prim["attributes"]
                self.assertEqual({"POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0", "TEXCOORD_0"}, set(at))
                pos, uv = (accessor(doc, bin_, at[k]) for k in ("POSITION", "TEXCOORD_0"))
                # The rest shape is in the file, x from -1 to 1 as u from 0 to 1.
                self.assertEqual(len(pos), len(uv))
                counts.append(len(pos))
                for q, n, t in zip(pos, accessor(doc, bin_, at["NORMAL"]), uv):
                    if n[1] > 0.9:
                        self.assertAlmostEqual(q[0] / 2 + 0.5, t[0], places=4)
                        self.assertAlmostEqual(q[2] / 2 + 0.5, t[1], places=4)
        self.assertLess(counts[1], counts[0])

    def test_png_of_every_kind(self):
        # sRGB 188 is about linear 0.5: colour is decoded, roughness is not.
        def img(x, y):
            return (188, 40, 40) if x < 5 else (40, 40, 188)
        want = None
        for kind, depth in ((2, 8), (6, 8), (2, 16), (6, 16), (3, 8)):
            for level in (0, 1, 9):
                (self.dir / "t.png").write_bytes(png_bytes(9, 7, kind, depth, img, level))
                got = self.render_y4m(self.quad_scene('texture="t.png"'))
                want = want or got
                self.assertEqual(got, want, (kind, depth, level))
        # A noisy picture needs all filters and dynamic codes.
        noise = lambda x, y: tuple((x * x * 7 + y * 31 + k * x * y) % 251 for k in range(3))
        (self.dir / "a.png").write_bytes(png_bytes(64, 48, 2, 8, noise, 9))
        (self.dir / "b.png").write_bytes(png_bytes(64, 48, 2, 8, noise, 0))
        self.assertEqual(self.render_y4m(self.quad_scene('texture="a.png"')), self.render_y4m(self.quad_scene('texture="b.png"')))
        for kind in (0, 4):
            (self.dir / "g.png").write_bytes(png_bytes(8, 8, kind, 8, lambda x, y: (102, 102, 102)))
            self.assertEqual(self.render_y4m(self.quad_scene('color=(1,1,1),rough_tex="g.png",metallic=1')),
                             self.render_y4m(self.quad_scene('color=(1,1,1),roughness=0.4,metallic=1')))

    def test_normal_map(self):
        light = """
light("area",at=(3,0,3),look=(0,0,0),size=1,power=25)
"""
        def shot(rgb, extra="", op=""):
            (self.dir / "n.png").write_bytes(png_bytes(4, 4, 2, 8, lambda x, y: rgb))
            p = self.render_y4m(self.quad_scene(f'color=(1,1,1),normal_tex="n.png"{extra}', extra_ops=op).replace("strength=0.8", "strength=0.05") + light)
            return sample_region_rgb(p, WIDTH, HEIGHT, 16, 16, 32, 32)[1]
        flat = sample_region_rgb(self.render_y4m(self.quad_scene("color=(1,1,1)").replace("strength=0.8", "strength=0.05") + light), WIDTH, HEIGHT, 16, 16, 32, 32)[1]
        right, left = shot((210, 128, 200)), shot((46, 128, 200))
        self.assertAlmostEqual(shot((128, 128, 255)), flat, delta=2)
        self.assertGreater(right, flat + 5)
        self.assertLess(left, flat - 5)
        # Mirrored, u runs the other way, and so does the bump.
        self.assertAlmostEqual(shot((210, 128, 200), op=" | scale(-1,1,1)"), left, delta=2)
        # v is up in the picture (OpenGL): a turn by -90 degrees takes it to the light at +x.
        self.assertAlmostEqual(shot((128, 210, 200), op=" | rot(0,0,-90)"), right, delta=2)
        self.assertGreater(abs(shot((210, 128, 200), ",bump=2") - right), 1)

    def test_far_pictures_do_not_sparkle(self):
        (self.dir / "big.obj").write_text(UNIT_QUAD_OBJ.replace("vt 1", "vt 40"), encoding="utf-8")
        (self.dir / "c.png").write_bytes(png_bytes(64, 64, 0, 8, lambda x, y: (255 * ((x // 2 + y // 2) % 2),) * 3))
        p = self.render_y4m(self.quad_scene('texture="c.png"', "big.obj").replace("spp=8", "spp=1"))
        mid = [v for y in range(12, 36) for v in p[0][y * WIDTH + 12:y * WIDTH + 36]]
        mid.sort()
        self.assertLess(mid[-20] - mid[20], 12)

    def glb(self, src):
        (self.dir / "g.pipe").write_text(src, encoding="utf-8")
        run = self.run_bob("eval", "--json", "--out", "g.glb", "g.pipe")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        d = (self.dir / "g.glb").read_bytes()
        n = struct.unpack_from("<I", d, 12)[0]
        doc = json.loads(d[20:20 + n])
        return doc, d[28 + n:], doc["meshes"][0]["primitives"][0]

    def test_glb_has_uvs_and_pictures(self):
        (self.dir / "c.png").write_bytes(png_bytes(8, 4, 2, 8, lambda x, y: (x * 30, y * 60, 7)))
        (self.dir / "n.png").write_bytes(png_bytes(4, 4, 2, 8, lambda x, y: (128, 128, 255)))
        doc, bin_, prim = self.glb('p = load("quad.obj") | mat("m", color=(1,0.5,1), metallic=1, texture="c.png", rough_tex="rough.hdr", normal_tex="n.png", bump=0.5)\n'
                                   'q = p | mat("m2", roughness=0.3)\n')
        mat = doc["materials"][prim["material"]]
        pbr = mat["pbrMetallicRoughness"]
        self.assertNotIn("extras", mat)
        self.assertEqual((pbr["roughnessFactor"], pbr["metallicFactor"], mat["normalTexture"]["scale"]), (1, 1, 0.5))
        def picture(t):
            im = doc["images"][doc["textures"][t["index"]]["source"]]
            self.assertEqual(im["mimeType"], "image/png")
            v = doc["bufferViews"][im["bufferView"]]
            self.assertEqual(v["byteOffset"] % 4, 0)
            return bin_[v["byteOffset"]:v["byteOffset"] + v["byteLength"]]
        self.assertEqual(read_png(picture(pbr["baseColorTexture"])), (8, 4, [bytes(v for x in range(8) for v in (x * 30, y * 60, 7)) for y in range(4)]))
        self.assertEqual(read_png(picture(mat["normalTexture"])), (4, 4, [bytes((128, 128, 255)) * 4] * 4))
        w, h, rows = read_png(picture(pbr["metallicRoughnessTexture"]))
        self.assertEqual((w, h), (8, 4))
        self.assertEqual(rows[0][:3], bytes((255, 223, 255)))
        self.assertEqual(rows[0][-3:], bytes((255, 16, 255)))
        pos = accessor(doc, bin_, prim["attributes"]["POSITION"])
        uv = accessor(doc, bin_, prim["attributes"]["TEXCOORD_0"])
        # glTF's v runs down: bottom left (-1, -1) is (0, 1).
        self.assertEqual({(q[0], -q[2], *t) for q, t in zip(pos, uv)}, {(-1, -1, 0, 1), (1, -1, 1, 1), (1, 1, 1, 0), (-1, 1, 0, 0)})
        # An .hdr colour map goes in as sRGB.
        doc, bin_, prim = self.glb('p = load("quad.obj") | mat("m", texture="split.hdr")\n')
        v = doc["bufferViews"][doc["images"][0]["bufferView"]]
        self.assertEqual(read_png(bin_[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])[2][0][:3], bytes((239, 61, 61)))

    def test_glb_seam_splits_vertices(self):
        (self.dir / "slab.obj").write_text(slab(1), encoding="utf-8")
        doc, bin_, prim = self.glb('p = load("slab.obj") | smooth(180)\n')
        self.assertNotIn("images", doc)
        plain, _, _ = self.glb('p = load("slab.obj") | smooth(180) | mat("m", uv=false)\n')
        n = [d["accessors"][0]["count"] for d in (doc, plain)]
        self.assertGreater(n[0], n[1])


def png_bytes(w, h, kind, depth, rgb, level=6):
    """A PNG of colour type `kind` that uses every row filter in turn."""
    pal = []
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind]
    bpp = ch * depth // 8
    raw, up = b"", bytes(w * bpp)
    for y in range(h):
        row = []
        for x in range(w):
            c = rgb(x, y)
            if kind == 3:
                if c not in pal:
                    pal.append(c)
                row.append(pal.index(c))
            else:
                row += [*(c if ch > 2 else c[:1]), *([77] if ch % 2 == 0 else [])]
        row = bytes(b for v in row for b in ((v, 99) if depth == 16 else (v,)))
        f, out = y % 5, bytearray()
        for i, v in enumerate(row):
            a = row[i - bpp] if i >= bpp else 0
            b, c = up[i], up[i - bpp] if i >= bpp else 0
            q = a + b - c
            paeth = min((a, b, c), key=lambda z: abs(q - z))
            out.append((v - (0, a, b, (a + b) // 2, paeth)[f]) & 255)
        raw, up = raw + bytes([f]) + out, row
    def chunk(tag, d):
        return struct.pack(">I", len(d)) + tag + d + struct.pack(">I", zlib.crc32(tag + d))
    z = zlib.compress(raw, level)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, 0))
            + (chunk(b"PLTE", bytes(v for c in pal for v in c)) if pal else b"")
            + chunk(b"IDAT", z[:len(z) // 2]) + chunk(b"IDAT", z[len(z) // 2:]) + chunk(b"IEND", b""))


def read_png(d):
    """Rows of an RGB PNG as Bob writes them (filter Sub)."""
    w, h = struct.unpack_from(">II", d, 16)
    i, z = 8, b""
    while i < len(d):
        n = struct.unpack_from(">I", d, i)[0]
        if d[i + 4:i + 8] == b"IDAT":
            z += d[i + 8:i + 8 + n]
        i += n + 12
    raw, rows = zlib.decompress(z), []
    for y in range(h):
        r = bytearray(raw[y * (w * 3 + 1) + 1:(y + 1) * (w * 3 + 1)])
        for x in range(3, len(r)):
            r[x] = (r[x] + r[x - 3]) & 255
        rows.append(bytes(r))
    return w, h, rows


def accessor(doc, bin_, i):
    a = doc["accessors"][i]
    n = {"VEC2": 2, "VEC3": 3}[a["type"]]
    at = doc["bufferViews"][a["bufferView"]]["byteOffset"]
    v = struct.unpack_from(f"<{a['count'] * n}f", bin_, at)
    return [v[k:k + n] for k in range(0, len(v), n)]


def slab(n):
    """A closed slab 2 x 2 x 0.2 with n x n quads on top, u and v across it; the other faces use the
    same picture point for point but turned over, a seam all round the top."""
    out = ["vt 0.25 0.5"]
    for z in (-0.1, 0.1):
        for j in range(n + 1):
            for i in range(n + 1):
                out.append(f"v {2 * i / n - 1} {2 * j / n - 1} {z}")
    for j in range(n + 1):
        for i in range(n + 1):
            out.append(f"vt {i / n} {j / n}")
    v = lambda i, j, k: 1 + i + (n + 1) * (j + (n + 1) * k)
    for j in range(n):
        for i in range(n):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            out.append("f " + " ".join(f"{v(a, b, 1)}/{v(a, b, 0) + 1}" for a, b in q))
            out.append("f " + " ".join(f"{v(a, b, 0)}/1" for a, b in reversed(q)))
    for i in range(n):
        for a, b in (((i, 0), (i + 1, 0)), ((i + 1, n), (i, n)), ((0, i + 1), (0, i)), ((n, i), (n, i + 1))):
            out.append(f"f {v(*a, 0)}/1 {v(*b, 0)}/1 {v(*b, 1)}/1 {v(*a, 1)}/1")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    unittest.main()
