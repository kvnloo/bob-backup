"""Pictures of target/bob-gpu against those of its own --cpu. Without a card, after `build.py --standin`:
BOB_GPU_LIB=target/libstandin.so python3 tools/gpu/test_gpu.py"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "bench"))
from test_fur import unpack  # noqa: E402
import build  # noqa: E402

BOB = Path(os.environ.get("BOB", HERE.parents[1] / "target/bob-gpu")).resolve()
if "BOB_GPU_LIB" in os.environ:  # the pictures are made in another folder
    os.environ["BOB_GPU_LIB"] = str(Path(os.environ["BOB_GPU_LIB"]).resolve())


class Gpu(unittest.TestCase):
    def match(self, script, least, size="96x54", spp="16", alpha=False):
        """Both pictures of a script, which may use the files in scenes/, are alike to `least` dB."""
        got = []
        with TemporaryDirectory() as d:
            (Path(d) / "waves.hdr").write_bytes(build.waves())
            script = script.replace("waves.hdr", f"{d}/waves.hdr")
            for how in ("--gpu", "--cpu"):
                path = Path(d, how + ".png")
                r = subprocess.run([BOB, "eval", "-", "-q", how, "--size", size, "--spp", spp, "--render", path],
                                   input=script, text=True, capture_output=True, cwd=HERE / "scenes")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("on the CPU", r.stderr)
                got.append(unpack(path.read_bytes(), alpha))
                self.assertEqual(len(got[-1]), math.prod(map(int, size.split("x"))))
                self.assertEqual(len(got[-1][0]), 4 if alpha else 3)
        off = [(x - y) ** 2 for a, b in zip(*got) for x, y in zip(a, b)]
        self.assertGreater(10 * math.log10(65025 * len(off) / max(sum(off), 1)), least)

    def test_denoiser_repeats_the_edge_columns(self):
        self.match('p = sphere(1) | mat("clay")\ncamera((0,-3,1),(0,0,0),fov=36)\n'
                   'render(denoise=true,bloom=0,bounces=1)\n', 56, size="12x9", spp="4")

    def test_shutter_variance_tracks_coverage(self):
        self.match('p = sphere(1,at=(10*t,0,0)) | mat("clay")\ncamera((0,-3,1),(0,0,0),fov=36)\n'
                   'render(transparent=true,shutter=1,fps=10,denoise=true,bloom=0,bounces=2)\n', 50, size="19x12")

    def test_shutter_caps_light_before_dividing_by_coverage(self):
        self.match('p = box(2) | mat(emissive=(1,0,0), emission=2e15)\ncamera((0,-4,0),(0,0,0),fov=45)\n'
                   'render(transparent=true,shutter=1,fps=10,denoise=false,ground=false,exposure=-52,bounces=0)\n',
                   40, size="16x12", spp="4")

    def test_bright_panel_variance(self):
        # The dim strip is filtered using the variance of the moving panel beside it.
        scene = """early = t < 0.05
a = box(12,1,14,at=(-6.5 if early else -6,0.5,0)) | mat(emissive=(1,0,0), emission=%s)
%s
b = box(1,1,6,at=(0.5,0.5,3)) | mat(emissive=(0,1,0), emission=0.1)
c = box(1,1,6,at=(0.5,0.5,-3)) | mat(emissive=(0,1,0), emission=0.01)
world(color=(0,0,0))
camera((0,-6,0),(0,0,0),fov=90)
render(denoise=true,bloom=0,ground=false,exposure=0,shutter=1,fps=10,bounces=0)
"""
        self.match(scene % ("1 if early else 10000", ""), 40, size="16x12", spp="4")
        behind = 'd = box(12,1,14,at=(-6,0.6,0)) | mat(emissive=(1,0,0), emission=10001)'
        self.match(scene % ("10000", behind), 40, size="16x12", spp="4")
        self.match(scene % ("2e19", behind), 40, size="16x12", spp="4")
        self.match(scene.replace("shutter=1", "shutter=0") % ("10000", behind), 40, size="16x12", spp="4")

    def test_pictures_by_uvs_under_an_hdri_sky(self):
        # With pictures on by UVs, every picture has its smaller copies behind it, that of the sky too.
        text = (HERE / "scenes/flag.pipe").read_text()
        self.assertIn("world(physical=1, sun=(-0.5,-0.6,0.6))", text)
        self.match(text.replace("world(physical=1, sun=(-0.5,-0.6,0.6))", 'world(hdri="sky24.hdr")'), 40)

    def test_many_lights_and_glowing_triangles(self):
        lamps = "".join(f'light("point", at=({math.cos(i):.3f},{math.sin(i):.3f},1.5), power=2, size=0.05)\n' for i in range(100))
        self.match('ball = sphere(0.3, at=(0,0,0.3)) | mat("clay")\nlamp = sphere(0.1, segs=64, rings=64, at=(0,-0.5,0.9)) | mat(emissive="#ffd9a0", emission=8)\n'
                   + lamps + "camera((0,-3,1.5), (0,0,0.4), fov=36)\n", 40)

    def test_a_photo_finds_its_focus_without_measuring_the_light(self):
        for how in ("exposure=0.5", "shutter=0.5, fps=10", 'tonemap="none"', 'tonemap="none", studio=true', "transparent=true, exposure=1"):
            with self.subTest(how):
                self.match('box(1) | mat("clay")\nq = sphere(0.4, at=(1.2,0,0.4)) | mat("gold")\n'
                           f"camera((3,-4,2), (0,0,0.3), fov=36)\nphoto({how})\n", 34)

    def test_distant_parts_keep_their_shape_relative_to_the_camera(self):
        self.match('p = box(1, at=(67108864,67108864,0)) | mat(emissive=(1,0.2,0), emission=1)\n'
                   'camera((67108864,67108860,2),(67108864,67108864,0),fov=32)\n'
                   'world(color=(0,0,0))\nrender(ground=false,denoise=false,bloom=0,bounces=0)\n', 40)

    def test_precision_loss_during_motion_blur_replays_only_that_frame(self):
        # The second mesh fits only after the abandoned shutter sum is released.
        script = """x = 67108864
p = box(1, at=(x,x,0)) | mat(emissive=(t*4,0.2,0), emission=1)
n = 42 if t > 0.1 else 6
q = sphere(1, segs=n, rings=n, at=(0,0,0) if t > 0.05 and t < 0.1 else (x+5,x,0))
camera((x,x-4,2),(x,x,0),fov=32)
world(color=(0,0,0))
render(size=(86,86) if t < 0.1 else (16,12),shutter=1,fps=10,ground=false,denoise=false,bloom=0,bounces=0)
"""
        with TemporaryDirectory() as d:
            for mode in ("cpu", "gpu"):
                r = subprocess.run([BOB, "render", "--" + mode, "--frames", "2", "--spp", "4",
                                    "--out", f"{d}/{mode}.png", "-"], input=script, text=True, capture_output=True,
                                   env={**os.environ, "BOB_STANDIN_MB": "1"})
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("backend=gpu", r.stdout)
            self.assertIn("spp=4", r.stdout)
            self.assertEqual(unpack(Path(d, "gpu_0000.png").read_bytes()), unpack(Path(d, "cpu_0000.png").read_bytes()))

    def test_snow_preserves_hdr_and_half_byte_coverage(self):
        self.match('p = box(2)\nsnow(0.01, size=4, drift=0, fog=0)\n'
                   'camera((0,-4,0),(0,0,0),fov=45)\nworld(color=(1,1,1),strength=2e19)\n'
                   'render(transparent=true,ground=false,denoise=false,exposure=-58,bounces=1,clamp=0)\n',
                   67, size="16x12", spp="10", alpha=True)

    def test_a_part_too_thin_for_single_precision(self):
        # Turned by a hair, a flat plate is thicker than none, but not in the card's numbers.
        self.match('ground = box(30,30,0.1,at=(100,103,-0.05)) | mat("concrete")\n'
                   'plate = box(1.2,1e-9,0.5) | rot(0,0,0.0001) | move(99.4,100,0.5) | mat("steel")\n'
                   'sheet = box(1,1e-6,1) | rot(0,0,0.0001) | move(100.8,100.6,0.5) | mat("red_plastic")\n'
                   "camera((100,96,1.4), (100,100,0.5), fov=36)\n", 34)

    @unittest.skipUnless("BOB_GPU_LIB" in os.environ, "requires the stand-in's memory limit")
    def test_image_buffers_fit_without_denoising(self):
        for size, spp, scene in (("112x112", "1", "p = box(1)"), ("88x88", "4", "p = box(1)"),
                                 ("112x112", "1", "fog(0.02)"), ("112x112", "1", "p = box(1)\nrender(transparent=true)")):
            with self.subTest(size=size, scene=scene):
                r = subprocess.run([BOB, "eval", "-", "-q", "--gpu", "--size", size, "--spp", spp, "--render", os.devnull],
                                   text=True, capture_output=True, input=f"{scene}\nrender(ground=false, denoise=false, bloom=1, shutter=1)\n",
                                   env={**os.environ, "BOB_STANDIN_MB": "1"})
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_card_without_room_says_so(self):
        if "BOB_GPU_LIB" not in os.environ:
            self.skipTest("only the stand-in has as little memory as it is told")
        r = subprocess.run([BOB, "eval", "-", "-q", "--gpu", "--size", "960x540", "--spp", "1", "--render", os.devnull], text=True, capture_output=True,
                           input="p = box(1)\n", env={**os.environ, "BOB_STANDIN_MB": "20"})
        self.assertNotEqual(r.returncode, 0)
        self.assertRegex(r.stdout + r.stderr, r"no room for the samples, 33\.2 MB: 2\d of its 21 MB are free \(error 2")

    def test_what_happens_when_the_card_fails(self):
        if "BOB_GPU_LIB" not in os.environ:
            self.skipTest("only the stand-in fails when it is told to")
        for wrong, word in (("BOB_STANDIN_FAIL", "702"), ("BOB_STANDIN_MB", "0")):
            with self.subTest(wrong), TemporaryDirectory() as d:
                run = lambda name, *how, **env: subprocess.run([BOB, "eval", "-", "-q", *how, "--size", "96x54", "--spp", "2", "--render", f"{d}/{name}.png"],
                                                               text=True, capture_output=True, input='p = box(1) | mat("glass")\nrender(shutter=0.5, fps=10)\n',
                                                               env={**os.environ, **env})
                asked = run("a", "--gpu", **{wrong: word})
                self.assertNotEqual(asked.returncode, 0)
                self.assertIn("--cpu", asked.stdout + asked.stderr)
                free = run("b", **{wrong: word})
                self.assertEqual(free.returncode, 0, free.stdout + free.stderr)
                self.assertEqual(free.stderr.count("note: rendering on the CPU, because the GPU did not"), 1)
                run("c", "--cpu")
                self.assertEqual(Path(d, "b.png").read_bytes(), Path(d, "c.png").read_bytes())

    def test_kinds_of_amd_cards_that_share_their_code(self):
        if not shutil.which(build.clang()[0]):
            self.skipTest("no clang")
        with TemporaryDirectory() as d:
            for kinds in build.AMD:
                (first, _), (last, number) = list(kinds.items())[0], [k for k in kinds.items() if k[0] not in ("gfx1152", "gfx1153")][-1]
                if first == last:
                    continue
                made = []
                for i, kind in enumerate((first, last)):
                    build.amd(kind, Path(d) / f"{i}.o")
                    made.append(bytearray((Path(d) / f"{i}.o").read_bytes()))
                self.assertEqual(made[0].count(first.encode()), 1)
                made[0][48] = number
                self.assertEqual(made[0].replace(first.encode(), last.encode()), made[1], last)

    def test_the_driver_gets_the_code_as_compiled(self):
        # For every kind of AMD card and every set of kernels, byte for byte, also where the program has only a difference.
        if "BOB_GPU_LIB" not in os.environ or not shutil.which(build.clang()[0]):
            self.skipTest("needs the stand-in and clang")
        scripts = {"kernels": "p = box(1)\n", "fur": "p = sphere(1) | fur(length=0.1, density=0.1)\n", "air": "p = box(1)\nrain(1)\n"}
        with TemporaryDirectory() as d, ThreadPoolExecutor(os.cpu_count()) as pool:
            made = {(s, first): pool.submit(build.amd, first, Path(d) / f"{s}.{first}", *flags)
                    for s, flags in build.SETS.items() for first in map(next, map(iter, build.AMD))}
            for (s, first), wait in made.items():
                wait.result()
                want = (Path(d) / f"{s}.{first}").read_bytes()
                for kind, number in next(k for k in build.AMD if first in k).items():
                    with self.subTest(set=s, kind=kind):
                        r = subprocess.run([BOB, "eval", "-", "-q", "--gpu", "--size", "8x8", "--spp", "1", "--render", f"{d}/a.png"], text=True, capture_output=True,
                                           input=scripts[s], env={**os.environ, "BOB_GPU_API": "hip", "BOB_STANDIN_KIND": kind, "BOB_STANDIN_SAVE": d})
                        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                        got = Path(d) / s
                        named = bytearray(want.replace(b"amdhsa--" + first.encode(), b"amdhsa--" + kind.encode()))
                        named[48] = number
                        self.assertEqual(hashlib.sha256(got.read_bytes()).digest(), hashlib.sha256(named).digest())
                        got.unlink()

    def test_batch_keeps_the_first_owner_of_a_frame(self):
        with TemporaryDirectory() as d:
            for name, frames in [("cup", 2), ("cup_0001", 1), ("tail", 1)]:
                (Path(d) / f"{name}.pipe").write_text(f"render(frames={frames})\np=box(1)\n")
            for first, second in [("cup", "cup_0001"), ("cup_0001", "cup")]:
                r = subprocess.run([BOB, "eval", f"{first}.pipe", f"{second}.pipe", "tail.pipe",
                                    "--out-dir", ".", "--ext", "png", "--gpu", "--size", "16x16", "--spp", "1"],
                                   text=True, capture_output=True, cwd=d)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                rows = list(map(json.loads, r.stdout.splitlines()))
                self.assertEqual([row["ok"] for row in rows], [True, False, True])
                self.assertIn("cup_0001.png", rows[1]["error"])
                self.assertEqual(rows[1]["script"], f"{second}.pipe")

    def test_batch_keeps_a_script_named_like_an_option_value(self):
        with TemporaryDirectory() as d:
            names = ["png", "cup.pipe", "tail.pipe"]
            for name in names:
                (Path(d) / name).write_text("p=box(1)\n")
            r = subprocess.run([BOB, "eval", "--gpu", "--out-dir", ".", "--ext", "png", *names,
                                "--size", "16x16", "--spp", "1"], text=True, capture_output=True, cwd=d)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertCountEqual([json.loads(line)["script"] for line in r.stdout.splitlines()], names)
            self.assertTrue((Path(d) / "png.png").is_file())

    def test_batch_keeps_the_first_owner_of_a_compound_extension(self):
        with TemporaryDirectory() as d:
            for name in ("cup.pipe", "cup.alt.pipe", "tail.pipe"):
                (Path(d) / name).write_text("p=box(1)\n")
            r = subprocess.run([BOB, "eval", "cup.pipe", "cup.alt.pipe", "tail.pipe", "--gpu",
                                "--out-dir", ".", "--ext", "png", "--ext", "glb", "--ext", "alt.glb",
                                "--size", "16x16", "--spp", "1"], text=True, capture_output=True, cwd=d)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            rows = list(map(json.loads, r.stdout.splitlines()))
            self.assertEqual([row["ok"] for row in rows], [True, False, True])
            self.assertIn("cup.alt.glb", rows[1]["error"])
            self.assertFalse((Path(d) / "cup.alt.png").exists())

    def test_a_batch_is_shared_by_two_processes(self):
        with TemporaryDirectory() as d:
            names = [f"s{i}.pipe" for i in range(3)]
            for i, name in enumerate(names):
                (Path(d) / name).write_text(f"p = box(1,1,{i + 1})\n")
            run = lambda *a: subprocess.run([BOB, "eval", *a, "--gpu", "--size", "48x27", "--spp", "4"], text=True, capture_output=True, cwd=d)
            r = run(*names, "none.pipe", "--out-dir", ".", "--ext", "png")
            self.assertEqual([p.name for p in Path(d).glob("*.png")].__len__(), 3)
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(r.stdout.count('"ok":true'), 3, r.stdout + r.stderr)
            self.assertEqual((r.stdout + r.stderr).count('"ok":false'), 1)
            for i, name in enumerate(names):
                self.assertEqual(run(name, "--render", "one.png").returncode, 0)
                self.assertEqual((Path(d) / f"s{i}.png").read_bytes(), (Path(d) / "one.png").read_bytes())


if __name__ == "__main__":
    unittest.main()
