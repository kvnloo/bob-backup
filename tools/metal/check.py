#!/usr/bin/env python3
"""Check the optional Apple Silicon build. Run from the repository root."""
import argparse
import json
import math
import re
import runpy
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

png_read = runpy.run_path("tools/mcp/bob-mcp.py")["png_read"]
SPHERES = Path("examples/material_spheres.pipe")
ISSUE_34 = """
bevelled = box(4,2,0.4) | bevel(vertical,0.3,segs=6)
cutout = box(4,2,0.4) | cut(cyl(0.5,0.6,segs=64))
plate = box(4,2,0.4) | bevel(vertical,0.3,segs=6) | cut(cyl(0.5,0.6,segs=64))
  | cut(cyl(0.25,0.6,segs=48), at=[(1.4,0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(-1.4,-0.5,0)])
"""
# The sun reaches the left half after 64 transparent intersections. The roof blocks the right.
LAYERS = """
base = box(10,10,0.1) | mat("plastic")
layers = [box(4,4,0.01,at=(0,0,2+i*0.03)) for i in range(32)] | mat(alpha=0)
roof = box(2,4,0.1,at=(1,0,5))
world(color=(0,0,0))
sun((0,0,-1), strength=3)
camera((0,-3,1), (0,0,0.05), fov=20)
render(ground=false, denoise=false, bounces=1, bloom=0)
"""


def check(ok, message):
    if not ok:
        raise SystemExit(f"FAIL: {message}")


def rgb(path, size):
    w, h, channels, _, rows = png_read(path.read_bytes())
    pixels = b"".join(rows)
    check(f"{w}x{h}" == size and channels == 3 and len(pixels) == w*h*3, f"invalid image {path}")
    return pixels


def metrics(a, b):
    # Display-referred, 8-bit RGB. PSNR uses the mean squared error over all channels.
    absolute = squared = 0
    for x, y in zip(a, b):
        d = x - y
        absolute += abs(d)
        squared += d*d
    db = 10 * math.log10(255**2 * len(a) / squared) if squared else math.inf
    return absolute / len(a), db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("target/bob-metal"))
    parser.add_argument("--all", action="store_true", help="check benchmark parts and all available examples")
    parser.add_argument("--benchmark", action="store_true", help="also time four scenes at 1080p, 64 spp")
    args = parser.parse_args()
    binary = args.bin.resolve()
    if not binary.is_file():
        parser.error(f"build {binary} first or pass --bin PATH")

    def invoke(verb, *options, script=""):
        cmd = [binary, verb, "--full", *options]
        start = time.perf_counter()
        proc = subprocess.run(cmd, input=script, capture_output=True, text=True,
                              timeout=600 if verb == "render" else 30)
        wall = time.perf_counter() - start
        check(proc.returncode == 0, proc.stderr or proc.stdout or f"{cmd} exited {proc.returncode}")
        return json.loads(proc.stdout), wall

    def render(scene, mode, size, spp, frames=1, use_default=False):
        output = tmp / f"{mode}.png"
        output.unlink(missing_ok=True)
        options = [] if use_default else [f"--{mode}"]
        stats, wall = invoke("render", *options, "--out", output, "--size", size,
                             "--spp", str(spp), "--frames", str(frames), scene)
        backend = "metal" if mode == "gpu" else "cpu"
        fields = stats["render"].split()
        check(f"backend={backend}" in fields and f"spp={spp}" in fields, stats["render"])
        check(frames > 1 or output.is_file(), f"{scene}: no {mode} image")
        return wall

    def compare(scene, size, spp, repeat=False, benchmark=False):
        times = {"cpu": [], "gpu": []}
        # Only in benchmark mode, discard the first pair and alternate the timed order.
        for i in range(4 if benchmark else 1):
            for mode in (("gpu", "cpu") if i % 2 == 0 else ("cpu", "gpu")):
                elapsed = render(scene, mode, size, spp)
                if i:
                    times[mode].append(elapsed)
        gpu = rgb(tmp / "gpu.png", size)
        if repeat:  # Denoising must not depend on uninitialised guide buffers.
            render(scene, "gpu", size, spp, use_default=True)
            check(gpu == rgb(tmp / "gpu.png", size), f"{scene}: Metal repeat differs")
        mae, db = metrics(rgb(tmp / "cpu.png", size), gpu)
        line = f"{scene.stem:24} {size:>9}  MAE {mae:.4g}  PSNR {db:.2f} dB"
        if benchmark:
            cpu, metal = median(times["cpu"]), median(times["gpu"])
            line += f"  CPU {cpu:.3f}s  Metal {metal:.3f}s  CPU/Metal {cpu/metal:.2f}x"
        print(line, flush=True)
        # Allow isolated ray-hit differences from FP32 while bounding broad and localized errors.
        check(mae < 2 and db > 33, f"{scene}: CPU/Metal image mismatch")

    with tempfile.TemporaryDirectory(prefix="bob-metal-") as directory:
        tmp = Path(directory)
        parts = invoke("eval", "-", script=ISSUE_34)[0]["parts"]
        for name, genus in [("bevelled", 0), ("cutout", 1), ("plate", 5)]:
            p = parts[name]
            check(p["watertight"] and p["components"] == 1 and p["genus"] == genus, f"#34 {name}: {p}")
        compare(SPHERES, "480x270", 16, repeat=True)

        def fixture(name, size, spp, source):
            scene = tmp / f"{name}.pipe"
            scene.write_text(source)
            compare(scene, size, spp)

        # One bounce against a black world isolates direct lighting.
        def direct(name, camera, *objects, ground=False, size="32x20", spp=4):
            options = "" if ground else "ground=false,"
            fixture(name, size, spp, "\n".join((
                *objects, "world(color=(0,0,0))", f"camera({camera})",
                f"render(threads=1,{options}bounces=1,bloom=0,denoise=false)",
            )))

        # Isolate single scattering when transmittance rounds to one.
        fixture("thin_fog", "16x12", 1, """
wall = box(4,1,4,at=(0,0.5,0))
world(color=(0,0,0),fog=1e-8,fog_color=(1,0.5,0.1),strength=1e7)
camera((0,-1,0),(0,0,0),fov=45)
render(threads=1,ground=false,bounces=0,bloom=0,denoise=false)
""")

        fixture("height_fog", "20x14", 1, """
marker = box(1,1,1,at=(4,4,0.5))
ground(color=(0.2,0.3,1))
sun((0.2,0.3,-1),angle=0,strength=3)
world(color=(0,0,0),fog=2000,fog_height=0.0001,fog_color=(1,0,0))
camera((0,-0.1,1),(0,0,0),fov=20)
render(threads=1,bounces=1,bloom=0,denoise=false)
""")

        # A striped RGBE map makes lost rotation visible in the sky and its lighting.
        hdr = tmp / "stripes.hdr"
        row = bytes([2, 2, 0, 8, 8] + [255, 0] * 4 + [136, 32, 136, 16, 136, 129])
        hdr.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n" + row * 4)
        fixture("hdr_rotation", "32x20", 4, f"""
ball = sphere(1,segs=16,rings=12) | mat("glass")
ground(color=(0.5,0.5,0.5))
world(hdri="{hdr}",rotation=360000073)
camera((0,-4,1),(0,0,0),fov=50)
render(threads=1,bounces=4,bloom=0,denoise=false)
""")

        # An off-camera part prevents a shared shift for these two tile scales.
        direct("translated_photo", '(1048576,-1,0),(1048576,0,0),fov=20',
            'other = box(1,1,1,at=(0,5,0))',
            f'left = box(1,1,2,at=(1048575.5,0.5,0)) | mat(texture="{hdr}",tscale=0.39)',
            f'right = box(1,1,2,at=(1048576.5,0.5,0)) | mat("steel",bump_tex="{hdr}",rough_tex="{hdr}",tscale=0.27,bump=0.8)',
            'sun((0.3,1,0.2),angle=0,strength=3)',
        )

        fixture("reflected_bump", "24x16", 4, f"""
mirror = box(4,1,4,at=(0,0.5,0)) | mat("chrome",roughness=0.1)
wall = box(6,1,6,at=(0,-3,0)) | mat("steel",bump_tex="{hdr}",texture="{hdr}",tscale=0.1,bump=2)
world(color=(1,1,1))
camera((0,-1,1),(0,0,1),fov=25)
render(threads=1,ground=false,bounces=3,bloom=0,denoise=false)
""")

        # Even a tiny positive lit value gates emission by the checker pattern.
        direct("translated_emitter", '(0,-65538,0),(0,-65536,0),fov=1',
            'wall = box(2,1,2,at=(0,-65535.5,0))',
            'lamp = box(0.03125,0.03125,0.0625,at=(0.0625,-65536.03125,0)) | mat("neon",color=(1,0.5,0.2),shader="checker",scale=60,lit=1e-50,emission=30)',
        )

        # The shadow offset puts the emitter inside the segment only at the rim.
        direct("emitter_endpoint", '(0,-0.5,0),(0,0,0),fov=0.05',
            'wall = box(2,1,2,at=(0,0.5,0))',
            'lamp = box(1,0.1,1,at=(0,-1.0502,0)) | mat("neon",emission=8)',
            size="20x14",
        )

        # Exercise repeated scattering without denoising away differences.
        fixture("rough_glass", "48x32", 4, """
ball = sphere(1, segs=24, rings=16, at=(0,0,1)) | mat("glass", roughness=1)
ground(shader="checker", scale=2)
camera((0,-3,1.3),(0,0,1),fov=40)
render(threads=1,bounces=6,bloom=0,denoise=false)
""")
        fixture("glass_on_ground", "192x120", 16, """
slab = box(4,4,0.5,z0=0) | mat("glass")
ground(color=(0.8,0.3,0.1), shader="checker", scale=2)
world(color=(0.3,0.4,0.7))
sun((0.2,0.1,-1), strength=3)
camera((1,-4,4),(0,0,0),fov=36)
""")
        direct("distant_wall", '(1024,-1024,0),(0,0,0),fov=0.01',
            'wall = box(2,1,2,at=(0,0.5,0))',
            'sun((1,1,0),strength=3)', size="64x32", spp=8,
        )
        # A wide face must receive the blocker's shadow without shadowing itself.
        direct("wide_wall", '(0,-1,0),(0,0,0),fov=20',
            'wall = box(131072,1,131072,at=(0,0.5,0)) | rot(0,0,45,origin=(0,0,0))',
            'shade = box(0.13,0.05,1,at=(0.38,-0.4,0))',
            'sun((-1,1,0),angle=0,strength=3)',
        )
        # A short focus distance loses precision when added to a large camera position.
        fixture("translated_lens", "32x20", 4, """
wall = box(0.5,0.5,0.5,at=(0,-1048575,0)) | mat("neon",color=(1,0,0),emission=2)
world(top=(0,0,1),horizon=(0,0,0),bottom=(0,1,0))
camera((0,-1048576,0),(0,-1048575,0),fov=50,aperture=0.01,focus=0.1)
render(threads=1,ground=false,bounces=1,bloom=0,denoise=false)
""")

        # Preserve small cells across a large translation and on a cell boundary.
        for shader, x, scale, bump in [
            ("checker", 65536, 32, 0), ("checker", 0, 2048, 0), ("voronoi", 65536, 32, 0.8),
        ]:
            direct(f"{shader}_{scale}", f'({x+0.25},-1,0.2),({x},0,0),fov=20',
                f'wall = box(4,1,4,at=({x},0.5,0)) | mat(shader="{shader}",scale={scale},bump={bump},color=(1,0,0),color2=(0,1,0))',
                'sun((0,1,0),angle=0,strength=3)',
            )

        # Both the face normal and the part centre lose precision in world space.
        direct("rotated_checker", '(65536,-1,0),(65536,0,0),fov=20',
            'wall = box(3.3,1,3.3,at=(65536,0.5,0)) | rot(0,0,76,origin=(65536,0,0)) | mat(shader="checker",scale=128,color=(1,0,0),color2=(0,1,0))',
            'sun((0,1,0),angle=0,strength=3)',
        )

        direct("translated_finish", '(1048576,-1,0),(1048576,0,0),fov=20',
            'wall = box(4,1,0.4,at=(1048576,0.5,0)) | mat("steel",roughness=0.14,wear=1,rough_var=1,round=0.075)',
            'sun((0.2,1,0),angle=0,strength=3)',
        )

        # Both sides of the rounded silhouette move if vertices round in world space.
        direct("translated_edges", '(1048576,-1,0),(1048576,0,0),fov=20,aperture=0.1,focus=0.6',
            'wall = box(0.4,1,1,at=(1048576,0.5,0)) | mat(round=0.07)',
            'light("point",at=(1048576.19,-0.8,0),power=4,radius=0)',
        )

        # Keep the ground pattern aligned even when the camera and mesh are far apart.
        for name, material, camera in [
            ("checker", 'shader="checker",scale=32.300001', ""),
            ("brick", 'shader="brick",scale=7.300001', ""),
            ("wood", 'shader="wood",scale=7.300001,plank=0.2,wear=1,rough_var=1', ",ortho=true"),
            ("photo", f'texture="{hdr}",tscale=0.23', ",aperture=0.1,focus=0.6"),
        ]:
            direct(f"ground_{name}", f'(1048576,-0.1,1048577),(1048576,0,1048576),fov=20{camera}',
                'marker = box(1,1,1,at=(4,4,1048576.5))',
                f'ground({material},color=(1,0,0),color2=(0,1,0))',
                'sun((0,0,-1),angle=0,strength=3)',
                ground=True,
            )

        # A near-horizontal ray loses its subpixel offset when added to the centre ray.
        direct("grazing_checker", '(1048576,-0.1,1000),(0,0,0),fov=0.00001',
            'marker = box(1,1,1,at=(4,4,0.5))',
            'ground(shader="checker",scale=1.3,color=(1,0,0),color2=(0,1,0))',
            'sun((0,0,-1),angle=0,strength=3)',
            ground=True,
        )

        direct("horizon", '(0,-3,1.3),(0,0,1),fov=40',
            'marker = box(1,1,1,at=(4,4,0.5))',
            'ground(shader="checker",scale=20,color=(1,0,0),color2=(0,1,0))',
            'sun((0,0,-1),angle=0,strength=3)',
            ground=True, size="48x32",
        )

        for name, size, camera in [
            ("distant_ripple", "20x14", "(1048576,-0.1,1),(1048576,0,0),fov=20"),
            ("oblique_ripple", "21x15", "(1048576.6,-1048575.2,2),(1048576,-1048576,0),fov=20"),
            ("wide_lens_ripple", "21x15", "(1048576,-1048576.1,1),(1048576,-1048576,0),fov=20,aperture=0.16,focus=0.5"),
            # Nearly vertical, where Bob falls back to the world X axis for camera right.
            ("lens_ripple", "21x15", "(1048576.0000009,-1048576,1),(1048576,-1048576,0),fov=65,aperture=0.1,focus=1"),
        ]:
            direct(name, camera,
                'marker = box(1,1,1,at=(4,4,0.5))',
                'ground(shader="ripple",scale=7.300001,color=(1,0.2,0),bump=1)',
                'sun((1,0.2,-0.25),angle=0,strength=3)',
                ground=True, size=size,
            )

        # Straddle Bob's ground tolerance at distance 100 despite a tall off-camera part.
        for microns in (8, 12):
            direct(f"slab_{microns}", '(0,0,100),(0,0,0),fov=1',
                f'slab = box(6,6,{microns}e-6,z0=0) | mat(color=(1,0,0))',
                'tower = box(2,2,40,at=(15,15,20))',
                'ground(color=(0,1,0))',
                'sun((0,0,-1),angle=0,strength=3)',
                ground=True,
            )

        # Rounding the part centre before truncating the seed changes entire floors.
        direct("windows", '(-1,-7,4),(-1,3,4),fov=36',
            'wall = box(8,2,8,at=(-1,3,4)) | mat("windows",scale=2,lit=0.5)',
            ground=True,
        )

        # Just above the whole-floor and office-group cutoffs for the visible pane.
        for floor, lit in [(0, 0.5112304291), (4, 0.8086520434)]:
            direct(f"window_cutoff_{floor}", f'(0.5,-2,{floor+0.6}),(0.5,0,{floor+0.6}),fov=10',
                f'wall = box(6,1,12) | mat("windows",scale=1,lit={lit})',
                size="16x12", spp=1,
            )

        # This floor has four bays per office, but the floating-point width rounds to five.
        direct("window_bays", '(3803.25,-2,32.6),(3803.25,0,32.6),fov=10',
            'wall = box(32,1,80,at=(3790.75,0,0)) | mat("windows",scale=1,lit=0.5)',
            size="16x12", spp=1,
        )

        # Each value rounds onto a branch boundary in single precision.
        def boundary(name, material, bounces=5, denoise="true", power=100, extra_light="", aperture=0):
            fixture(name, "32x20", 4, f"""
ball = sphere(1,segs=24,rings=16,at=(0,0,1)) | mat({material})
{extra_light}
light("area",at=(-2,-3,4),look=(0,0,1),size=(2,0.5),power={power})
ground(shader="checker",scale=2)
world(color=(0.1,0.1,0.1))
camera((1,-4,3),(0,0,1),fov=32,aperture={aperture})
render(threads=1,bounces={bounces},bloom=0,denoise={denoise})
""")
        boundary("near_opaque", '"steel",roughness=0.3,alpha=0.99999999', 2, "false")
        boundary("near_clear", '"plastic",alpha=1e-50', 2, "false")
        boundary("subsurface", '"plastic",subsurface=1,sss_radius=(0.17,0.27,0.31)', denoise="false")
        boundary("near_smooth", '"glass",roughness=0.0300000001', denoise="false")
        glass = '"glass",color=(0.99999999,1,1),depth=1e-8'
        boundary("absorbing_glass", glass, denoise="false")
        boundary("mirror_glass", '"glass",roughness=0.149999999')
        boundary("mirror_metal", '"plastic",roughness=0.1,metallic=0.500000001')
        boundary("mirror_transmission", '"plastic",roughness=0.1,transmission=0.500000001')
        # This sRGB grey is just below 0.03 in linear light.
        boundary("mirror_dark", '"plastic",roughness=0.1,color=(0.189748277,0.189748277,0.189748277)', power=800)

        # Tiny positive values still consume draws before sampling the area light.
        boundary("tiny_aperture", '"plastic"', denoise="false", aperture=1e-50)
        boundary("tiny_sampling", '"steel",roughness=0.3,dirt=1e-50,transmission=1e-50,subsurface=1e-50,clearcoat=1e-50',
                 denoise="false", extra_light='light("point",at=(-3,-2,4),radius=1e-50,power=10)')
        # Alpha shifts the sun's draws by one dimension on the ball but not the ground.
        boundary("delta_sun", '"steel",alpha=0.9,aniso=0.95,clearcoat=0.6',
                 denoise="false", extra_light='sun((0.2,0.3,-1),angle=0,strength=1)')

        # A single crossing isolates the shadow cutoff and absorption on exit.
        for name, material, strength in [("shadow_cutoff", "alpha=0.999", 1000), ("absorbing_shadow", glass, 3)]:
            direct(name, '(0,-2,0),(0,0,0),fov=20',
                'wall = box(2,1,2,at=(0,0.5,0))',
                f'shell = box(8,8,8) | mat({material})',
                f'sun((0,1,0),angle=0,strength={strength})', size="16x12", spp=1,
            )

        # Bob only blocks light from below when the ground is fully opaque.
        direct("ground_shadow", '(0,-4,1),(0,0,1),fov=20',
            'wall = box(2,1,2,z0=0)',
            'ground(alpha=0.99999999)',
            'sun((0,1,0.5),angle=0,strength=3)', ground=True, size="16x12", spp=1,
        )

        # A narrow cone can round to zero width. A close light can have no shadow segment.
        def wall_light(name, light, fov):
            direct(name, f'(0,-2,0),(0,0,0),fov={fov}',
                'wall = box(2,1,2,at=(0,0.5,0))',
                f'light({light})',
            )
        wall_light("narrow_spot", '"spot",at=(0,-1000,0),look=(0,0,0),angle=0.04,blend=0.25,power=1e10', 20)
        wall_light("close_point", '"point",at=(0,-0.00004,0),radius=0,power=1e-6', 0.004)
        wall_light("close_spot", '"spot",at=(0,-0.00009,0),look=(0,0,0),angle=110,radius=0,power=1e-6', 0.004)

        def sphere(name, material, size="2"):
            fixture(name, "128x80", 12, f"""
smooth(40)
item = sphere(1, segs=64, rings=32, at=(0,0,1)) | mat("steel", roughness=0.25, {material})
light("area", at=(-2,-3,4), look=(0,0,1), size={size}, power=100)
world(color=(0.1,0.1,0.1))
camera((1,-4,3),(0,0,1),fov=32)
""")

        sphere("rectangle", "aniso=0.95", "(2,0.5)")
        for mode in ("spun", "sunburst"):
            sphere(mode, f'aniso=0.95, brush="{mode}"')
        sphere("rough_var", "aniso=0.95, rough_var=1")
        # Empty geometry and material buffers, with a partial final sample batch.
        fixture("sky", "17x11", 257, "world(color=(0.2,0.3,0.6))\nrender(ground=false,threads=1)\n")

        # A partial final batch must resolve once, with and without denoiser guides.
        for denoise in ("false", "true"):
            fixture(f"bloom_{denoise}", "17x11", 65, f"""
lamp = box(1) | mat("neon",color=(1,0.2,0.1),emission=4)
camera((1,-3,1),(0,0,0),fov=40)
render(threads=1,ground=false,bounces=1,bloom=0.4,denoise={denoise})
""")

        layers = tmp / "layers.pipe"
        layers.write_text(LAYERS)
        render(layers, "gpu", "64x64", 4)
        row = rgb(tmp / "gpu.png", "64x64")[32*64*3:33*64*3]
        lit, shaded = median(row[12*3:20*3]), median(row[44*3:52*3])
        check(lit - shaded > 64, "shadow after 64 crossings")
        render("examples/animation.pipe", "gpu", "137x83", 4, frames=3)
        frames = sorted(tmp.glob("gpu*.png"))
        check(frames == [tmp / f"gpu_{i:04d}.png" for i in range(3)], "wrong frame names")
        check(len({rgb(f, "137x83") for f in frames}) == 3, "animation did not move")
        print("PASS #34 topology, Metal repeat, transparent shadows, animation")

        if args.all:
            # Frames 0 and 1 change only material and camera, frame 2 moves vertices and
            # frame 3 reuses the new geometry.
            sequence = tmp / "sequence.png"
            single = tmp / "single.png"
            script = """
item = box(0.7, at=(0.4*(k//2),0,0)) | mat(color=(0.2*k,0.4,0.7))
camera((0.1*k,-3,1),(0,0,0),fov=40)
render(size=(96,64), spp=4, frames=4, fps=12)
"""
            result, _ = invoke("eval", "--gpu", "--render", sequence, "-",
                               script="k = frame + frames - 4 + fps - 12\n" + script)
            paths = [tmp / f"sequence_{k:04d}.png" for k in range(4)]
            check(result["written"] == list(map(str, paths)), "out-of-order frame list")
            frames = [rgb(path, "96x64") for path in paths]
            for k, frame in enumerate(frames):
                invoke("render", "--gpu", "--frames", "1", "--out", single, "-",
                       script=f"k = {k}\n" + script)
                check(frame == rgb(single, "96x64"), f"frame {k} differs from independent render")
            check(len(set(frames)) == 4, "stale frame data")
            sky, _ = invoke("render", "--gpu", "--out", tmp / "empty.png", "--frames", "2",
                            "--size", "17x11", "--spp", "1", tmp / "sky.pipe")
            for stats in (result, sky):
                check(re.search(r"\bas=0(?:\.0+)?ms\b", stats["render"]), stats["render"])
            # A failing stage must stop the others, and the earliest failing frame is reported.
            for path, source, error, count in [
                ("bad.png", "k = missing() if frame == 2 else frame\n" + script, "frame 2:", 2),
                ("missing/out.png", "k = missing() if frame == 1 else frame\n" + script, "writing", 0),
                ("limit.png", "render(bloom=1, frames=4, size=(8,16385))\n", "Metal bloom", 0),
                ("missing_texture.png", 'wall = box(1) | mat(bump_tex="")\nrender(frames=2)\n', "can't read the picture", 0),
            ]:
                failed = subprocess.run([binary, "render", "--gpu", "--out", tmp / path, "-"],
                                        input=source, text=True, capture_output=True, timeout=30)
                check(failed.returncode == 1 and error in failed.stderr, f"{path}: {failed.stderr}")
                prefix = (tmp / path).with_suffix("")
                check(sorted(prefix.parent.glob(prefix.name + "_*.png")) ==
                      [Path(f"{prefix}_{k:04d}.png") for k in range(count)], f"{path}: wrong output frames")
            print("PASS ordered frames, geometry reuse, moving vertices and pipeline errors")
            # Very tall images can pass the area check despite an unbounded blur radius.
            bad = tmp / "invalid.png"
            proc = subprocess.run([binary, "render", "--size", "8x16385", "--out", bad, "-"],
                                  input="render(bloom=0.1)\n", text=True, capture_output=True, timeout=30)
            check(proc.returncode == 1 and "Metal bloom" in proc.stderr and not bad.exists(),
                  "oversized bloom should report an error")
            # A partial final tile.
            compare(Path("examples/camera_lens.pipe"), "4121x31", 4)
            report = json.loads(Path("bench/results/blender.json").read_text())
            tasks = report["tasks"]
            for t in tasks:
                name, ref = t["task"], t["bob_self"]
                if name == "subdiv_blob" and report["machine"]["bob_version"] == "bob 0.1.7":
                    # 7b02f83 splits non-planar quads along the shorter diagonal. Use the volume
                    # measured with Linux 0.1.10.
                    ref = {**ref, "volume": 0.5683540789406215}
                parts = invoke("eval", f"bench/tasks/{name}.pipe")[0]["parts"]
                p = parts[t["part"]]
                for field in ("watertight", "components", "genus"):
                    check(p[field] == ref[field], f"{name}: {field} {p[field]} vs {ref[field]}")
                check(math.isclose(p["volume"], ref["volume"], rel_tol=1e-6, abs_tol=1e-12),
                      f"{name}: volume {p['volume']} vs {ref['volume']}")
            print(f"PASS {len(tasks)} parts against Bob's recorded self-reports")
            examples = sorted(Path("examples").glob("*.pipe"))
            skipped = 0
            for scene in examples:
                source = scene.read_text()
                if prefix := re.search(r'^_T\s*=\s*"([^"]+)"', source, re.M):
                    source = source.replace('_T + "', '"' + prefix[1])
                assets = re.findall(r'"([^"]+\.hdr)"', source)
                missing = [path for path in assets if not Path(path).is_file()]
                if missing:
                    skipped += 1
                    print(f"SKIP {scene.name} (missing {', '.join(missing)})")
                else:
                    compare(scene, "257x157", 12)
                    if scene.stem == "kit_real":
                        # Exercise the smaller bump footprint at 16:9 as well.
                        compare(scene, "384x216", 12)
            print(f"PASS {len(examples)-skipped} examples at 257x157, 12 spp ({skipped} skipped)")

        if args.benchmark:
            print("Median wall time for three fresh processes per backend")
            print("after one warmup each, including startup and PNG write. Metrics use the last pair.")
            print("320x180, 4 spp")
            compare(SPHERES, "320x180", 4, benchmark=True)
            print("1920x1080, 64 spp")
            for name in ("material_spheres", "studio_product", "physical_sky_sunset", "interior_table"):
                compare(Path(f"examples/{name}.pipe"), "1920x1080", 64, benchmark=True)


if __name__ == "__main__":
    main()
