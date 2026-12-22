# Bob on NVIDIA and AMD cards (AMD: experimental)

`bob-gpu` is one program that traces Bob's pictures on the graphics card, for 64-bit Windows and for Linux, WSL
included. It is a download of its own: the normal Bob does not change and does not grow. The machine needs the
driver of the card and nothing else, but on Linux with an AMD card also ROCm's HIP library. The C library of a
Linux has to be glibc 2.34 or later: Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9 and what came after.

```sh
curl -LO https://github.com/Bndrwe/bob/releases/download/v1.3/bob-gpu-linux-x86_64
curl -LO https://github.com/Bndrwe/bob/releases/download/v1.3/SHA256SUMS-gpu
sha256sum -c --ignore-missing SHA256SUMS-gpu
mkdir -p ~/.local/bin && install -m 755 bob-gpu-linux-x86_64 ~/.local/bin/bob-gpu
```

On Windows, in PowerShell:

```powershell
curl.exe -Lo bob-gpu.exe https://github.com/Bndrwe/bob/releases/download/v1.3/bob-gpu-windows-x86_64.exe
.\bob-gpu.exe devices
```

```sh
bob-gpu devices                                  # the cards that it can use
bob-gpu render --out house.png house.pipe        # on the fastest card, or on the CPU if there is none
bob-gpu render --gpu ...                         # on the fastest card, an error if there is none
bob-gpu render --device 1 ...                    # on that card of the list
bob-gpu render --cpu ...                         # Bob's own renderer
bob-gpu check                                    # is this card right, and how fast?
```

With several scripts in one call (`bob-gpu eval a.pipe b.pipe --out-dir . --ext png`), one scene is read while
the card works on another. If the machine has several cards of about the same speed, all of them work.

The first picture on an NVIDIA card takes some seconds longer, 2 to 7 on the A10: the driver compiles the kernels
and keeps them.

## Try your card

```sh
bob-gpu check           # the fastest card
bob-gpu check 1         # that card of the list
```

It renders 15 scenes on the card and on the CPU, compares them, and measures how fast the card is. The last lines
say PASSED or how many failed, and there is a new file in the folder, `bob-gpu-report.zip`. **Please send it, passed
or not**: drop it into a new [issue](https://github.com/Bndrwe/bob/issues). In it are the lines you saw, what the
program said for every picture, the pictures that are wrong, and the names of the card, the driver, the system and
the processor. Your name and your folders are not.

For AMD on Linux, install the HIP runtime of ROCm 5 or later (on Ubuntu: `amdgpu-install --usecase=hip`, or the
package `hip-runtime-amd`). If `bob-gpu devices` does not list the card, it says why.

Without a card of your own, open [colab.ipynb](colab.ipynb) in Google Colab and choose a machine with a T4.

## What has run where

"Experimental" goes for a kind of card when `bob-gpu check` has passed on one of them. AMD as a whole keeps it until more kinds have run. What has passed and what is missing:

| Card | What is known | What is missing |
|---|---|---|
| NVIDIA A10 (Ampere), Linux | version 1.2 rendered 13 of the scenes at 1920x1080 as the CPU does, 47 to 82 dB | `check` with this version |
| NVIDIA T4 (Turing), Linux | an earlier state ran and was checked, without fur and weather | `check` |
| NVIDIA H100 (Hopper), Linux | rendered films; the pictures were not compared one by one | `check` |
| NVIDIA RTX 4090 Laptop (Ada), Windows 11 and WSL | [`check` passed on both](https://github.com/Bndrwe/bob/issues/184), version 1.2.1 | |
| NVIDIA RTX 4070 Laptop (Ada), WSL | [`check` passed](https://github.com/Bndrwe/bob/issues/181), version 1.2.1 | |
| NVIDIA RTX 2050 Laptop (Ampere), WSL | [`check` passed](https://github.com/Bndrwe/bob/issues/190), version 1.2.1 | |
| NVIDIA RTX 50, and everything else from Maxwell (2014) on | the same code, compiled by the driver. Not tried | `check` |
| AMD RX 9000 (RDNA 4) | only compiled | a first run |
| AMD RX 7000 (RDNA 3) | only compiled. [Another HIP renderer for Bob](https://github.com/Bndrwe/bob/pull/104) ran on an RX 7900 XTX in WSL | a first run |
| AMD Radeon 880M (RDNA 3.5, gfx1150), Ubuntu, HIP 7.1 | [`check` passed](https://github.com/Bndrwe/bob/issues/112#issuecomment-8022042466) as reported by users, version 1.2.1: 16 comparisons with the CPU's pictures and 3 repeats | |
| The other AMD Radeon 800M and Ryzen AI (RDNA 3.5) | only compiled | a first run |
| AMD RX 6000 (RDNA 2) | only compiled. [Another HIP renderer for Bob](https://github.com/Bndrwe/bob/pull/127) ran on an RX 6900 XT in Windows, and this one makes its calls the same way | a first run |
| AMD RX 5000 (RDNA 1), Vega, Instinct MI25 to MI300 | only compiled. ROCm does not support all of them itself | a first run |
| AMD on Windows | the program runs under Wine with the stand-in below, and its pictures have the same bytes as on Linux | a first run with a real driver |
| AMD in WSL | not tried | a first run |

**This code has run on one AMD card, a Radeon 880M on Linux.** Users reported it; we have not seen the card ourselves.
AMD on Windows and all other kinds of AMD card have not run yet, so AMD is still experimental. What is known without a
card: there is code for 30 kinds from Vega (gfx900) to RDNA 4 (gfx1201), and it asks for nothing that is missing; the
calls are those in the headers of HIP 5.0 to 7; and they work with the stand-in. The Instinct MI350 is not among them:
the compiler used does not know it.

The trees and much of the way to walk them come from Benjamin Hornung's renderer
([#104](https://github.com/Bndrwe/bob/pull/104)).

## What it renders

All of Bob's pictures: glass, metal, coats, fur, photo textures by position or by UVs, HDRI and
physical skies, fog, snow, rain, wet ground, depth of field, motion blur, transparent backdrops, the
denoiser, bloom and tone mapping. The models are made on the CPU.

The card counts in single precision. A part that is so thin, or so far from the origin, that this flattens it to a
sheet is still rendered on the card. If nothing would be left of it but a line or a point, the frame goes to the CPU,
with a note.

Not the same as on the CPU: flakes of snow and a lamp's light in fog are lit by fewer picked samples.
The noise differs, the mean does not.

## When something is wrong

- No card, no driver, or a driver that is too old: `bob-gpu devices` says which it is. Without `--gpu` or `--device`,
  Bob renders on the CPU then.
- The card fails in the middle of a picture: the CPU makes this picture and the rest, with a note. With `--gpu` or
  `--device` it is an error.
- The memory of the card is full: the message says how much was needed and how much is free.
- Windows stops a card that does not answer for two seconds. Where the card also draws the screen, the work is cut
  into pieces of about 0.1 seconds, so that the screen stays alive too. That costs 2 to 7 % of the speed (measured on
  the A10).

`BOB_GPU_TIMES=1` says how long each kernel ran, `BOB_GPU_SLICE=30` makes the pieces 30 milliseconds long.

## Against Cycles

Measured on 2026-12-23 with [bench.py](bench.py) and Bob 1.2: one NVIDIA A10 (driver 620.70.10), Blender 4.2.23,
Cycles on CUDA, 1280x720, 128 samples of each pixel, 8 bounces, no denoiser, no adaptive sampling, the
same triangles, lights, sky and camera ([the scenes](../../docs/render_compare/equal_time)). Seconds
are the median of three runs after a first one. Noise is the difference from the program's own picture
with 8 times the samples, in steps of 255.

| Scene | Bob: render, whole program | noise | Cycles: render, whole program | noise |
|---|---|---|---|---|
| still (metal, glass, three lamps) | 2.03 s, 2.33 s | 2.58 | 2.81 s, 3.31 s | 2.99 |
| cup (HDRI sky, porcelain, lens blur) | 2.74 s, 3.06 s | 6.87 | 5.36 s, 5.87 s | 6.86 |
| interior (a room lit by the sky) | 3.22 s, 3.57 s | 11.16 | 7.25 s, 7.77 s | 9.07 |

In the interior Bob is noisier for the same samples: for Cycles' noise it would need about 1.5 times as
many. Cycles can also use the card's ray hardware, through OptiX, which Bob cannot; that machine did
not offer OptiX, so it is not in the table and may well be faster. The materials are matched, not equal.

## Build and check

```sh
python3 tools/gpu/build.py            # target/bob-gpu; no card, no CUDA, no ROCm needed
python3 tools/gpu/build.py windows    # target/bob-gpu.exe, built on Linux too; `linux windows` makes both
python3 tools/gpu/build.py --standin  # and the stand-in
BOB_GPU_LIB=target/libstandin.so python3 tools/gpu/test_gpu.py
```

It takes Rust with the source of its library ([as here](../native/README.md)), clang and lld 18. With zopfli the program gets some 3 % smaller. `BOB_AMD_ARCH="gfx1100"` builds for fewer AMD cards.

The path tracer is shared with the [Metal build](../metal/README.md).
[include/](include) gives clang the words of Metal that they use, and [kernels.cpp](kernels.cpp)
starts them. [output.h](output.h) accumulates and filters interleaved samples. Fur and weather
([fur.h](fur.h), [air.h](air.h), [fall.h](fall.h)) are for these cards only so far.
[bridge.rs](bridge.rs) finds the driver at run time, builds the trees and calls the card.
There is no use of the cards' ray hardware yet.

The stand-in runs the same kernels as ordinary C++ on the CPU, behind the calls of both makers'
drivers. It shows that the kernels are right, not that a card's compiler agrees: a fault that drew
white squares into snow showed on the A10 only. So run `bob-gpu check` on a card after changes.
