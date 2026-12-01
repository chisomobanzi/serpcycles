"""Smoke test for the _serpcycles API: every call, checked, with timings.

    python tests/smoke_api.py --prefix PREFIX [--device OPTIX|CUDA|CPU] [--full] [--no-perf]

PREFIX is where scripts/build.sh installed Cycles and the module. Small
images by default, so a GPU is busy for a few seconds in all. --full
measures at the sizes in docs/notes.md (960x540 live, 1280x720 finals).
The speed checks are a GPU's targets: they fail the run only on OPTIX or
CUDA, and --no-perf makes them report there too, for a slower GPU. Exits 0
when every check passes.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True, help="where scripts/build.sh installed Cycles and the module")
ap.add_argument("--device", default="OPTIX", help="OPTIX, CUDA or CPU")
ap.add_argument("--hdri", help="an equirectangular sky to light with (default: one made here)")
ap.add_argument("--full", action="store_true", help="the sizes in docs/notes.md: 960x540 live, 1280x720 finals")
ap.add_argument("--no-perf", action="store_true", help="report the GPU speed checks without failing on them")
args = ap.parse_args()
PREFIX = os.path.abspath(args.prefix)
sys.path.insert(0, os.path.join(PREFIX, "serpcycles"))
import _serpcycles as sc  # noqa: E402

sc.init(PREFIX)

LIVE = (960, 540) if args.full else (480, 270)
FINAL = (1280, 720) if args.full else (480, 270)
failures = []


def check(cond, what, perf=False):
    """A speed check only reports on the CPU or under --no-perf."""
    if perf and (args.no_perf or args.device.upper() == "CPU"):
        print(("  ok    " if cond else "  slow  ") + what, flush=True)
        return
    print(("  ok    " if cond else "  FAIL  ") + what, flush=True)
    if not cond:
        failures.append(what)


def make_sky(path, w=512, h=256):
    """An equirectangular sky as a Radiance .hdr: red one way round the
    horizon and blue the other (so a turned sky looks different), darker
    below, with a small bright sun for shadows."""
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    lon = 2 * np.pi * u[None, :]
    lat = np.pi * (0.5 - v[:, None])                    # +pi/2 straight up
    up = np.clip(np.sin(lat), 0, 1)
    rgb = np.empty((h, w, 3), np.float32)
    rgb[..., 0] = 0.25 + 0.2 * np.cos(lon)
    rgb[..., 1] = 0.25 + 0.0 * lon
    rgb[..., 2] = 0.25 - 0.2 * np.cos(lon)
    rgb *= (0.35 + 0.65 * up)[..., None]
    sun = (np.cos(lat) * np.cos(lon - 1.0) * np.cos(np.radians(40))
           + np.sin(lat) * np.sin(np.radians(40))) > np.cos(np.radians(3))
    rgb[sun] = 40.0
    # flat (not run-length encoded) RGBE scanlines, which every reader takes
    m = rgb.max(axis=2)
    mant, ex = np.frexp(m)
    scale = np.where(m > 1e-32, mant * 256.0 / np.maximum(m, 1e-32), 0.0)
    px = np.zeros((h, w, 4), np.uint8)
    px[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    px[..., 3] = np.where(m > 1e-32, ex + 128, 0).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode())
        f.write(px.tobytes())


if args.hdri:
    HDRI = args.hdri
else:
    HDRI = os.path.join(tempfile.mkdtemp(prefix="serpcycles-"), "sky.hdr")
    make_sky(HDRI)


def uv_sphere(nu, nv, r=1.0):
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    v = np.stack([r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T)], -1)
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
    a, b = i * nu + j, i * nu + (j + 1) % nu
    c, d = (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu
    tris = np.concatenate([np.stack([a, c, b], -1)[1:].reshape(-1, 3),
                           np.stack([b, c, d], -1)[:-1].reshape(-1, 3)])
    return v.reshape(-1, 3).astype(np.float32), tris.astype(np.int32)


def box(sx, sy, sz, cx=0.0, cy=0.0, cz=0.0):
    v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], np.float32)
    v = v * np.float32([sx, sy, sz]) + np.float32([cx, cy, cz])
    f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return v, np.array([[q[0], q[1], q[2]] for q in f] + [[q[0], q[2], q[3]] for q in f], np.int32)


def quad(k, z=0.0):
    return (np.array([[-k, -k, z], [k, -k, z], [k, k, z], [-k, k, z]], np.float32),
            np.array([[0, 1, 2], [0, 2, 3]], np.int32))


def translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def rot_z(deg, x=0.0, y=0.0, z=0.0):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = translate(x, y, z)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def last_id(r):
    f = r.frame()
    return 0 if f is None else f[0]


def wait_new(r, after, timeout=20.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        f = r.frame()
        if f is not None and f[0] > after:
            return f
        time.sleep(0.0003)
    raise TimeoutError("no new frame")


def render_still(r, samples, timeout=60.0):
    """start() and wait for is_finished(); returns (frame, seconds)."""
    r.set_samples(samples)
    t0 = time.perf_counter()
    r.start()
    while not r.is_finished():
        if time.perf_counter() - t0 > timeout:
            raise TimeoutError("render never finished")
        time.sleep(0.001)
    return r.frame(), time.perf_counter() - t0


def ms(xs):
    xs = 1000 * np.asarray(xs)
    return f"median {np.median(xs):5.1f} ms, p90 {np.percentile(xs, 90):5.1f}, max {xs.max():5.1f}"


def red_mask(img):
    """The red sphere, under a white sky on a grey floor."""
    return img[..., 0].astype(int) - img[..., 1].astype(int) > 40


def centre(mask):
    """Centroid (x, y) in pixels, measured from the image centre, y up."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.mean() + 0.5 - w / 2, h / 2 - (ys.mean() + 0.5)


print(f"serpcycles {sc.__version__}, device {args.device}, prefix {PREFIX}, sky {HDRI}", flush=True)
print("devices:", sc.devices(), flush=True)

# ---------------------------------------------------------------- live edits
print(f"\n== live edits on a ~100k-triangle sphere at {LIVE[0]}x{LIVE[1]}", flush=True)
W, H = LIVE
r = sc.Renderer(args.device, W, H)
print("  renderer on", r.device_name, flush=True)
r.set_environment(HDRI, 1.0, 0.0)
red = r.add_material((0.8, 0.05, 0.05), roughness=0.4)
grey = r.add_material((0.6, 0.6, 0.6), roughness=0.8)
blue = r.add_material((0.05, 0.1, 0.8), roughness=0.4, metallic=0.0, transmission=0.0, ior=1.5,
                      dispersion=0.0, coat=1.0)
check((red, grey, blue) == (0, 1, 2), f"add_material returns 0, 1, 2 (got {red}, {grey}, {blue})")
v, t = uv_sphere(256, 200)
sphere = r.add_mesh(v, t, red)
floor = r.add_mesh(*quad(10.0), grey, smooth=False)
bv, bt = box(0.6, 0.15, 0.15, cx=1.2)  # long in x, sitting off its own origin
bar = r.add_mesh(bv, bt, blue, smooth=False)
check((sphere, floor, bar) == (0, 1, 2), f"add_mesh returns 0, 1, 2 (got {sphere}, {floor}, {bar})")
r.set_object_transform(sphere, translate(0, 0, 1))
r.set_object_visible(bar, False)
r.set_camera((4.0, -4.0, 3.0), (0, 0, 0.8), (0, 0, 1), 40.0)
r.set_samples(1024)
t0 = time.perf_counter()
r.start()
wait_new(r, 0, 120)
print(f"  {len(t)} sphere triangles; cold start to first frame {1000 * (time.perf_counter() - t0):.0f} ms",
      flush=True)
time.sleep(0.2)


def latency(name, n, edit, gap=0.08):
    lat, calls = [], []
    for i in range(n):
        time.sleep(gap)
        before = last_id(r)
        t0 = time.perf_counter()
        edit(i)
        t1 = time.perf_counter()
        wait_new(r, before)
        calls.append(t1 - t0)
        lat.append(time.perf_counter() - t0)
    print(f"  {name:18s} call {ms(calls)}; to next frame {ms(lat)}", flush=True)
    return lat


latency("camera move", 10, lambda i: r.set_camera((4.0 + 0.01 * (i + 1), -4.0, 3.0), (0, 0, 0.8),
                                                   (0, 0, 1), 40.0))
# (A transform equal to the current one is skipped, so every step moves.)
lat_tfm = latency("object transform", 20,
                  lambda i: r.set_object_transform(sphere, translate(0.02 * (i + 1), 0, 1)))
lat_mat = latency("material swap", 10, lambda i: r.set_object_material(sphere, grey if i % 2 == 0 else red))
latency("material edit", 10, lambda i: r.set_material(red, (0.8, 0.05 + 0.01 * i, 0.05), roughness=0.4))
latency("visibility", 6, lambda i: r.set_object_visible(sphere, i % 2 == 1))
r.set_object_material(sphere, red)
r.set_object_visible(sphere, True)

# A gumball drag: 60 transform updates a second for 2 s.
time.sleep(0.2)
fid, frames, calls = last_id(r), [], []
start = time.perf_counter()
for i in range(120):
    while time.perf_counter() < start + i / 60.0:
        f = r.frame()
        if f is not None and f[0] > fid:
            fid = f[0]
            frames.append(time.perf_counter())
        time.sleep(0.0005)
    a = 2 * math.pi * i / 120
    c0 = time.perf_counter()
    r.set_object_transform(sphere, translate(1.5 * math.cos(a), 1.5 * math.sin(a), 1))
    calls.append(time.perf_counter() - c0)
dur = time.perf_counter() - start
print(f"  60 Hz drag: call {ms(calls)}; {len(frames) / dur:.0f} new frames a second", flush=True)
check(len(frames) / dur > 30, "a 60 Hz drag gets more than 30 new frames a second", perf=True)
r.set_object_transform(sphere, translate(0, 0, 1))

# --------------------------------------------------- what the edits look like
print("\n== edits checked in a top-down parallel view (64 samples each)", flush=True)
# A white sky, and 4 world units top to bottom: 1 unit = H/4 px, +x right, +y up.
r.set_environment_color((1.0, 1.0, 1.0), 1.0)
r.set_camera_ortho((0, 0, 10), (0, 0, 0), (0, 1, 0), 4.0)
px = H / 4.0
f, _ = render_still(r, 64)
m = red_mask(f[3])
cx, cy = centre(m)
check(abs(cx) < 2 and abs(cy) < 2, f"sphere centred ({cx:.1f}, {cy:.1f} px off)")
diam = 2 * math.sqrt(m.sum() / math.pi)
check(abs(diam - 2 * px) < 0.03 * 2 * px,
      f"set_camera_ortho: radius-1 sphere is {diam:.1f} px across (want {2 * px:.1f})")

r.set_object_transform(sphere, translate(1.0, 0.5, 1.0))
f, _ = render_still(r, 64)
cx, cy = centre(red_mask(f[3]))
check(abs(cx - px) < 2 and abs(cy - 0.5 * px) < 2,
      f"set_object_transform: (+1, +0.5) moves it ({cx:.1f}, {cy:.1f}) px (want {px:.1f}, {0.5 * px:.1f})")
r.set_object_transform(sphere, translate(0, 0, 1))

# The bar is long in x around local (1.2, 0, 0). Turned +90 about z and moved
# +0.5 in x, it lies along y centred on (0.5, 1.2); read transposed, the
# matrix would not move it and would turn it the other way, below the middle.
r.set_object_visible(sphere, False)
r.set_object_visible(bar, True)
r.set_object_transform(bar, rot_z(90.0, x=0.5))
f, _ = render_still(r, 64)
bm = f[3][..., 2].astype(int) - f[3][..., 0].astype(int) > 60  # blue minus red: the bar
ys, xs = np.nonzero(bm)
cx, cy = centre(bm)
check(len(xs) > 0 and xs.std() < ys.std() and abs(cx - 0.5 * px) < 2 and abs(cy - 1.2 * px) < 2,
      f"rotation: bar turned +90 about z lies along y at ({cx:.1f}, {cy:.1f}) px "
      f"(want {0.5 * px:.1f}, {1.2 * px:.1f})")
r.set_object_visible(bar, False)
r.set_object_visible(sphere, True)

r.set_object_material(sphere, blue)
f, _ = render_still(r, 64)
p = f[3][H // 2, W // 2, :3].astype(int)
check(p[2] > p[0] + 40, f"set_object_material: sphere turns blue {p.tolist()}")
r.set_material(blue, (0.05, 0.8, 0.05), roughness=0.4)
f, _ = render_still(r, 64)
p = f[3][H // 2, W // 2, :3].astype(int)
check(p[1] > p[0] + 40 and p[1] > p[2] + 40, f"set_material: the same material edited to green {p.tolist()}")
r.set_object_material(sphere, red)
r.set_object_visible(sphere, False)
f, _ = render_still(r, 64)
check(red_mask(f[3]).sum() == 0, "set_object_visible(False): no red left where the sphere was")
r.set_object_visible(sphere, True)
f, _ = render_still(r, 64)
check(abs(red_mask(f[3]).sum() - m.sum()) < 0.03 * m.sum(), "set_object_visible(True): it is back")

# ------------------------------------------------------------- world and film
print("\n== world, film and view transforms", flush=True)
r.set_environment_color((0.2, 0.4, 0.8), 1.0)
r.set_camera((0, -4.0, 1.0), (0, 0, 1.0), (0, 0, 1), 40.0)
f, _ = render_still(r, 16)
p = f[3][5, W // 2].astype(int)
check(np.abs(p[:3] - [124, 170, 231]).max() <= 3 and p[3] == 255,
      f"set_environment_color: sky is sRGB(0.2, 0.4, 0.8) = 124, 170, 231 (got {p.tolist()})")

# Environment rotation: turning the sky +90 about z, like an object, brings what
# was seen looking along +x round to +y.
for i in (sphere, floor):
    r.set_object_visible(i, False)
r.set_environment(HDRI, 1.0, 0.0)
r.set_camera((0, 0, 0), (1, 0, 0), (0, 0, 1), 60.0)
a, _ = render_still(r, 16)
r.set_environment(HDRI, 1.0, 90.0)
r.set_camera((0, 0, 0), (0, 1, 0), (0, 0, 1), 60.0)
b, _ = render_still(r, 16)
r.set_camera((0, 0, 0), (0, -1, 0), (0, 0, 1), 60.0)
c, _ = render_still(r, 16)
same = np.abs(a[3].astype(int) - b[3].astype(int)).mean()
other = np.abs(a[3].astype(int) - c[3].astype(int)).mean()
check(same < 2 and other > 4 * max(same, 0.5),
      f"set_environment rotation_deg=90 turns the sky like an object (diff {same:.2f} vs {other:.2f})")
for i in (sphere, floor):
    r.set_object_visible(i, True)
r.set_environment(HDRI, 1.0, 0.0)

# Transparent film with a shadow-catcher floor: the floor goes, its shadow stays.
catcher = r.add_mesh(*quad(10.0, 0.0), grey, smooth=False, shadow_catcher=True)
r.set_object_visible(floor, False)
r.set_environment_color((0.9, 0.9, 1.0), 1.0)
r.set_transparent_background(True)
r.set_camera((0.0, -6.0, 4.0), (0, 0, 0.6), (0, 0, 1), 40.0)
f, _ = render_still(r, 256)
img = f[3].astype(int)


def project(pt, eye=(0.0, -6.0, 4.0), tgt=(0.0, 0.0, 0.6), fov=40.0):
    eye, tgt = np.array(eye), np.array(tgt)
    fw = (tgt - eye) / np.linalg.norm(tgt - eye)
    rt = np.cross(fw, [0, 0, 1])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    dd = np.asarray(pt, float) - eye
    k = (H / 2) / math.tan(math.radians(fov) / 2) / (dd @ fw)  # fov spans the shorter side
    return int(round(W / 2 + k * (dd @ rt))), int(round(H / 2 - k * (dd @ up)))


sx, sy = project([0, 0, 1.0])
hx, hy = project([0, -0.45, 0.0])
fx, fy = project([4.5, 3.0, 0.0])
check(img[sy, sx, 3] == 255, f"transparent film: sphere opaque (alpha {img[sy, sx, 3]})")
check(img[hy, hx, 3] > 60 and img[hy, hx, :3].max() < 40,
      f"shadow under the sphere: alpha {img[hy, hx, 3]}, rgb {img[hy, hx, :3].tolist()} (dark, part transparent)")
check(img[fy, fx, 3] <= 8, f"catcher floor away from the shadow: alpha {img[fy, fx, 3]} (near 0)")
check(img[2, 2, 3] == 0, f"sky: alpha {img[2, 2, 3]}")
# Straight alpha: antialiased sphere edge pixels keep the sphere's colour.
edge = (img[..., 3] > 60) & (img[..., 3] < 200) & (img[..., 0] > img[..., 2] + 30)
inner = img[sy - 3:sy + 4, sx - 3:sx + 4, :3].reshape(-1, 3).mean(0)
check(edge.sum() > 10 and img[edge][:, 0].mean() > 0.6 * inner[0],
      f"straight alpha: {edge.sum()} sphere edge pixels keep their red ({img[edge][:, 0].mean():.0f} vs "
      f"{inner[0]:.0f} inside)")
r.set_transparent_background(False)
f, _ = render_still(r, 64)
check(f[3][..., 3].min() == 255, "opaque film again: alpha 255 everywhere")
r.set_object_visible(catcher, False)
r.set_object_visible(floor, True)

# View transforms and exposure re-convert the last frame at once, so check
# them on a finished render that nothing is about to replace.
f, _ = render_still(r, 64)
fid = f[0]
std = f[3].astype(int)
r.set_view_transform("agx")
agx = r.frame()
check(agx[0] > fid, "set_view_transform re-converts the last frame (new frame id)")
check(np.abs(agx[3].astype(int) - std).max() > 10, "agx differs from standard")
grey_in = np.array([[v, v, v, 1.0] for v in (0.01, 0.18, 1.0, 4.0, 16.0, 50.0)], np.float32)
out, _ = sc._view_transform(grey_in, "agx", 1.0)
check((out[:, 0] == out[:, 1]).all() and (out[:, 1] == out[:, 2]).all(), "agx keeps greys grey")
check((np.diff(out[:, 0].astype(int)) >= 0).all(), f"agx monotonic {out[:, 0].tolist()}")
check(115 <= out[1, 0] <= 140, f"agx: scene grey 0.18 maps near middle grey ({out[1, 0]})")
check(out[3, 0] < 250, f"agx: 4.0 rolls off below white ({out[3, 0]})")
try:
    r.set_view_transform("filmic")
    check(False, "unknown view transform raises")
except ValueError:
    check(True, "unknown view transform raises ValueError")
r.set_view_transform("standard")
check(np.array_equal(r.frame()[3].astype(int), std), "back to standard gives the same pixels")
r.set_exposure(2.0)
brighter = r.frame()[3][..., :3].astype(int).mean()
r.set_exposure(1.0)
check(brighter > std[..., :3].mean() + 5, "set_exposure re-converts brighter")
r.close()

# ---------------------------------------------------------------- navigation
print("\n== continuous navigation at 1920x1080: a camera change every 1/60 s for 2 s", flush=True)
W, H = 1920, 1080
r = sc.Renderer(args.device, W, H)
r.set_environment(HDRI)
red = r.add_material((0.8, 0.05, 0.05), roughness=0.4)
grey = r.add_material((0.6, 0.6, 0.6), roughness=0.8)
sphere = r.add_mesh(*uv_sphere(256, 200), red)
r.set_object_transform(sphere, translate(0, 0, 1))
r.add_mesh(*quad(10.0), grey, smooth=False)
check(r.ready_to_reset(), "ready_to_reset() before start")


def orbit_eye(i):
    a = math.radians(-45 + 0.75 * i)  # 90 degrees over the 120 ticks
    return (5.66 * math.cos(a), 5.66 * math.sin(a), 3.0)


def navigate(gated):
    r.set_camera(orbit_eye(0), (0, 0, 0.8), (0, 0, 1), 40.0)
    r.start()
    wait_new(r, 0, 120)
    time.sleep(0.3)
    fid, frames, sizes, sent, pending = last_id(r), [], set(), 0, None
    start = time.perf_counter()
    for i in range(1, 121):
        while time.perf_counter() < start + i / 60.0:
            f = r.frame()  # also what lets ready_to_reset() turn true
            if f is not None and f[0] > fid:
                fid = f[0]
                frames.append(time.perf_counter())
                sizes.add(f[3].shape[1::-1])
            time.sleep(0.0005)
        pending = orbit_eye(i)  # the latest change wins
        if not gated or r.ready_to_reset():
            r.set_camera(pending, (0, 0, 0.8), (0, 0, 1), 40.0)
            sent += 1
            pending = None
    dur = time.perf_counter() - start
    gaps = np.diff([start] + frames) * 1000 if frames else np.array([dur * 1000])
    print(f"  {'gated by ready_to_reset()' if gated else 'reset every tick':26s}: {sent} changes sent, "
          f"{len(frames)} frames in {dur:.2f} s, longest gap {gaps.max():.0f} ms, "
          f"sizes {sorted(sizes, reverse=True)}", flush=True)
    return len(frames)


n_naive = navigate(False)
n_gated = navigate(True)
check(n_gated >= 10, f"gated navigation keeps frames coming ({n_gated} in 2 s, {n_naive} without the gate)")
check(n_gated >= 40, f"gated navigation delivers 40 frames or more in 2 s ({n_gated})", perf=True)
r.close()

# --------------------------------------------------------------------- finals
print(f"\n== final stills: glass sphere, {FINAL[0]}x{FINAL[1]}, 256 samples", flush=True)
W, H = FINAL


def final(denoise):
    rr = sc.Renderer(args.device, W, H)
    rr.set_environment(HDRI)
    glass = rr.add_material((1.0, 1.0, 1.0), roughness=0.0, transmission=1.0, ior=1.45)
    g = rr.add_material((0.8, 0.8, 0.78), roughness=0.6)
    vv, tt = uv_sphere(256, 128)
    s = rr.add_mesh(vv, tt, glass)
    rr.set_object_transform(s, translate(0, 0, 1))
    rr.add_mesh(*quad(8.0), g, smooth=False)
    rr.set_camera((4.0, -4.0, 3.0), (0, 0, 0.8), (0, 0, 1), 40.0)
    if denoise:
        rr.set_denoise(True, 256)  # denoise once, at the end
    render_still(rr, 256)  # warm-up: kernels, BVH and denoiser in place
    fr, secs = render_still(rr, 256)
    time.sleep(0.2)
    later = rr.frame()
    rows = fr[3][int(H * 0.8):int(H * 0.95), int(W * 0.05):int(W * 0.3), :3].astype(float).mean(-1)
    noise = np.abs(np.diff(rows, axis=1)).mean()
    print(f"  denoise {'on ' if denoise else 'off'}: {secs:.2f} s to finished, samples() {rr.samples()}, "
          f"frame samples {fr[1]}, floor noise {noise:.2f}", flush=True)
    check(rr.samples() == 256 and fr[1] == 256, "the still has 256 samples")
    check(later[0] == fr[0], "no frame after is_finished()")
    rr.close()
    return secs, noise


t_raw, n_raw = final(False)
t_dn, n_dn = final(True)
check(n_dn < n_raw / 10, f"the last frame is the denoised one (noise {n_raw:.2f} -> {n_dn:.2f})")

print(f"\nTIMINGS ({args.device}): transform to next frame {np.median(lat_tfm) * 1000:.1f} ms, "
      f"material swap {np.median(lat_mat) * 1000:.1f} ms (median, {LIVE[0]}x{LIVE[1]}); "
      f"256-sample still {FINAL[0]}x{FINAL[1]}: {t_raw:.2f} s plain, {t_dn:.2f} s denoised", flush=True)
if failures:
    print(f"\n{len(failures)} FAILED:", *failures, sep="\n  ")
    sys.exit(1)
print("\nall checks passed")
