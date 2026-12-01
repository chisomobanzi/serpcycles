"""Render one still with serpcycles: a glass sphere and a gold one on a
floor, saved as a PNG. Needs numpy only.

    python examples/render_sphere.py --prefix PREFIX [--device OPTIX|CUDA|CPU]
                                     [--hdri SKY] [--samples 128] [--out spheres.png]

PREFIX is where scripts/build.sh installed Cycles and the module.
"""

import argparse
import os
import struct
import sys
import tempfile
import time
import zlib

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", required=True)
ap.add_argument("--device", default="OPTIX", help="OPTIX, CUDA or CPU (falls back to the CPU)")
ap.add_argument("--hdri", help="an equirectangular sky (.exr, .hdr); one made here without it")
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--out", default="spheres.png")
args = ap.parse_args()

prefix = os.path.abspath(args.prefix)
sys.path.insert(0, os.path.join(prefix, "serpcycles"))
import _serpcycles as sc  # noqa: E402

sc.init(prefix)  # where Cycles finds its kernels


def uv_sphere(nu=128, nv=64):
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    t, p = np.meshgrid(th, ph, indexing="ij")
    v = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    i, j = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
    a, b = i * nu + j, i * nu + (j + 1) % nu
    c, d = (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu
    tris = np.concatenate([np.stack([a, c, b], -1)[1:].reshape(-1, 3),
                           np.stack([b, c, d], -1)[:-1].reshape(-1, 3)])
    return v.reshape(-1, 3).astype(np.float32), tris.astype(np.int32)


def moved(x, y, z):
    """A 4x4 world-from-object matrix, row-major."""
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def make_sky(path, w=1024, h=512):
    """A plain sky with a low sun, as a Radiance .hdr (equirectangular)."""
    lon = 2 * np.pi * (np.arange(w) + 0.5)[None, :] / w
    lat = np.pi * (0.5 - (np.arange(h) + 0.5)[:, None] / h)
    up = np.clip(np.sin(lat), 0, 1)[..., None]
    rgb = (np.array([0.20, 0.24, 0.32]) * (0.3 + 0.7 * up)
           + np.array([0.05, 0.05, 0.05]) * (1 - up)) * np.ones((h, w, 1))
    sun_alt = np.radians(30)
    sun = (np.cos(lat) * np.cos(lon - 2.2) * np.cos(sun_alt) + np.sin(lat) * np.sin(sun_alt)
           > np.cos(np.radians(2.5)))
    rgb[sun] = (60.0, 52.0, 42.0)
    m = rgb.max(axis=2)
    mant, ex = np.frexp(m)
    px = np.zeros((h, w, 4), np.uint8)
    px[..., :3] = np.clip(rgb * (mant * 256.0 / np.maximum(m, 1e-32))[..., None], 0, 255)
    px[..., 3] = np.where(m > 1e-32, ex + 128, 0)
    with open(path, "wb") as f:  # flat (not run-length encoded) scanlines
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {h} +X {w}\n".encode())
        f.write(px.tobytes())


def save_png(path, rgba):
    h, w, _ = rgba.shape
    rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


r = sc.Renderer(args.device, 960, 540)
print("rendering on", r.device_name)
sky = args.hdri
if not sky:
    sky = os.path.join(tempfile.mkdtemp(prefix="serpcycles-"), "sky.hdr")
    make_sky(sky)
r.set_environment(sky, 1.0)

glass = r.add_material((1.0, 1.0, 1.0), roughness=0.0, transmission=1.0, ior=1.45)
gold = r.add_material((1.0, 0.77, 0.34), metallic=1.0, roughness=0.25)
floor = r.add_material((0.8, 0.8, 0.8), roughness=0.6)

v, t = uv_sphere()
r.set_object_transform(r.add_mesh(v, t, glass), moved(-1.1, 0.0, 1.0))
r.set_object_transform(r.add_mesh(v, t, gold), moved(1.1, 0.0, 1.0))
k = 20.0
r.add_mesh(np.array([[-k, -k, 0], [k, -k, 0], [k, k, 0], [-k, k, 0]], np.float32),
           np.array([[0, 1, 2], [0, 2, 3]], np.int32), floor, smooth=False)

r.set_camera((0.0, -6.5, 3.0), (0.0, 0.0, 0.9), (0.0, 0.0, 1.0), 40.0)
r.set_view_transform("agx")
r.set_samples(args.samples)
r.set_denoise(True, args.samples)  # denoise once, at the end

t0 = time.perf_counter()
r.start()
while not r.is_finished():  # a live view would show r.frame() as it goes
    time.sleep(0.01)
frame_id, samples, _, rgba = r.frame()
save_png(args.out, rgba)
print(f"{samples} samples in {time.perf_counter() - t0:.1f} s: {args.out}")
r.close()
