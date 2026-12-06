"""Data hidden in the transparent pixels and in the alpha channel:
transparency-check (attacks.transparency_check) on the RGBA and gray+alpha PNG
images of SYSTEM_IMAGES with transparent pixels, and on the same images with
a message embedded in the color of the transparent pixels or in the alpha
channel. Also the LSB replacement verdict (WS and AUMP) with and without the
transparent pixels. The stegos are made in memory with fixed seeds.

    SYSTEM_IMAGES=/usr/share python3 transparency.py         # transparency.csv
    python3 transparency.py table                            # tables of README-ATTACKS.md

Images: PNG with an alpha channel, at least 128x128 pixels and some fully
transparent pixel; repeated images (same pixels) are counted once.
"""
from common import *
import subprocess, zlib
from multiprocessing import Pool
from PIL import Image
from aletheialib import attacks

MIN_PIXELS = 128*128
TEXT = (b"The meeting is moved to Thursday at 18:30, same place as last time. "
        b"Bring the documents and do not use the phone.")

def _t_bytes(A, rng, nbytes=None, data=None):
    """ Message in the bytes of the colors of the transparent pixels, rows
        from the top, from the first one """
    A = A.copy(); T = A[..., -1] == 0
    V = A[..., :-1][T]; flat = V.reshape(-1)
    if data is None:
        n = flat.size if nbytes is None else min(nbytes, flat.size)
        data = rng.randint(0, 256, n)
    n = min(len(data), flat.size)
    flat[:n] = np.asarray(data[:n], np.uint8)
    A[..., :-1][T] = flat.reshape(V.shape)
    return A

def _lsb(v, bits, matching, rng):
    if not matching:
        return (v & ~1) | bits
    need = (v & 1) != bits
    s = rng.choice([-1, 1], len(v)); s[v == 0] = 1; s[v == 255] = -1
    return np.where(need, v+s, v)

def _t_lsb(A, rng, nbits=None, matching=False):
    """ Message in the LSBs of the colors of the transparent pixels, from
        the first one, or in all of them """
    A = A.astype(int); T = A[..., -1] == 0
    V = A[..., :-1][T]; flat = V.reshape(-1)
    n = flat.size if nbits is None else min(nbits, flat.size)
    flat[:n] = _lsb(flat[:n], rng.randint(0, 2, n), matching, rng)
    A[..., :-1][T] = flat.reshape(V.shape)
    return A.astype(np.uint8)

def _a_lsb(A, rng, rate=None, nbits=None, matching=False):
    """ Message in the LSBs of the alpha channel: random positions (rate) or
        from the first pixel (nbits) """
    A = A.astype(int); a = A[..., -1].reshape(-1)
    idx = np.arange(min(nbits, a.size)) if nbits else rng.choice(a.size, int(rate*a.size), replace=False)
    a[idx] = _lsb(a[idx], rng.randint(0, 2, len(idx)), matching, rng)
    A[..., -1] = a.reshape(A.shape[:2])
    return A.astype(np.uint8)

def _rgb_lsbr(A, rng):
    """ LSB replacement 0.40 in the color channels of all the pixels, as an
        LSB tool that ignores the alpha channel """
    A = A.copy()
    A[..., :-1] = embed_lsb(A[..., :-1], 0.40, rng)
    return A

CONDS = {
    "cover": lambda A, r: A,
    "T-bytes-all": lambda A, r: _t_bytes(A, r),
    "T-bytes-256B": lambda A, r: _t_bytes(A, r, 256),
    "T-text": lambda A, r: _t_bytes(A, r, data=np.frombuffer(TEXT, np.uint8)),
    "T-lsbr-all": lambda A, r: _t_lsb(A, r),
    "T-lsbr-256B": lambda A, r: _t_lsb(A, r, 256*8),
    "T-lsbm-all": lambda A, r: _t_lsb(A, r, matching=True),
    "A-lsbr-010": lambda A, r: _a_lsb(A, r, rate=0.10),
    "A-lsbr-040": lambda A, r: _a_lsb(A, r, rate=0.40),
    "A-lsbm-040": lambda A, r: _a_lsb(A, r, rate=0.40, matching=True),
    "A-lsbr-256B": lambda A, r: _a_lsb(A, r, nbits=256*8),
    "RGB-lsbr-040": lambda A, r: _rgb_lsbr(A, r),
}

def covers():
    root = os.environ.get("SYSTEM_IMAGES")
    if not root:
        sys.exit("SYSTEM_IMAGES is not set")
    files = sorted(f for f in subprocess.run(["find", root, "-type", "f", "-iname", "*.png"],
                   capture_output=True, text=True).stdout.split("\n") if f)
    return files

def _load(f):
    try:
        im = Image.open(f)
        if im.mode not in ("RGBA", "LA") or im.width*im.height < MIN_PIXELS:
            return None
        A = np.asarray(im).copy()
    except Exception:
        return None
    if not (A[..., -1] == 0).any():
        return None
    return A

def _lsbr(A, masked):
    C = A[..., :-1]
    C = C[..., 0] if C.shape[2] == 1 else C
    mask = attacks.opaque_mask(A) if masked else None
    p, s = attacks.lsbr_estimates(C, mask)
    return attacks.lsbr_decision(p, s)

def job(f):
    A = _load(f)
    if A is None:
        return []
    key = zlib.crc32(A.tobytes()) ^ (A.shape[0] << 16) ^ A.shape[1]
    rows = []
    for i, (cond, fn) in enumerate(CONDS.items()):
        rng = np.random.RandomState((zlib.crc32(f.encode()) + i) % 2**31)
        S = fn(A, rng)
        r = attacks.transparency_check(S)
        row = [f, key, cond, A.shape[1], A.shape[0], r["transparent"], r["color"] is not None,
               round(r["random"]["value"], 4), round(r["noise"]["value"], 4), round(r["alpha"]["value"], 4),
               int(r["random"]["found"]), int(r["noise"]["found"]), int(r["alpha"]["found"]),
               len(r["messages"]), int(r["found"])]
        if cond in ("cover", "RGB-lsbr-040"):
            row += [_lsbr(S, False), _lsbr(S, True)]
        else:
            row += ["", ""]
        rows.append(row)
    return rows

HEADER = ["file", "key", "cond", "width", "height", "transparent", "constant",
          "random", "noise", "alpha", "random_found", "noise_found", "alpha_found",
          "messages", "found", "lsbr_all", "lsbr_masked"]

def run():
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.map(job, covers(), chunksize=4) for r in rs]
    seen, out = set(), []
    for r in rows:              # repeated images: the first file
        if r[2] == "cover":
            if r[1] in seen:
                continue
            seen.add(r[1])
        out.append(r)
    keep = {r[0] for r in out if r[2] == "cover"}
    write_csv("transparency.csv", HEADER, [r for r in out if r[0] in keep])

def table():
    rows = read_csv("transparency.csv")
    conds = list(CONDS)
    covers_ = [r for r in rows if r["cond"] == "cover"]
    n = len(covers_)
    const = sum(r["constant"] == "True" for r in covers_)
    print(f"\n## Transparent pixels and alpha channel ({n} images, {const} with a constant "
          f"color in the transparent pixels)")
    print("| Images | Random bytes | LSB noise (transparent) | LSB noise (alpha) | Text or file | Detected |")
    print("|---|---|---|---|---|---|")
    for c in conds:
        R = [r for r in rows if r["cond"] == c]
        if not R:
            continue
        cnt = lambda k: sum(int(r[k]) > 0 for r in R)
        print(f"| {c} | {cnt('random_found')} | {cnt('noise_found')} | {cnt('alpha_found')} | "
              f"{cnt('messages')} | {cnt('found')}/{len(R)} ({100*cnt('found')/len(R):.1f}%) |")
    print("\n## Highest statistic in the covers")
    print("| Statistic | Threshold | Covers: maximum | 99th percentile |\n|---|---|---|---|")
    for k, th in [("random", attacks.TRANSPARENT_RANDOM), ("noise", attacks.TRANSPARENT_NOISE),
                  ("alpha", attacks.ALPHA_NOISE)]:
        v = np.array([float(r[k]) for r in covers_])
        print(f"| {k} | {th} | {v.max():.3f} | {np.percentile(v, 99):.3f} |")
    print("\n## LSB replacement (WS and AUMP) with and without the transparent pixels")
    print("| Images | Hidden data found, all pixels | Hidden data found, without transparent pixels | No verdict (all / without) |")
    print("|---|---|---|---|")
    for c in ["cover", "RGB-lsbr-040"]:
        R = [r for r in rows if r["cond"] == c]
        s = lambda k, v: sum(r[k] == v for r in R)
        print(f"| {c} | {s('lsbr_all', 'stego')}/{len(R)} | {s('lsbr_masked', 'stego')}/{len(R)} | "
              f"{s('lsbr_all', 'unreliable')} / {s('lsbr_masked', 'unreliable')} |")

if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    else:
        run()
