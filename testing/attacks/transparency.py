"""Data hidden in the transparent pixels and in the alpha channel:
transparency-check (attacks.transparency_check) on OpenMoji 17.0.0 (OPENMOJI_DIR,
the 618x618 color and black PNG releases) and Noto Emoji v2.051 (NOTO_DIR,
the 512x512 PNG images in png/512), and on the same images with
a message embedded in the color of the transparent pixels or in the alpha
channel. Also the LSB replacement verdict (WS and AUMP) with and without the
transparent pixels. The stegos are made in memory with fixed seeds.

    OPENMOJI_DIR=/path/openmoji NOTO_DIR=/path/noto-emoji python3 transparency.py
    python3 transparency.py table                            # tables of README-ATTACKS.md

Images: with an alpha channel, at least 128x128 pixels and some fully
transparent pixel; repeated images (same pixels) are counted once. The
OpenMoji releases are palette PNG with a transparent index: they are
converted to RGBA (the same pixels), the format in which a message is hidden
in the transparent pixels.
"""
from common import *
import zlib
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

OPENMOJI_DIR = os.environ.get("OPENMOJI_DIR", "openmoji")
NOTO_DIR = os.environ.get("NOTO_DIR", "noto-emoji")
SETS = ["openmoji-color", "openmoji-black", "noto"]

def covers():
    L = [(f"openmoji-{v}", f) for v in ("color", "black")
         for f in sorted(glob.glob(os.path.join(OPENMOJI_DIR, v, "*.png")))]
    L += [("noto", f) for f in sorted(glob.glob(os.path.join(NOTO_DIR, "png", "512", "*.png")))]
    for s in SETS:
        if not any(x == s for x, _ in L):
            sys.exit(f"no images of {s}: check OPENMOJI_DIR and NOTO_DIR")
    return L

def _load(f):
    try:
        im = Image.open(f)
        if im.mode == "P" and "transparency" in im.info:
            im = im.convert("RGBA")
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

def job(a):
    src, f = a
    A = _load(f)
    if A is None:
        return []
    key = zlib.crc32(A.tobytes()) ^ (A.shape[0] << 16) ^ A.shape[1]
    rows = []
    for i, (cond, fn) in enumerate(CONDS.items()):
        rng = np.random.RandomState((zlib.crc32(f.encode()) + i) % 2**31)
        S = fn(A, rng)
        r = attacks.transparency_check(S)
        row = [src, f, key, cond, A.shape[1], A.shape[0], r["transparent"], r["color"] is not None,
               round(r["random"]["value"], 4), round(r["noise"]["value"], 4), round(r["alpha"]["value"], 4),
               int(r["random"]["found"]), int(r["noise"]["found"]), int(r["alpha"]["found"]),
               len(r["messages"]), int(r["found"])]
        if cond in ("cover", "RGB-lsbr-040"):
            row += [_lsbr(S, False), _lsbr(S, True)]
        else:
            row += ["", ""]
        rows.append(row)
    return rows

HEADER = ["set", "file", "key", "cond", "width", "height", "transparent", "constant",
          "random", "noise", "alpha", "random_found", "noise_found", "alpha_found",
          "messages", "found", "lsbr_all", "lsbr_masked"]

def run():
    with Pool(WORKERS) as pool:
        jobs = list(covers())
        rows = [r for rs in progress(pool.imap(job, jobs, chunksize=4), len(jobs), "transparency") for r in rs]
    seen, out = set(), []
    for r in rows:              # repeated images: the first file
        if r[3] == "cover":
            if (r[0], r[2]) in seen:
                continue
            seen.add((r[0], r[2]))
        out.append(r)
    keep = {r[1] for r in out if r[3] == "cover"}
    write_csv("transparency.csv", HEADER, [r for r in out if r[1] in keep])

def _pct(k, n):
    return f"{100*k/max(n, 1):.1f}%"

def table():
    allrows = read_csv("transparency.csv")
    conds = list(CONDS)
    for name in SETS + ["all"]:
        rows = allrows if name == "all" else [r for r in allrows if r["set"] == name]
        covers_ = [r for r in rows if r["cond"] == "cover"]
        n = len(covers_)
        if not n:
            continue
        const = sum(r["constant"] == "True" for r in covers_)
        print(f"\n## Transparent pixels and alpha channel: {name} ({n} images, "
              f"{_pct(const, n)} with a constant color in the transparent pixels)")
        print("| Images | Random bytes | LSB noise (transparent) | LSB noise (alpha) | Text or file | Detected |")
        print("|---|---|---|---|---|---|")
        for c in conds:
            R = [r for r in rows if r["cond"] == c]
            if not R:
                continue
            cnt = lambda k: sum(int(r[k]) > 0 for r in R)
            print(f"| {c} | {_pct(cnt('random_found'), len(R))} | {_pct(cnt('noise_found'), len(R))} | "
                  f"{_pct(cnt('alpha_found'), len(R))} | {_pct(cnt('messages'), len(R))} | "
                  f"{_pct(cnt('found'), len(R))} |")
        print("\n| Statistic | Threshold | Covers: maximum | 99th percentile |\n|---|---|---|---|")
        for k, th in [("random", attacks.TRANSPARENT_RANDOM), ("noise", attacks.TRANSPARENT_NOISE),
                      ("alpha", attacks.ALPHA_NOISE)]:
            v = np.array([float(r[k]) for r in covers_])
            print(f"| {k} | {th} | {v.max():.3f} | {np.percentile(v, 99):.3f} |")
        print("\nLSB replacement (WS and AUMP) with and without the transparent pixels")
        print("| Images | Hidden data found, all pixels | Hidden data found, without transparent pixels | No verdict (all / without) |")
        print("|---|---|---|---|")
        for c in ["cover", "RGB-lsbr-040"]:
            R = [r for r in rows if r["cond"] == c]
            sc = lambda k, v: sum(r[k] == v for r in R)
            print(f"| {c} | {_pct(sc('lsbr_all', 'stego'), len(R))} | {_pct(sc('lsbr_masked', 'stego'), len(R))} | "
                  f"{_pct(sc('lsbr_all', 'unreliable'), len(R))} / {_pct(sc('lsbr_masked', 'unreliable'), len(R))} |")
    print("\n## Covers with hidden data found")
    for r in allrows:
        if r["cond"] == "cover" and int(r["found"]):
            print(f"| {r['set']} | {r['file']} | random {r['random']} noise {r['noise']} alpha {r['alpha']} messages {r['messages']} |")

if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    else:
        run()
