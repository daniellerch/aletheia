"""±1 embedding in synthetic images: synthetic-check (attacks.synthetic_check)
on OpenMoji 17.0.0 (OPENMOJI_DIR: the directories color and black of the
618x618 PNG releases), on Noto Emoji v2.051 (NOTO_DIR: the repository, with
the 512x512 PNG images in png/512) and on the covers of the LSB sets
(photographs, which must get no verdict). The stegos are made in memory with
fixed seeds: LSB matching, LSB matching in the blue channel only, and on a
sample of the synthetic images of each emoji set HILL and S-UNIWARD,
simulated per channel with the optimal change probabilities.

    OPENMOJI_DIR=/path/openmoji NOTO_DIR=/path/noto-emoji python3 synthetic.py
    python3 synthetic.py photo-attacks               # qim-check and jpeg-compatibility
    python3 synthetic.py validate                    # gate on images not used to choose it
    python3 synthetic.py table                       # tables of README-ATTACKS.md

photo-attacks: qim_check and jpeg_compatibility without their test for
synthetic images, on the covers of the adaptive sample (synthetic.csv), to
measure the false positives that test avoids.

validate: synthetic-check on covers not used to choose the thresholds of the
gate (those of the many flat colors were chosen on Noto Emoji and the covers
of the LSB sets): photographs that must not be taken as synthetic (1100 TIFF
color images of ALASKA v2, a selection disjoint from the ALASKA images of
the LSB sets, downloaded to ALASKA_DIR; the 3851 originals of FODB,
FODB_DIR) and the PNG images of SYSTEM_IMAGES (icons, logos, screenshots and
diagrams of a Linux system, for example /usr/share), where the images taken
as synthetic only by the many flat colors are counted apart.

Images with at least 128x128 opaque pixels; palette images are converted to
RGB or RGBA, as synthetic-check does; repeated images (same pixels) are
counted once.
"""
from common import *
import zlib
from multiprocessing import Pool
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve
from aletheialib import attacks

OPENMOJI_DIR = os.environ.get("OPENMOJI_DIR", "openmoji")
NOTO_DIR = os.environ.get("NOTO_DIR", "noto-emoji")
ADAPTIVE_SETS = ["openmoji-color", "noto"]
LSBM_RATES = [0.05, 0.10, 0.20, 0.40, 1.00]
ADAPTIVE_PAYLOADS = [0.05, 0.10, 0.20, 0.40]
ADAPTIVE_SAMPLE = int(os.environ.get("ADAPTIVE_SAMPLE", "150"))    # per set


# {{{ embedding
def _color(A):
    """ (color channels HxWxC, alpha or None) """
    if A.ndim == 2:
        return A[..., None], None
    if A.shape[2] in (2, 4):
        return A[..., :-1], A[..., -1]
    return A, None

def _join(C, alpha, A):
    if alpha is None:
        return C[..., 0] if A.ndim == 2 else C
    return np.dstack([C, alpha])

def lsbm(A, rate, rng, channels=None):
    """ LSB matching in the color channels (a fraction `rate` of the values
        carries a message bit), all of them or only `channels` """
    C, alpha = _color(A)
    C = C.copy()
    ch = range(C.shape[2]) if channels is None else channels
    for c in ch:
        C[..., c] = embed_lsb(C[..., c], rate, rng, matching=True)
    return _join(C, alpha, A)

# HILL: B. Li, M. Wang, J. Huang and X. Li, "A new cost function for spatial
# image steganography", ICIP 2014. S-UNIWARD: V. Holub, J. Fridrich and
# T. Denemark, "Universal distortion function for steganography in an
# arbitrary domain", EURASIP JIS 2014.
WET = 1e10
KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], float) / 4

def hill_cost(x):
    R = np.abs(fftconvolve(np.pad(x, 1, "symmetric"), KB, "valid"))
    return uniform_filter(1.0 / (uniform_filter(R, 3, mode="reflect") + 1e-10), 15, mode="reflect")

HPDF = np.array([-0.0544158422, 0.3128715909, -0.6756307363, 0.5853546837,
                 0.0158291053, -0.2840155430, -0.0004724846, 0.1287474266,
                 0.0173693010, -0.0440882539, -0.0139810279, 0.0087460940,
                 0.0048703530, -0.0003917404, -0.0006754494, -0.0001174768])
LPDF = HPDF[::-1] * np.array([-1 if i % 2 else 1 for i in range(16)])
UNIWARD_FILTERS = [np.outer(LPDF, HPDF), np.outer(HPDF, LPDF), np.outer(HPDF, HPDF)]

def suniward_cost(x):
    k, l = x.shape
    xp = np.pad(x, 16, "symmetric")
    rho = np.zeros((k, l))
    for F in UNIWARD_FILTERS:
        R = fftconvolve(xp, F, "same")
        Xc = np.roll(fftconvolve(1.0 / (np.abs(R) + 1.0), np.rot90(np.abs(F), 2), "same"), (1, 1), axis=(0, 1))
        rho += Xc[16:16+k, 16:16+l]
    return rho

def _entropy(pp, pm):
    P = np.concatenate([(1-pp-pm).ravel(), pp.ravel(), pm.ravel()])
    P = P[(P > 1e-16) & (P < 1-1e-16)]
    return -(P*np.log2(P)).sum()

def _probs(lam, rp, rm):
    ep, em = np.exp(-lam*rp), np.exp(-lam*rm)
    return ep/(1+ep+em), em/(1+ep+em)

def _simulate(x, rho, wet, payload, rng):
    """ ±1 changes with the probabilities that carry `payload` bits per
        value with the least total cost """
    rp = np.where(wet | (x == 255), WET, np.minimum(rho, WET))
    rm = np.where(wet | (x == 0), WET, np.minimum(rho, WET))
    m = payload * (~wet).sum()
    lo, hi = 0.0, 1e3
    while _entropy(*_probs(hi, rp, rm)) > m and hi < 1e12:
        hi *= 2
    for _ in range(60):
        lam = (lo+hi)/2
        lo, hi = (lam, hi) if _entropy(*_probs(lam, rp, rm)) > m else (lo, lam)
    pp, pm = _probs((lo+hi)/2, rp, rm)
    r = rng.random_sample(x.shape)
    y = x.astype(np.int16)
    y[r < pp] += 1
    y[(r >= pp) & (r < pp+pm)] -= 1
    return y.astype(np.uint8)

def adaptive(A, cost, payload, rng):
    """ Adaptive embedding per channel; the transparent pixels are wet """
    C, alpha = _color(A)
    C = C.copy()
    wet = np.zeros(C.shape[:2], bool) if alpha is None else alpha != 255
    for c in range(C.shape[2]):
        C[..., c] = _simulate(C[..., c], cost(C[..., c].astype(np.float64)), wet, payload, rng)
    return _join(C, alpha, A)
# }}}


def _conds(adaptive_too, color):
    c = [("cover", lambda A, r: A)]
    c += [(f"lsbm{int(100*p):03d}", lambda A, r, p=p: lsbm(A, p, r)) for p in LSBM_RATES]
    if color:
        c.append(("blue010", lambda A, r: lsbm(A, 0.10, r, [2])))
    if adaptive_too:
        for name, cost in (("hill", hill_cost), ("suniward", suniward_cost)):
            c += [(f"{name}{int(100*p):03d}", lambda A, r, p=p, cost=cost: adaptive(A, cost, p, r))
                  for p in ADAPTIVE_PAYLOADS]
    return c

def _load(f):
    try:
        im = Image.open(f)
        if im.mode == "P":          # as synthetic-check reads them
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        if im.mode not in ("L", "LA", "RGB", "RGBA"):
            return None
        A = np.asarray(im).copy()
    except Exception:
        return None
    return A

def job(a):
    src, f, adaptive_too = a
    A = _load(f)
    if A is None:
        return []
    r = attacks.synthetic_check(A)
    if r["verdict"] in ("not-8-bit", "too-small"):
        return []
    key = zlib.crc32(A.tobytes()) ^ (A.shape[0] << 16) ^ A.shape[1]
    color = _color(A)[0].shape[2] == 3
    if src.startswith("photo-"):
        conds = [("cover", lambda A, r: A), ("lsbm100", lambda A, r: lsbm(A, 1.0, r))]
    else:
        conds = _conds(adaptive_too, color)
    rows = []
    for i, (cond, fn) in enumerate(conds):
        rng = np.random.RandomState((zlib.crc32(f.encode()) + i) % 2**31)
        S = fn(A, rng)
        r = attacks.synthetic_check(S)
        rows.append([src, f, key, cond, r["channels"], r["verdict"], r.get("measure", ""),
                     r.get("channel", ""), round(r["value"], 5) if "value" in r else ""])
    return rows

HEADER = ["set", "file", "key", "cond", "channels", "verdict", "measure", "channel", "value"]

def images():
    L = []
    for v in ("color", "black"):
        L += [(f"openmoji-{v}", f) for f in sorted(glob.glob(os.path.join(OPENMOJI_DIR, v, "*.png")))]
    L += [("noto", f) for f in sorted(glob.glob(os.path.join(NOTO_DIR, "png", "512", "*.png")))]
    for s in ("openmoji-color", "openmoji-black", "noto"):
        if not any(x == s for x, _ in L):
            sys.exit(f"no images of {s}: check OPENMOJI_DIR and NOTO_DIR")
    for ds in LSB_SETS:
        L += [(f"photo-{ds}", f) for f in sorted(glob.glob(f"{E}/{ds}/cover/*"))]
    return L

def _synthetic_key(f):
    A = _load(f)
    if A is None:
        return None
    r = attacks.synthetic_check(A)
    if r["verdict"] not in ("stego", "cover", "few-flat"):
        return None
    return zlib.crc32(A.tobytes()) ^ (A.shape[0] << 16) ^ A.shape[1]

def run():
    L = images()
    # adaptive embedding: a sample of the different synthetic images of each set
    sample = set()
    for s in ADAPTIVE_SETS:
        files = [f for x, f in L if x == s]
        with Pool(WORKERS) as pool:
            keys = list(progress(pool.imap(_synthetic_key, files, chunksize=4), len(files), f"{s} keys"))
        first = {}
        for f, k in zip(files, keys):
            if k is not None and k not in first:
                first[k] = f
        cand = sorted(first.values())
        sample |= set(np.random.RandomState(0).choice(cand, min(ADAPTIVE_SAMPLE, len(cand)), replace=False))
    with Pool(WORKERS) as pool:
        jobs = [(s, f, f in sample) for s, f in L]
        rows = [r for rs in progress(pool.imap(job, jobs, chunksize=2), len(jobs), "synthetic") for r in rs]
    seen, keep = set(), set()
    for r in rows:              # repeated images: the first file
        if r[3] == "cover" and (r[0], r[2]) not in seen:
            seen.add((r[0], r[2])); keep.add(r[1])
    write_csv("synthetic.csv", HEADER, [r for r in rows if r[1] in keep])

def _photo_attacks(f):
    A = _load(f)
    C = _color(A)[0]
    C = C[..., 0] if C.shape[2] == 1 else C
    q = attacks.qim_check(C, synthetic=False)["verdict"]
    j = attacks.jpeg_compatibility(C, synthetic=False)["verdict"]
    return [f, q, j]

def photo_attacks():
    rows = read_csv("synthetic.csv")
    files = sorted({r["file"] for r in rows if r["cond"].startswith("hill")})
    with Pool(WORKERS) as pool:
        out = list(progress(pool.imap(_photo_attacks, files, chunksize=2), len(files), "photo attacks"))
    write_csv("synthetic_photo_attacks.csv", ["file", "qim", "jpeg_compatibility"], out)

SYSTEM_IMAGES = os.environ.get("SYSTEM_IMAGES")
FODB_DIR = os.environ.get("FODB_DIR")

def _validate(a):
    src, f = a
    A = _load(f)
    if A is None:
        return None
    r = attacks.synthetic_check(A)
    if r["verdict"] in ("too-small", "not-8-bit"):
        return None
    # "flat" is only measured when the other ways of the gate fail
    flat_only = r["verdict"] in ("stego", "cover", "few-flat") and "flat" in r
    return [src, f, r["verdict"], int(flat_only), r.get("measure", ""), r.get("channel", ""), r.get("value", "")]

def validate():
    import prepare
    prepare.download_alaska()
    L = [("alaska-color", f"{ALASKA_DIR}/ALASKA_v2_TIFF_512_COLOR/{i:05d}.tif")
         for i in prepare.alaska_ids()["alaskacolor"]]
    L = [(s, f) for s, f in L if os.path.exists(f)]
    if FODB_DIR:
        L += [("fodb", f) for f in sorted(glob.glob(os.path.join(FODB_DIR, "D*", "orig", "*.jpg")))]
    if SYSTEM_IMAGES:
        # os.walk does not follow links to directories (a loop never ends)
        L += [("system", os.path.join(d, n)) for d, _, ns in sorted(os.walk(SYSTEM_IMAGES))
              for n in sorted(ns) if n.lower().endswith(".png") and os.path.isfile(os.path.join(d, n))]
    print(f"validate: {len(L)} images", file=sys.stderr, flush=True)
    with Pool(WORKERS) as pool:
        rows = [r for r in progress(pool.imap(_validate, L, chunksize=4), len(L), "validate") if r]
    write_csv("synthetic_validate.csv", ["set", "file", "verdict", "flat_only", "measure", "channel", "value"], rows)

def table_validate():
    try:
        rows = read_csv("synthetic_validate.csv")
    except FileNotFoundError:
        return
    print("\n## Images not used to choose the gate (covers)")
    print("| Set | Images | Synthetic | Only by the many flat colors | Hidden data found |\n|---|---|---|---|---|")
    for s in dict.fromkeys(r["set"] for r in rows):
        R = [r for r in rows if r["set"] == s]
        syn = [r for r in R if r["verdict"] in ("stego", "cover", "few-flat")]
        flat = [r for r in syn if r["flat_only"] == "1"]
        print(f"| {s} | {len(R)} | {len(syn)} ({100*len(syn)/max(len(R), 1):.1f}%) | {len(flat)} "
              f"(hidden data found: {sum(r['verdict'] == 'stego' for r in flat)}) | "
              f"{sum(r['verdict'] == 'stego' for r in syn)} |")

def table():
    rows = read_csv("synthetic.csv")
    sets = list(dict.fromkeys(r["set"] for r in rows))
    synthetic = lambda r: r["verdict"] in ("stego", "cover", "few-flat")
    print("\n## Synthetic images: gate (images taken as synthetic)")
    print("| Set | Images | Synthetic (covers) | Synthetic (LSB matching 1.00) |\n|---|---|---|---|")
    for s in sets:
        C = [r for r in rows if r["set"] == s and r["cond"] == "cover"]
        S = [r for r in rows if r["set"] == s and r["cond"] == "lsbm100"]
        print(f"| {s} | {len(C)} | {sum(map(synthetic, C))} ({100*sum(map(synthetic, C))/max(len(C), 1):.1f}%) | "
              f"{sum(map(synthetic, S))} ({100*sum(map(synthetic, S))/max(len(S), 1):.1f}%) |")
    print("\n## Hidden data found, of the images taken as synthetic")
    for s in sets:
        if s.startswith("photo-"):
            continue
        conds = list(dict.fromkeys(r["cond"] for r in rows if r["set"] == s))
        print(f"\n{s}")
        print("| Images | Synthetic | Few flat areas | Hidden data found |\n|---|---|---|---|")
        for c in conds:
            R = [r for r in rows if r["set"] == s and r["cond"] == c and synthetic(r)]
            st = sum(r["verdict"] == "stego" for r in R)
            ff = sum(r["verdict"] == "few-flat" for r in R)
            print(f"| {c} | {len(R)} | {ff} | {st} ({100*st/max(len(R), 1):.1f}%) |")
    print("\n## False positives (covers)")
    for r in rows:
        if r["cond"] == "cover" and r["verdict"] == "stego":
            print(f"| {r['set']} | {r['file']} | {r['measure']} {r['channel']} {r['value']} |")
    try:
        P = read_csv("synthetic_photo_attacks.csv")
        print(f"\n## qim-check and jpeg-compatibility without the test for synthetic images ({len(P)} synthetic covers)")
        for k in ("qim", "jpeg_compatibility"):
            print(k, {v: sum(r[k] == v for r in P) for v in sorted({r[k] for r in P})})
    except FileNotFoundError:
        pass
    for s in ADAPTIVE_SETS:
        print(f"\n## By measure ({s}, LSB matching)")
        for c in ["cover"] + [f"lsbm{int(100*p):03d}" for p in LSBM_RATES] + ["blue010"]:
            R = [r for r in rows if r["set"] == s and r["cond"] == c and r["verdict"] == "stego"]
            cnt = {m: sum(r["measure"] == m for r in R) for m in attacks.SYNTHETIC_THRESHOLDS}
            print(c, cnt)
    table_validate()

if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    elif sys.argv[1:] == ["photo-attacks"]:
        photo_attacks()
    elif sys.argv[1:] == ["validate"]:
        validate()
    else:
        run()
