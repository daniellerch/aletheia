"""Robust steganography: qim-check on the covers of the LSB sets (see
prepare.py) and on the same images with a message embedded by the QIM
simulators of stegosim.py, and qim-check on ALASKA2 JPEG images with the JPEG
QIM simulators. The stegos are made in memory with fixed seeds.

    python3 qim.py            # runs the measurements (qim.csv, qim_jpeg.csv)
    python3 qim.py SET...     # measures again these sets of qim.csv
    python3 qim.py recompressed   # stegos saved as JPEG (qim_recomp.csv)
    python3 qim.py survival   # BER of their message (qim_survival.csv)
    python3 qim.py table      # prints the tables of README-ATTACKS.md

The covers of the LSB sets are written by prepare.py; the ones missing are
made here with the same functions. ALASKA2 JPEG: the original JPEG files of
the alaskajpg set (ALASKA_DIR).
"""
from common import *
from multiprocessing import Pool
from PIL import Image
from aletheialib import attacks, stegosim as S
from aletheialib import octave_interface

# (condition, simulator, payload, delta)
SPATIAL_CONDS = [("cover", None, 0, None)] + \
    [(f"{sim}-{int(p*100):03d}", sim, p, None) for sim in
     ["qim-dct", "qim-dct-dither", "dc-qim-dct", "stdm-dct", "qim-dwt"] for p in (0.10, 0.40)] + \
    [(f"{sim}-040-d{d}", sim, 0.40, d) for sim in ["qim-dct", "qim-dct-dither"] for d in (8, 24)]
# The same, cropped by 0 to 7 pixels at the top and at the left (not both 0):
# the grid of the embedding (8x8 or of the wavelet) is no longer the one of
# the image
CROP_CONDS = [("crop-" + c, sim, p, d) for c, sim, p, d in SPATIAL_CONDS
              if c in ("cover", "qim-dct-040", "qim-dct-dither-040", "dc-qim-dct-040", "stdm-dct-040", "qim-dwt-040")]
JPEG_CONDS = [("cover", None, 0, None)] + \
    [(f"{sim}-{int(p*100):03d}", sim, p, None) for sim in
     ["qim-jpeg", "qim-jpeg-dither", "dc-qim-jpeg", "stdm-jpeg"] for p in (0.10, 0.40)] + \
    [("qim-jpeg-040-d8", "qim-jpeg", 0.40, 8)]

# Robust scenario: the cover and the spatial stegos saved as JPEG with these
# qualities, and qim-check on the JPEG file
RECOMP_CONDS = [c for c in SPATIAL_CONDS if c[0] in
                ("cover", "qim-dct-010", "qim-dct-040", "qim-dct-dither-040", "dc-qim-dct-040",
                 "stdm-dct-040", "qim-dwt-040")]
RECOMP_QUALITIES = (95, 90, 75)
RECOMP_SETS = [ds for ds in LSB_SETS if ds != "alaskajpg"]
# The message survives the compression if less than this fraction of its bits
# is read wrong (qim.py survival)
SURVIVAL_BER = 0.10

def spatial_delta(sim, delta):
    return delta or (S.STDM_DELTA if sim == "stdm-dct" else S.QIM_DELTA)

def spatial_embed(sim, Y, payload, delta, rng):
    """ Stego luminance and key (positions, bits, dither...) """
    delta = spatial_delta(sim, delta)
    if sim == "qim-dct":
        return S.qim_dct_embed(Y, payload, delta, False, 1.0, rng)
    if sim == "qim-dct-dither":
        return S.qim_dct_embed(Y, payload, delta, True, 1.0, rng)
    if sim == "dc-qim-dct":
        return S.qim_dct_embed(Y, payload, delta, True, S.DC_QIM_ALPHA, rng)
    if sim == "stdm-dct":
        return S.stdm_dct_embed(Y, payload, delta, rng)
    return S.qim_dwt_embed(Y, payload, delta, rng)

def spatial_stego(sim, Y, payload, delta, rng):
    return spatial_embed(sim, Y, payload, delta, rng)[0]

def spatial_ber(sim, Y, key, delta):
    """ Fraction of the bits of the message read wrong from the luminance Y """
    delta = spatial_delta(sim, delta)
    if sim == "qim-dwt":
        x = np.concatenate([d.reshape(-1) for d in S.dwt_detail(Y)[0]])[key["pos"]]
    elif sim == "stdm-dct":
        V = S.qim_dct_coefficients(Y).reshape(-1, len(S.QIM_DCT_BAND))
        x = np.sum(V[key["pos"]]*key["U"], axis=1)
    else:
        x = S.qim_dct_coefficients(Y)[key["pos"]]
    return float(np.mean(S.qim_decode(x, delta, key.get("dither", 0.0)) != key["bits"]))

def jpeg_stego(sim, C, payload, delta, rng):
    if sim == "qim-jpeg":
        return S.qim_jpeg_embed(C, payload, delta or S.QIM_JPEG_DELTA, False, 1.0, rng)[0]
    if sim == "qim-jpeg-dither":
        return S.qim_jpeg_embed(C, payload, delta or S.QIM_JPEG_DELTA, True, 1.0, rng)[0]
    if sim == "dc-qim-jpeg":
        return S.qim_jpeg_embed(C, payload, delta or S.DC_QIM_JPEG_DELTA, True, S.DC_QIM_ALPHA, rng)[0]
    return S.stdm_jpeg_embed(C, payload, delta or S.STDM_JPEG_DELTA, rng)[0]

def spatial_one(args):
    ds, path, seed = args
    I = np.array(Image.open(path))
    X = I.astype(np.float64)
    Y = X if X.ndim == 2 else 0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2]
    rows = []
    for k, (cond, sim, p, d) in enumerate(SPATIAL_CONDS + CROP_CONDS):
        rng = np.random.default_rng(seed*100+k)
        J = I if sim is None else S._qim_write(X, Y, spatial_stego(sim, Y, p, d, rng))
        crop = (0, 0)
        if cond.startswith("crop-"):
            while crop == (0, 0):
                crop = tuple(int(v) for v in rng.integers(0, 8, 2))
            J = J[crop[0]:, crop[1]:]
        r = attacks.qim_check(J)
        jv = r["jpeg"]["verdict"] if r["jpeg"] else ""
        rows.append([ds, os.path.basename(path), cond, f"{r['score']:.2f}", r["verdict"], r["domain"],
                     f"{r['delta']:g}", int(r["lattice"]), jv] +
                    [f"{r['scores'][d]:.2f}" for d in ("dct", "dwt2", "dwt3")] +
                    [f"{r['dc']:.2f}", f"{r['chroma']:.2f}", f"{crop[0]}-{crop[1]}",
                     f"{r['offset'][0]}-{r['offset'][1]}"])
    return rows

def jpeg_one(args):
    path, seed = args
    from aletheialib.utils import jpeg_quality
    C = np.asarray(octave_interface._jpeg_luma_many([path])[0], dtype=np.float64)
    q = jpeg_quality(path, default=0)
    rows = []
    for k, (cond, sim, p, d) in enumerate(JPEG_CONDS):
        Cs = C if sim is None else jpeg_stego(sim, C, p, d, np.random.default_rng(seed*100+k))
        r = attacks.qim_check_coefficients(Cs)
        rows.append([os.path.basename(path), q, cond, f"{r['score']:.2f}", r["verdict"], r["delta"] or ""])
    return rows

def recomp_one(args):
    import tempfile, shutil
    ds, path, seed = args
    I = np.array(Image.open(path))
    X = I.astype(np.float64)
    Y = X if X.ndim == 2 else 0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2]
    tmp = tempfile.mkdtemp()
    names = []
    for k, (cond, sim, p, d) in enumerate(RECOMP_CONDS):
        J = I if sim is None else S._qim_write(X, Y, spatial_stego(sim, Y, p, d, np.random.default_rng(seed*100+k)))
        for q in RECOMP_QUALITIES:
            f = f"{tmp}/{cond}_{q}.jpg"
            Image.fromarray(J).save(f, quality=q)
            names.append((cond, q, f))
    Cs = octave_interface._jpeg_luma_many([f for _, _, f in names])
    shutil.rmtree(tmp)
    rows = []
    for (cond, q, _), C in zip(names, Cs):
        r = attacks.qim_check_coefficients(np.asarray(C, dtype=np.float64))
        rows.append([ds, os.path.basename(path), cond, q, f"{r['score']:.2f}", r["verdict"], r["delta"] or ""])
    return rows

def survival_one(args):
    """ BER of the message of each stego of recomp_one() (same seeds) after
        saving it as JPEG; the cover has no message """
    import io
    ds, path, seed = args
    I = np.array(Image.open(path))
    X = I.astype(np.float64)
    Y = X if X.ndim == 2 else 0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2]
    rows = []
    for k, (cond, sim, p, d) in enumerate(RECOMP_CONDS):
        if sim is None:
            continue
        Ys, key = spatial_embed(sim, Y, p, d, np.random.default_rng(seed*100+k))
        J = S._qim_write(X, Y, Ys)
        for q in RECOMP_QUALITIES:
            b = io.BytesIO()
            Image.fromarray(J).save(b, format="JPEG", quality=q)
            Z = np.asarray(Image.open(b)).astype(np.float64)
            Z = Z if Z.ndim == 2 else 0.299*Z[:,:,0] + 0.587*Z[:,:,1] + 0.114*Z[:,:,2]
            rows.append([ds, os.path.basename(path), cond, q, f"{spatial_ber(sim, Z, key, d):.4f}"])
    return rows

def run_survival(n=None):
    seeds = {ds: 950000 + 10000*i for i, ds in enumerate(RECOMP_SETS)}
    rows = []
    with Pool(WORKERS) as pool:
        for ds in RECOMP_SETS:
            jobs = [(ds, f, seeds[ds]+i) for i, f in enumerate(covers(ds)[:n])]
            rows += [r for res in progress(pool.imap_unordered(survival_one, jobs, chunksize=4), len(jobs), ds) for r in res]
            write_csv("qim_survival.csv", ["set", "image", "cond", "quality", "ber"], rows)
            print(ds, "done", flush=True)

def run_recompressed(n=None):
    seeds = {ds: 950000 + 10000*i for i, ds in enumerate(RECOMP_SETS)}
    rows = []
    with Pool(WORKERS) as pool:
        for ds in RECOMP_SETS:
            jobs = [(ds, f, seeds[ds]+i) for i, f in enumerate(covers(ds)[:n])]
            rows += [r for res in progress(pool.imap_unordered(recomp_one, jobs, chunksize=2), len(jobs), ds) for r in res]
            write_csv("qim_recomp.csv", ["set", "image", "cond", "quality", "score", "verdict", "delta"], rows)
            print(ds, "done", flush=True)

def covers(ds):
    """ The covers of an LSB set, made with the functions of prepare.py if
        they are not there yet """
    d = f"{E}/{ds}/cover"
    files = sorted(glob.glob(f"{d}/*.png"))
    if len(files) >= 1000:
        return files
    import prepare
    os.makedirs(d, exist_ok=True)
    gen = {"boss": prepare.boss_images, "bows2": prepare.bows2_images,
           "alaskagray": lambda: prepare.alaska_images("alaskagray"),
           "alaskajpg": lambda: prepare.alaska_images("alaskajpg"),
           "div2klsb": lambda: prepare.zip_images([DIV2K_TRAIN_ZIP, DIV2K_ZIP], 1),
           "clicmobile": lambda: prepare.zip_images([os.path.join(CLIC_DIR, z) for z in prepare.CLIC_ZIPS["clicmobile"]], 3),
           "clicpro": lambda: prepare.zip_images([os.path.join(CLIC_DIR, z) for z in prepare.CLIC_ZIPS["clicpro"]], 4)}[ds]
    for name, I in gen():
        if not os.path.exists(f"{d}/{name}"):
            Image.fromarray(I).save(f"{d}/{name}")
    return sorted(glob.glob(f"{d}/*.png"))

COLUMNS = ["set", "image", "cond", "score", "verdict", "domain", "delta",
           "lattice", "jpeg", "dct", "dwt2", "dwt3", "dc", "chroma", "crop", "offset"]

def run(sets=None):
    import prepare
    prepare.download_alaska()
    seeds = {ds: 900000 + 10000*i for i, ds in enumerate(LSB_SETS)}
    rows = [] if not sets else \
        [[x.get(c, "") for c in COLUMNS] for x in read_csv("qim.csv") if x["set"] not in sets]
    with Pool(WORKERS) as pool:
        for ds in sets or LSB_SETS:
            jobs = [(ds, f, seeds[ds]+i) for i, f in enumerate(covers(ds))]
            rows += [r for res in progress(pool.imap_unordered(spatial_one, jobs, chunksize=4), len(jobs), ds) for r in res]
            write_csv("qim.csv", COLUMNS, rows)
            print(ds, "done", flush=True)
        if sets:
            return
        src, ext, _ = prepare.ALASKA_SOURCES["alaskajpg"]
        jpgs = [f"{ALASKA_DIR}/{src}/{i:05d}{ext}" for i in prepare.alaska_ids()["alaskajpg"]]
        jpgs = [f for f in jpgs if os.path.exists(f)][:1000]
        jobs = [(f, 990000+i) for i, f in enumerate(jpgs)]
        jrows = [r for res in progress(pool.imap_unordered(jpeg_one, jobs, chunksize=4), len(jobs), "alaska jpeg")
                 for r in res]
    write_csv("qim_jpeg.csv", ["image", "quality", "cond", "score", "verdict", "delta"], jrows)

def verdict(x):
    """ Verdict of a row of qim.csv with the thresholds of attacks.py """
    if float(x["dct"]) <= attacks.QIM_THRESHOLD and \
       max(float(x["dwt2"]), float(x["dwt3"])) <= attacks.QIM_WAVELET_THRESHOLD:
        return "cover"
    jpeg = float(x["dc"]) > attacks.QIM_JPEG_DC or float(x["chroma"] or 0) > attacks.QIM_JPEG_CHROMA
    fits_no_jpeg = x["jpeg"] == "no-jpeg" and \
        (x["domain"] == "dct" or float(x["delta"]) >= attacks.QIM_JPEG_WAVELET_DELTA)
    if jpeg and not fits_no_jpeg:
        return "jpeg"
    return "stego"

def detected(x):
    """ Reported as stego by qim-check or, for an image that comes from a
        JPEG, by the JPEG compatibility attack """
    return verdict(x) == "stego" or (verdict(x) == "jpeg" and x["jpeg"] == "stego")

def pct(rows, ok):
    return f"{100*sum(1 for r in rows if ok(r))/max(1, len(rows)):.1f}%"

def table():
    rows = read_csv("qim.csv")
    names = {"boss": "BOSSbase", "bows2": "BOWS2", "alaskagray": "ALASKA2 TIFF", "div2klsb": "DIV2K",
             "alaskajpg": "ALASKA2 JPEG", "clicmobile": "CLIC mobile", "clicpro": "CLIC professional"}
    conds = [c for c, *_ in SPATIAL_CONDS + CROP_CONDS]
    print("Detection (% reported as stego by qim-check or, if it comes from a JPEG, by jpeg-compatibility;"
          " covers: % not reported as stego)\n")
    print("| Set | " + " | ".join(conds) + " |")
    print("|" + "---|"*(len(conds)+1))
    for ds in LSB_SETS:
        r = [x for x in rows if x["set"] == ds]
        cells = []
        for c in conds:
            rc = [x for x in r if x["cond"] == c]
            cells.append(pct(rc, (lambda x: not detected(x)) if c.endswith("cover") else detected))
        print(f"| {names[ds]} | " + " | ".join(cells) + " |")
    print("\nCrops: the grid found is the one of the embedding (% of the stegos detected in that domain)\n")
    period = {"dct": 8, "dwt2": 4, "dwt3": 8}
    def right(x):
        P = period[x["domain"]]
        return tuple((P-int(v)) % P for v in x["crop"].split("-")) == tuple(int(v) for v in x["offset"].split("-"))
    for c, *_ in CROP_CONDS[1:]:
        for d in ("dct", "dwt2"):
            rc = [x for x in rows if x["cond"] == c and verdict(x) == "stego" and x["domain"] == d]
            if rc:
                print(f"| {c} | {d} | {len(rc)} | {pct(rc, right)} |")
    print("\nIdentified as a lattice of plain QIM (% of the stegos detected)\n")
    for c in conds[1:]:
        rc = [x for x in rows if x["cond"] == c and verdict(x) == "stego" and not x["jpeg"]]
        print(f"| {c} | {pct(rc, lambda x: x['lattice'] == '1')} |")
    print("\nRecognized as coming from a JPEG (verdict 'jpeg'), per set and condition\n")
    print("| Set | " + " | ".join(conds) + " |")
    for ds in LSB_SETS:
        r = [x for x in rows if x["set"] == ds]
        print(f"| {names[ds]} | " + " | ".join(pct([x for x in r if x["cond"] == c], lambda x: verdict(x) == "jpeg")
                                             for c in conds) + " |")
    print("\nImages recognized as coming from a JPEG: result of jpeg-compatibility\n")
    for c in conds:
        rc = [x for x in rows if x["cond"] == c and verdict(x) == "jpeg"]
        print(f"| {c} | {len(rc)} | stego {pct(rc, lambda x: x['jpeg'] == 'stego')} | "
              f"cover {pct(rc, lambda x: x['jpeg'] == 'cover')} | "
              f"no verdict {pct(rc, lambda x: x['jpeg'] in ('quality-too-high', 'too-few-blocks'))} | "
              f"not a JPEG {pct(rc, lambda x: x['jpeg'] == 'no-jpeg')} |")
    jr = read_csv("qim_jpeg.csv")
    print("\nJPEG (% reported as stego; covers: % reported as cover)\n")
    jconds = [c for c, *_ in JPEG_CONDS]
    print("| Quality | Images | " + " | ".join(jconds) + " |")
    for q in sorted({x["quality"] for x in jr}, key=int):
        r = [x for x in jr if x["quality"] == q]
        stego = lambda x: float(x["score"]) > attacks.QIM_JPEG_THRESHOLD
        cells = [pct([x for x in r if x["cond"] == c], (lambda x: not stego(x)) if c == "cover" else stego)
                 for c in jconds]
        print(f"| {q} | {len(r)//len(jconds)} | " + " | ".join(cells) + " |")
    for key in ("dct", "dwt2", "dwt3", "dc", "chroma"):
        for ds in LSB_SETS:
            sc = [float(x[key] or 0) for x in rows if x["cond"] == "cover" and x["set"] == ds]
            print(f"Cover scores {key} {ds}: max {max(sc):.2f}, 99th percentile {np.percentile(sc, 99):.2f}")
    sc = [float(x["score"]) for x in jr if x["cond"] == "cover"]
    print(f"Cover scores jpeg: max {max(sc):.2f}, 99th percentile {np.percentile(sc, 99):.2f}")
    if os.path.exists(os.path.join(E, "qim_recomp.csv")):
        table_recompressed()

def table_recompressed():
    rr = read_csv("qim_recomp.csv")
    survival = {}
    if os.path.exists(os.path.join(E, "qim_survival.csv")):
        for x in read_csv("qim_survival.csv"):
            survival.setdefault((x["set"], x["quality"], x["cond"]), []).append(float(x["ber"]) < SURVIVAL_BER)
    names = {"boss": "BOSSbase", "bows2": "BOWS2", "alaskagray": "ALASKA2 TIFF", "div2klsb": "DIV2K",
             "clicmobile": "CLIC mobile", "clicpro": "CLIC professional"}
    conds = [c for c, *_ in RECOMP_CONDS]
    stego = lambda x: x["verdict"] == "stego"
    print("\nStegos saved as JPEG (% reported as stego; covers: % reported as cover; in"
          f" parentheses, % of the stegos whose message survives: BER below {SURVIVAL_BER:.0%})\n")
    print("| Set | Quality | " + " | ".join(conds) + " |")
    print("|" + "---|"*(len(conds)+2))
    for ds in RECOMP_SETS:
        for q in RECOMP_QUALITIES:
            r = [x for x in rr if x["set"] == ds and x["quality"] == str(q)]
            if not r:
                continue
            cells = [pct([x for x in r if x["cond"] == c], (lambda x: not stego(x)) if c == "cover" else stego)
                     for c in conds]
            for i, c in enumerate(conds):
                v = survival.get((ds, str(q), c))
                if v:
                    cells[i] += f" ({100*sum(v)/len(v):.0f}%)"
            print(f"| {names[ds]} | {q} | " + " | ".join(cells) + " |")
    for q in RECOMP_QUALITIES:
        sc = [float(x["score"]) for x in rr if x["cond"] == "cover" and x["quality"] == str(q)]
        if sc:
            print(f"Cover scores recompressed q{q}: max {max(sc):.2f}, 99th percentile {np.percentile(sc, 99):.2f}")

if __name__ == "__main__":
    if sys.argv[1:2] == ["survival"]:
        run_survival(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif sys.argv[1:2] == ["recompressed"]:
        run_recompressed(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif sys.argv[1:] == ["table-recompressed"]:
        table_recompressed()
    else:
        table() if sys.argv[1:] == ["table"] else run(sys.argv[1:])
