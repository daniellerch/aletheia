"""JPEG compatibility attack (jpeg-compatibility): the images of the LSB set
of decompressed ALASKA2 JPEG (alaskajpg) by quality, the same covers and
messages cropped (grid not aligned), JPEG with non-standard tables, the same
JPEG decompressed with the float and the fast integer inverse DCT of
libjpeg-turbo (needs jpeglib, optional), and the LSB sets that never were
JPEG (false detections of JPEG history). Run after prepare.py."""
from common import *
import io, json, collections, warnings
from multiprocessing import Pool
from PIL import Image
import aletheialib.attacks as A
warnings.filterwarnings("ignore")

CONDS = ["cover", "lsbr005", "lsbr010", "lsbm040", "seq010", "blue010", "blue040"]
JPG = os.path.join(ALASKA_DIR, "ALASKA_v2_JPG_512_QFvarious_COLOR")

def decode(path, method):
    """ The JPEG decompressed with another inverse DCT of libjpeg-turbo """
    import jpeglib
    with jpeglib.version("turbo210"):
        return jpeglib.read_spatial(path, dct_method=getattr(jpeglib, method)).spatial

def run(item):
    group, cond, path, crop = item
    if group.startswith("alaskajpg-JDCT"):
        I = decode(path, group.split("-")[1])
        if cond == "lsbr005":
            I = embed_lsb(I, .05, np.random.RandomState(1200000+int(os.path.basename(path)[:-4])))
    else:
        I = np.asarray(Image.open(path))
    if crop:
        I = I[crop[0]:, crop[1]:]
    r = A.jpeg_compatibility(I)
    q = None
    if group == "alaskajpg":
        t = sorted(Image.open(os.path.join(JPG, os.path.basename(path)[:-4]+".jpg")).quantization[0])
        q = next((k for k in range(1, 101) if sorted(A.ijg_quant_table(k).reshape(-1)) == t), 0)
    return dict(group=group, cond=cond, file=os.path.basename(path), quality=q, **r)

def custom_tables(n=200):
    """ JPEG with a non-standard table (the libjpeg one with a random factor
        per frequency, as cameras do) from BOSSbase covers, decompressed with
        Pillow, and LSB replacement 0.05 on them """
    rng = np.random.RandomState(1000000)
    os.makedirs(f"{E}/jpegcustom/cover", exist_ok=True)
    os.makedirs(f"{E}/jpegcustom/lsbr005", exist_ok=True)
    files = sorted(glob.glob(f"{E}/boss/cover/*"))[:n]
    for k, f in enumerate(files):
        q = np.clip(np.round(A.ijg_quant_table(85)*rng.uniform(0.7, 1.3, (8, 8))), 2, 255).astype(int)
        buf = io.BytesIO()
        Image.open(f).save(buf, "JPEG", qtables=[list(q.reshape(-1))])
        I = np.asarray(Image.open(io.BytesIO(buf.getvalue())))
        Image.fromarray(I).save(f"{E}/jpegcustom/cover/{os.path.basename(f)}")
        X = embed_lsb(I, .05, np.random.RandomState(1000000+k))
        Image.fromarray(X).save(f"{E}/jpegcustom/lsbr005/{os.path.basename(f)}")

def items():
    for c in CONDS:
        for f in sorted(glob.glob(f"{E}/alaskajpg/{c}/*")):
            yield ("alaskajpg", c, f, None)
    rng = np.random.RandomState(1100000)
    for c in ["cover", "lsbr005"]:
        for f in sorted(glob.glob(f"{E}/alaskajpg/{c}/*"))[:200]:
            yield ("alaskajpg-cropped", c, f, tuple(rng.randint(1, 8, 2)))
    try:
        import jpeglib
        for method in ["JDCT_FLOAT", "JDCT_IFAST"]:
            for c in ["cover", "lsbr005"]:
                for f in sorted(glob.glob(f"{JPG}/*.jpg"))[:200]:
                    yield (f"alaskajpg-{method}", c, f, None)
    except ImportError:
        print("jpeglib is not installed: other decoders not measured")
    for c in ["cover", "lsbr005"]:
        for f in sorted(glob.glob(f"{E}/jpegcustom/{c}/*")):
            yield ("jpegcustom", c, f, None)
    for ds in LSB_SETS:
        if ds != "alaskajpg":
            for f in sorted(glob.glob(f"{E}/{ds}/cover/*")):
                yield (ds, "cover", f, None)

def report(rows):
    print("\n## JPEG compatibility: decompressed ALASKA2 JPEG (alaskajpg), % of images reported as stego")
    band = lambda q: "93-100" if q >= 93 else "86-92" if q >= 86 else "85 or less"
    groups = collections.defaultdict(list)
    for r in rows:
        if r["group"] == "alaskajpg":
            groups[(band(r["quality"]), r["cond"])].append(r)
    print("| Quality | Images | Verdict given | " + " | ".join(CONDS) + " |")
    print("|---" * (3+len(CONDS)) + "|")
    for b in ["85 or less", "86-92", "93-100"]:
        covers = groups[(b, "cover")]
        given = np.mean([r["verdict"] in ("stego", "cover") for r in covers])*100
        cells = []
        for c in CONDS:
            g = groups[(b, c)]
            cells.append(f"{np.mean([r['verdict'] == 'stego' for r in g])*100:.1f}%" if g else "-")
        print(f"| {b} | {len(covers)} | {given:.1f}% | " + " | ".join(cells) + " |")
    print("\n## JPEG compatibility: other sets")
    print("| Set | Condition | Images | From a JPEG | Stego | Quality too high | Table and decoder found |")
    print("|---|---|---|---|---|---|---|")
    other = collections.defaultdict(list)
    for r in rows:
        if r["group"] != "alaskajpg":
            other[(r["group"], r["cond"])].append(r)
    for (g, c), v in other.items():
        hist = np.mean([r["verdict"] in ("stego", "cover", "quality-too-high") for r in v])*100
        st = np.mean([r["verdict"] == "stego" for r in v])*100
        hi = np.mean([r["verdict"] == "quality-too-high" for r in v])*100
        tables = collections.Counter("non-standard" if (r["table"] or "").startswith("non") else
                                     ("libjpeg" if r["table"] else "none") for r in v)
        decs = collections.Counter(r["decoder"] for r in v if r["decoder"])
        print(f"| {g} | {c} | {len(v)} | {hist:.1f}% | {st:.1f}% | {hi:.1f}% | {dict(tables)} {dict(decs)} |")

if __name__ == "__main__":
    if not os.path.isdir(f"{E}/jpegcustom"):
        custom_tables()
    with Pool(WORKERS) as p:
        jobs = list(items())
        rows = list(progress(p.imap(run, jobs, chunksize=4), len(jobs), "jpeg_compatibility"))
    with open(f"{E}/jpeg_compatibility.json", "w") as f:
        json.dump(rows, f)
    report(rows)
