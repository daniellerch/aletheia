"""Sequential messages located by WS over prefixes (ws_sequential, shown by
ws and auto): false positives on all the covers of the LSB sets and on LSB
replacement at random positions (lsbr040), and detection of messages written
from the first pixel in raster order with several lengths, compared with the
LSB replacement verdict on the whole image (lsbr_decision). Run after
prepare.py."""
from common import *
import json, collections
from multiprocessing import Pool
from PIL import Image
import aletheialib.attacks as A
from prepare import sequential_lsb

RATES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
STEGO_IMAGES = 300

def planes(path):
    I = np.asarray(Image.open(path))
    return I[:,:,:3] if I.ndim == 3 else I

def run(item):
    ds, cond, path, n = item
    I = planes(path)
    if cond.startswith("seq "):
        I = sequential_lsb(I, float(cond[4:]), np.random.RandomState(4000000+n))
    r = A.ws_sequential(I)
    whole = A.lsbr_decision(*A.lsbr_estimates(I)) == "stego" if cond.startswith("seq ") else None
    truth = int(round(float(cond[4:])*I.size)) if cond.startswith("seq ") else None
    return dict(set=ds, cond=cond, z=r["z"], found=r["found"], order=r["order"],
                samples=r["samples"], truth=truth, whole=whole)

def items():
    for ds in LSB_SETS:
        covers = sorted(glob.glob(f"{E}/{ds}/cover/*"))
        for n, f in enumerate(covers):
            yield (ds, "cover", f, n)
        for f in sorted(glob.glob(f"{E}/{ds}/lsbr040/*")):
            yield (ds, "lsbr040", f, 0)
        for rate in RATES:
            for n, f in enumerate(covers[:STEGO_IMAGES]):
                yield (ds, f"seq {rate}", f, n)

def report(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["set"], r["cond"])].append(r)
    print(f"\n## Sequential messages (WS by prefixes): false positives")
    print("| Set | Covers | Found | LSBR 0.40 at random | Found |\n|---|---|---|---|---|")
    for ds in LSB_SETS:
        c, l = g[(ds, "cover")], g[(ds, "lsbr040")]
        print(f"| {ds} | {len(c)} | {sum(r['found'] for r in c)} | "
              f"{len(l)} | {sum(r['found'] for r in l)} |")
    print(f"\n## Sequential messages: detection ({STEGO_IMAGES} images per set), "
          "WS by prefixes / whole-image LSBR verdict / either")
    print("| Message (fraction of the samples) | " + " | ".join(LSB_SETS) + " |")
    print("|---" * (1+len(LSB_SETS)) + "|")
    for rate in RATES:
        cells = []
        for ds in LSB_SETS:
            v = g[(ds, f"seq {rate}")]
            cells.append(f"{np.mean([r['found'] for r in v])*100:.0f} / {np.mean([r['whole'] for r in v])*100:.0f} / "
                         f"{np.mean([r['found'] or r['whole'] for r in v])*100:.0f}%")
        print(f"| {rate} | " + " | ".join(cells) + " |")
    print("\n## Sequential messages: estimated length / true length (detected, rows from the top)")
    print("| Message | Median | 10-90% |\n|---|---|---|")
    for rate in RATES:
        e = [r["samples"]/r["truth"] for r in rows if r["cond"] == f"seq {rate}" and r["found"] and r["order"] == "rows"]
        print(f"| {rate} | {np.median(e):.2f} | {np.quantile(e, .1):.2f}-{np.quantile(e, .9):.2f} |")

if __name__ == "__main__":
    with Pool(WORKERS) as p:
        jobs = list(items())
        rows = list(progress(p.imap(run, jobs, chunksize=8), len(jobs), "ws_sequential"))
    with open(f"{E}/ws_sequential.json", "w") as f:
        json.dump(rows, f)
    report(rows)
