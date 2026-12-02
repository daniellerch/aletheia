"""Runs the attacks on the image sets built by prepare.py and writes
structural.csv, calibration.csv, double.csv and files.txt."""
from common import *
from multiprocessing import Pool
import tempfile, shutil, json, subprocess, collections

def structural(args):
    ds, cond, path = args
    from PIL import Image
    from aletheialib.attacks import spa_image, rs_image, ws_image, aump_image
    I = np.array(Image.open(path)).astype(int)
    out = []
    for c in ([None] if I.ndim == 2 else [0, 1, 2]):
        X = I if c is None else I[:, :, c]
        st, ap = aump_image(X)
        out.append((ds, cond, os.path.basename(path), "gray" if c is None else "RGB"[c],
                    spa_image(I, c), rs_image(I, c), ws_image(X), st, ap))
    return out

def calibration(args):
    cond, path = args
    from PIL import Image
    from aletheialib import attacks, utils
    from aletheialib.octave_interface import _jpeg_luma_many
    try:
        Image.open(path).verify()
    except Exception:
        return (cond, os.path.basename(path), "INVALID", "", "", "", "")
    tmp = tempfile.mkdtemp()
    try:
        refs = attacks._calibration_references(path, tmp, range(50, 101))
        Y = _jpeg_luma_many([path] + [p for _, p in refs])
    finally:
        shutil.rmtree(tmp)
    fits = [(q,) + attacks._calibration_fit(Y[0], d0) for (q, _), d0 in zip(refs, Y[1:])]
    return (cond, os.path.basename(path), utils.jpeg_quality(path, default=None),
            attacks.double_compression_statistic(Y[0]), fits[0][1], fits[0][2],
            json.dumps([[f[0], f[1], f[2]] for f in fits[1:]]))

def double(args):
    q1, q2, path = args
    from aletheialib import attacks
    from aletheialib.jpeg import JPEG
    st = attacks.double_compression_statistic(JPEG(path).coeffs(0))
    first = None
    if q2 is not None and q1 != q2 and st > attacks.DOUBLE_COMPRESSION_THRESHOLD \
       and int(os.path.basename(path).split(".")[0]) % 3 == 0:
        first = attacks._first_quality_estimate(path)   # a third of the detections
    return (q1, q2 if q2 is not None else "", os.path.basename(path), st, first if first is not None else "")

def files_check():
    from aletheialib.attacks import appended_data, metadata_findings
    sets = {"ALASKA2": sorted(glob.glob(f"{E}/alaska/cover/*.jpg")),
            "DIV2K": sorted(glob.glob(f"{E}/div2k/cover/*.png"))}
    extra = os.environ.get("SYSTEM_IMAGES")   # e.g. /usr/share
    if extra:
        sets["System"] = subprocess.run(["find", extra, "-type", "f", "(", "-iname", "*.jpg", "-o", "-iname", "*.jpeg",
                                         "-o", "-iname", "*.png", "-o", "-iname", "*.gif", ")"],
                                        capture_output=True, text=True).stdout.split("\n")
    lines = []
    for name, fs in sets.items():
        n = eof = cam = danger = warn = 0; found = []
        for f in filter(None, fs):
            try:
                a = appended_data(f); m = metadata_findings(f) or []
            except Exception:
                continue
            if a is None: continue
            n += 1
            if a["size"] > 0:
                if a["camera"]: cam += 1
                else: eof += 1; found.append(f"{f}: {a['kind']}")
            for level, msg in m:
                if level == "danger": danger += 1
                else: warn += 1
                found.append(f"{f}: {msg}")
        lines.append(f"{name}: checked {n}, data after the end {eof}, camera trailers {cam}, "
                     f"metadata hidden data {danger}, suspicious {warn}")
        lines += ["  "+x for x in found]
    open(f"{E}/files.txt", "w").write("\n".join(lines)+"\n")

if __name__ == "__main__":
    from aletheialib.utils import jpeg_quality
    with Pool(WORKERS) as pool:
        jobs = [(ds, c, p) for ds in LSB_SETS for c in sorted(os.listdir(f"{E}/{ds}"))
                for p in sorted(glob.glob(f"{E}/{ds}/{c}/*.png"))]
        rows = [r for rs in pool.imap_unordered(structural, jobs, chunksize=4) for r in rs]
        write_csv("structural.csv", ["dataset","cond","file","channel","spa","rs","ws","aump_stat","aump_payload"], rows)
        jobs = [(c, p) for c in sorted(os.listdir(f"{E}/cal")) for p in sorted(glob.glob(f"{E}/cal/{c}/*.jpg"))]
        rows = list(pool.imap_unordered(calibration, jobs, chunksize=2))
        write_csv("calibration.csv", ["cond","file","quality","dc_stat","single_beta","single_err","doubles"], rows)
        jobs = []
        for f in sorted(glob.glob(f"{E}/alaska/cover/*.jpg")):
            q1 = jpeg_quality(f, default=None); jobs.append((q1, None, f))
            jobs += [(q1, q2, f"{E}/dc/{q1}_{q2}/{os.path.basename(f)}") for q2 in (75, 80, 90, 95)]
        rows = list(pool.imap_unordered(double, jobs, chunksize=4))
        write_csv("double.csv", ["q1","q2","file","stat","first_est"], rows)
    files_check()
    print("done")
