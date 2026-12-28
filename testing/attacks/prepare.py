"""Builds the image sets: 1000 images of each LSB set (BOSSbase, BOWS2,
ALASKA v2, DIV2K, CLIC 2020) for the LSB attacks, DIV2K (F5 from never compressed images) and ALASKA2
(calibration and double compression)."""
from common import *
from multiprocessing import Pool
from PIL import Image
import zipfile, subprocess, tempfile, shutil, random, string

F5DIR = os.path.join(ALETHEIA, "aletheia-cache", "F5")

ALASKA_URL = "https://alaska.utt.fr/DATASETS"
ALASKA_SOURCES = {"alaskagray": ("ALASKA_v2_TIFF_512_GrayScale", ".tif", 0),
                  "alaskajpg": ("ALASKA_v2_JPG_512_QFvarious_COLOR", ".jpg", 2),
                  # not an LSB set: photographs for synthetic.py validate
                  "alaskacolor": ("ALASKA_v2_TIFF_512_COLOR", ".tif", 1)}
CLIC_ZIPS = {"clicmobile": ["mobile_train_2020.zip", "mobile_valid_2020.zip"],
             "clicpro": ["professional_train_2020.zip", "professional_valid_2020.zip"]}

def sequential_lsb(I, rate, rng):
    """ LSB replacement of the first samples in raster order (R, G, B of each
        pixel), as tools that hide the message from the start of the image """
    X = I.astype(np.int16).copy(); flat = X.reshape(-1)
    n = int(round(rate*flat.size)); flat[:n] = (flat[:n] & ~1) | rng.randint(0, 2, n)
    return X.astype(np.uint8)

def blue_lsb(I, rate, rng):
    """ LSB replacement in the blue channel only """
    X = I.copy(); X[:, :, 2] = embed_lsb(I[:, :, 2], rate, rng); return X

LSB_CONDS = {"lsbr005": lambda I, r: embed_lsb(I, .05, r), "lsbr010": lambda I, r: embed_lsb(I, .10, r),
             "lsbr020": lambda I, r: embed_lsb(I, .20, r), "lsbr040": lambda I, r: embed_lsb(I, .40, r),
             "lsbm040": lambda I, r: embed_lsb(I, .40, r, True), "seq010": lambda I, r: sequential_lsb(I, .10, r),
             "blue010": lambda I, r: blue_lsb(I, .10, r), "blue040": lambda I, r: blue_lsb(I, .40, r)}

def write_lsb_set(ds, base, images):
    """ Saves the covers and, for each condition, the same images with a
        message; each image and condition has its own seed """
    for n, (name, I) in enumerate(images):
        if n == 0:
            conds = [c for c in LSB_CONDS if I.ndim == 3 or not c.startswith("blue")]
            for d in ["cover"] + conds:
                os.makedirs(f"{E}/{ds}/{d}", exist_ok=True)
        Image.fromarray(I).save(f"{E}/{ds}/cover/{name}")
        for k, c in enumerate(conds):
            X = LSB_CONDS[c](I, np.random.RandomState(base + 10*n + k))
            Image.fromarray(X).save(f"{E}/{ds}/{c}/{name}")

def boss_images():
    rng = np.random.RandomState(0)
    boss = sorted(glob.glob(os.path.join(BOSSBASE_DIR, "*.pgm")), key=lambda f: int(os.path.basename(f)[:-4]))
    for i in sorted(rng.choice(len(boss), 1000, replace=False)):
        yield os.path.basename(boss[i])[:-4]+".png", np.array(Image.open(boss[i]))

def bows2_images():
    """ BOWS2 images 1 to 1000 (bows2-1g.tar.gz, the originals in PGM) """
    import tarfile
    with tarfile.open(BOWS2_TGZ) as tar:
        members = {int(os.path.basename(m.name)[:-4]): m for m in tar
                   if m.isfile() and m.name.lower().endswith(".pgm")}
        for k in sorted(members)[:1000]:
            yield f"{k}.png", np.array(Image.open(tar.extractfile(members[k])))

def _pngs(src):
    """ PNG images of a zip, or of a directory with the zip extracted (the
        same names: relative to the parent of the directory), sorted """
    if os.path.isdir(src):
        base = os.path.dirname(os.path.abspath(src))
        names = [os.path.relpath(f, base) for f in glob.glob(os.path.join(src, "**", "*"), recursive=True)]
    else:
        names = zipfile.ZipFile(src).namelist()
    return sorted(x for x in names if x.lower().endswith(".png") and "__MACOSX" not in x)

def _open(src, n):
    if os.path.isdir(src):
        return Image.open(os.path.join(os.path.dirname(os.path.abspath(src)), n))
    return Image.open(zipfile.ZipFile(src).open(n))

def zip_crops(zips):
    """ All the non-overlapping 512x512 crops of the PNG images of the zips
        (or directories with a zip extracted), centered in each image """
    crops = []
    for zf in zips:
        for n in _pngs(zf):
            w, h = _open(zf, n).size
            nx, ny = w//512, h//512; ox, oy = (w-nx*512)//2, (h-ny*512)//2
            crops += [(zf, n, ox+i*512, oy+j*512) for j in range(ny) for i in range(nx)]
    return crops

def zip_images(zips, seed):
    """ 1000 crops chosen at random among all the crops of the zips """
    crops = zip_crops(zips)
    sel = sorted(np.random.RandomState(seed).choice(len(crops), 1000, replace=False))
    last = None
    for zf, n, x, y in (crops[i] for i in sel):
        if last != (zf, n):
            im = _open(zf, n).convert("RGB"); last = (zf, n)
        yield f"{os.path.basename(n)[:-4]}_{x}_{y}.png", np.array(im.crop((x, y, x+512, y+512)))

def alaska_ids():
    """ Disjoint random selections of ALASKA v2 images, with spare images in
        case some cannot be downloaded """
    ids = np.random.RandomState(2).choice(np.arange(1, 80001), 3*1100, replace=False)
    return {ds: sorted(ids[s*1100:(s+1)*1100]) for ds, (_, _, s) in ALASKA_SOURCES.items()}

def download_alaska():
    import urllib.request
    for ds, ids in alaska_ids().items():
        src, ext, _ = ALASKA_SOURCES[ds]; os.makedirs(f"{ALASKA_DIR}/{src}", exist_ok=True)
        for i in ids:
            f = f"{ALASKA_DIR}/{src}/{i:05d}{ext}"
            if os.path.exists(f): continue
            try:
                urllib.request.urlretrieve(f"{ALASKA_URL}/{src}/{i:05d}{ext}", f+".part"); os.rename(f+".part", f)
            except Exception as e:
                print("ALASKA download failed:", f, e)

def alaska_images(ds):
    src, ext, _ = ALASKA_SOURCES[ds]; n = 0
    for i in alaska_ids()[ds]:
        f = f"{ALASKA_DIR}/{src}/{i:05d}{ext}"
        if not os.path.exists(f): continue
        I = np.array(Image.open(f)); yield f"{i:05d}.png", I; n += 1
        if n == 1000: break

def lsb_sets():
    download_alaska()
    sets = {"boss": boss_images(), "bows2": bows2_images(), "alaskagray": alaska_images("alaskagray"),
            "div2klsb": zip_images([DIV2K_TRAIN_ZIP, DIV2K_ZIP], 1), "alaskajpg": alaska_images("alaskajpg"),
            "clicmobile": zip_images([os.path.join(CLIC_DIR, z) for z in CLIC_ZIPS["clicmobile"]], 3),
            "clicpro": zip_images([os.path.join(CLIC_DIR, z) for z in CLIC_ZIPS["clicpro"]], 4)}
    seeds = {"boss": 100000, "div2klsb": 200000, "alaskagray": 300000, "alaskajpg": 500000,
             "clicmobile": 600000, "clicpro": 700000, "bows2": 800000}
    for ds in LSB_SETS:
        write_lsb_set(ds, seeds[ds], sets[ds])

def div2k_set():
    """ 200 DIV2K crops for the calibration attack and the file checks """
    z = zipfile.ZipFile(DIV2K_ZIP)
    os.makedirs(f"{E}/div2k/cover", exist_ok=True)
    k = 0
    for n in sorted(x for x in z.namelist() if x.endswith(".png")):
        im = Image.open(z.open(n)).convert("RGB"); w, h = im.size
        for (x, y) in [((w-512)//2, (h-512)//2), (0, 0)]:
            Image.fromarray(np.array(im.crop((x, y, x+512, y+512)))).save(f"{E}/div2k/cover/{k:03d}.png"); k += 1

def alaska_set():
    # ALASKA2 covers that Aletheia kept for testing, shipped in Aletheia v0.3
    os.makedirs(f"{E}/alaska/cover", exist_ok=True)
    files = subprocess.run(["git", "-C", ALETHEIA, "ls-tree", "--name-only", "v0.3", "sample_images/alaska2jpg_tst/"],
                           capture_output=True, text=True).stdout.split()
    for f in files:
        data = subprocess.run(["git", "-C", ALETHEIA, "show", "v0.3:"+f], capture_output=True).stdout
        open(f"{E}/alaska/cover/{os.path.basename(f)}", "wb").write(data)

def nz_ac(path):
    from aletheialib.jpeg import JPEG
    j = JPEG(path); n = 0
    for i in range(j.components()):
        c = j.coeffs(i); n += np.count_nonzero(c) - np.count_nonzero(c[0::8, 0::8])
    return n

def f5_embed(src, dst, nbytes, quality, seed):
    rnd = random.Random(seed)
    msg = tempfile.mktemp(suffix=".txt")
    open(msg, "w").write("".join(rnd.choice(string.ascii_letters+string.digits) for _ in range(max(1, nbytes))))
    pw = "".join(rnd.choice(string.ascii_letters) for _ in range(8))
    env = dict(os.environ, JDK_JAVA_OPTIONS="--add-exports=java.base/sun.security.provider=ALL-UNNAMED")
    cmd = ["java", "Embed", "-p", pw, "-q", str(quality), "-e", msg, os.path.abspath(src), os.path.abspath(dst)]
    if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a"] + cmd
    subprocess.run(cmd, cwd=F5DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(msg)

def calibration_alaska(args):
    i, f = args
    from aletheialib.utils import jpeg_quality
    name = os.path.basename(f); q = jpeg_quality(f, default=80); n = nz_ac(f)
    shutil.copy(f, f"{E}/cal/cover/{name}")
    Image.open(f).save(f"{E}/cal/recomp80/{name}", quality=80, subsampling="keep")
    for p in (0.10, 0.20, 0.40):   # F5 keeping the quality of the cover (as f5-sim)
        f5_embed(f, f"{E}/cal/f5jpg{int(p*100):03d}/{name}", int(round(n*p/8)), q, i*10+int(p*100))
    bmp = tempfile.mktemp(suffix=".bmp"); Image.open(f).convert("RGB").save(bmp)
    tmp80 = tempfile.mktemp(suffix=".jpg"); Image.open(bmp).save(tmp80, quality=80)
    n80 = nz_ac(tmp80); os.remove(tmp80)
    for p in (0.10, 0.20, 0.40):   # F5 on the decoded cover, with its default quality 80
        f5_embed(bmp, f"{E}/cal/f5bmp{int(p*100):03d}/{name}", int(round(n80*p/8)), 80, i*10+int(p*100)+5)
    os.remove(bmp)

def calibration_div2k(args):
    i, f = args
    name = os.path.basename(f)[:-4]+".jpg"
    bmp = tempfile.mktemp(suffix=".bmp"); Image.open(f).convert("RGB").save(bmp)
    tmp80 = tempfile.mktemp(suffix=".jpg"); Image.open(bmp).save(tmp80, quality=80)
    n80 = nz_ac(tmp80); os.remove(tmp80)
    Image.open(bmp).save(f"{E}/cal/div_q80/{name}", quality=80)
    for p in (0.10, 0.20, 0.40):   # F5 on never compressed images
        f5_embed(bmp, f"{E}/cal/div_f5{int(p*100):03d}/{name}", int(round(n80*p/8)), 80, 7000+i*10+int(p*100))
    os.remove(bmp)

def double_set():
    from aletheialib.utils import jpeg_quality
    for f in sorted(glob.glob(f"{E}/alaska/cover/*.jpg")):
        q1 = jpeg_quality(f, default=None)
        for q2 in (75, 80, 90, 95):
            d = f"{E}/dc/{q1}_{q2}"; os.makedirs(d, exist_ok=True)
            Image.open(f).save(f"{d}/{os.path.basename(f)}", quality=q2, subsampling="keep")

if __name__ == "__main__":
    os.makedirs(E, exist_ok=True)
    lsb_sets(); div2k_set(); alaska_set(); double_set()
    for d in ["cover", "recomp80", "f5jpg010", "f5jpg020", "f5jpg040", "f5bmp010", "f5bmp020", "f5bmp040",
              "div_q80", "div_f5010", "div_f5020", "div_f5040"]:
        os.makedirs(f"{E}/cal/{d}", exist_ok=True)
    with Pool(WORKERS) as pool:
        jobs = list(enumerate(sorted(glob.glob(f"{E}/alaska/cover/*.jpg"))[:300]))
        list(progress(pool.imap_unordered(calibration_alaska, jobs), len(jobs), "calibration alaska"))
        jobs = list(enumerate(sorted(glob.glob(f"{E}/div2k/cover/*.png"))))
        list(progress(pool.imap_unordered(calibration_div2k, jobs), len(jobs), "calibration div2k"))
    print("done")
