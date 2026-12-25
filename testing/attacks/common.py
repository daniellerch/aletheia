"""Shared settings of the attack evaluation (see README-ATTACKS.md).

Environment variables:
  ATTACKS_EVAL_DIR  working directory for images and results (default /tmp/aletheia-attacks-eval)
  BOSSBASE_DIR      directory with the BOSSbase 1.01 PGM images
  DIV2K_ZIP         DIV2K_valid_HR.zip
  DIV2K_TRAIN_ZIP   DIV2K_train_HR.zip
  ALASKA_DIR        directory where the ALASKA v2 images are downloaded
  CLIC_DIR          directory with the CLIC 2020 zips (mobile and professional,
                    train and valid)
  BOWS2_TGZ         bows2-1g.tar.gz: BOWS2 original images 1 to 1000 (PGM)
  OPENMOJI_DIR      OpenMoji 618x618 PNG releases, in the subdirectories color and black
  NOTO_DIR          Noto Emoji repository (tag v2.051), with the 512x512 PNG images in png/512
  FODB_DIR          Forchheim Image Database (FODB), with the directories D01_* to D27_*
  PILLOW_DIR        Pillow repository (tag 13.0.0), with the test images in Tests/images
"""
import os, sys, glob, csv
import numpy as np

ALETHEIA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ALETHEIA)
E = os.environ.get("ATTACKS_EVAL_DIR", "/tmp/aletheia-attacks-eval")
BOSSBASE_DIR = os.environ.get("BOSSBASE_DIR", "BOSSbase_1.01")
DIV2K_ZIP = os.environ.get("DIV2K_ZIP", "DIV2K_valid_HR.zip")
DIV2K_TRAIN_ZIP = os.environ.get("DIV2K_TRAIN_ZIP", "DIV2K_train_HR.zip")
ALASKA_DIR = os.environ.get("ALASKA_DIR", "ALASKA_v2")
CLIC_DIR = os.environ.get("CLIC_DIR", "CLIC")
BOWS2_TGZ = os.environ.get("BOWS2_TGZ", "bows2-1g.tar.gz")
LSB_SETS = ["boss", "bows2", "alaskagray", "div2klsb", "alaskajpg", "clicmobile", "clicpro"]
LSB_COND_ORDER = ["cover", "lsbr005", "lsbr010", "lsbr020", "lsbr040", "lsbm040", "seq010", "blue010", "blue040"]
WORKERS = int(os.environ.get("WORKERS", "10"))

def progress(results, total, name, every=60):
    """ Yields the results and writes to stderr, at most every `every`
        seconds and at the end, how many are done and the estimated time left """
    import time
    start = last = time.time()
    k = 0
    for k, r in enumerate(results, 1):
        yield r
        now = time.time()
        if now - last >= every or k == total:
            last = now
            left = (now - start) / k * (total - k)
            print(f"{name}: {k}/{total} ({100*k/max(total,1):.1f}%), "
                  f"{(now-start)/60:.0f} min, ~{left/60:.0f} min left", file=sys.stderr, flush=True)
    if k == 0:
        print(f"{name}: 0/{total}", file=sys.stderr, flush=True)

def public_files(extensions):
    """ Files of the public sets of real files, by set, with one of the
        extensions (lowercase, with the dot): OpenMoji, Noto Emoji, FODB
        (camera originals and their versions shared in social networks) and
        the test images of Pillow """
    def find(root, *pattern):
        if not root:
            return []
        fs = glob.glob(os.path.join(root, *pattern), recursive=True)
        return sorted(f for f in fs if os.path.isfile(f) and os.path.splitext(f)[1].lower() in extensions)
    om, noto = os.environ.get("OPENMOJI_DIR"), os.environ.get("NOTO_DIR")
    fodb, pillow = os.environ.get("FODB_DIR"), os.environ.get("PILLOW_DIR")
    sets = {"OpenMoji": find(om, "color", "*") + find(om, "black", "*"),
            "Noto Emoji": find(noto, "png", "512", "*"),
            "FODB": find(fodb, "D*", "*", "*"),
            "Pillow test images": find(pillow, "Tests", "images", "**", "*")}
    return {k: v for k, v in sets.items() if v}

def write_csv(name, header, rows):
    with open(os.path.join(E, name), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)

def read_csv(name):
    return list(csv.DictReader(open(os.path.join(E, name))))

def embed_lsb(I, rate, rng, matching=False):
    """ LSB replacement or matching: a fraction `rate` of the samples, chosen
        at random, carries a random message bit """
    X = I.astype(np.int16).copy()
    flat = X.reshape(-1)
    n = int(round(rate*flat.size))
    idx = rng.choice(flat.size, n, replace=False)
    bits = rng.randint(0, 2, n)
    if not matching:
        flat[idx] = (flat[idx] & ~1) | bits
    else:
        need = (flat[idx] & 1) != bits
        sign = rng.choice([-1, 1], n)
        v = flat[idx]
        sign[v == 0] = 1; sign[v == 255] = -1
        flat[idx] = np.where(need, v+sign, v)
    return X.astype(np.uint8)
