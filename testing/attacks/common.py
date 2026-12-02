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
