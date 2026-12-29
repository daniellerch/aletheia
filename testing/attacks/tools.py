"""Signatures of steganography tools (stego_tools.py, metadata-check and
eof-check): a few stegos made with each tool, and the false positives on the
covers of the public sets.

    OPENSTEGO_JAR=/path/openstego.jar python3 tools.py   # stegos and their detection
    python3 tools.py steghide-search                     # Steghide without the passphrase
    python3 tools.py false-positives                     # covers of the public sets
    python3 tools.py table                               # tables of README-ATTACKS.md

Stegos made with the real tools: OpenStego 0.8.6 (OPENSTEGO_JAR) on 3 covers
of the LSB sets, with and without a password, encryption and compression;
Steghide 0.5.1 (steghide in the PATH) on 2 ALASKA2 JPEG covers and a BMP made
from a DIV2K cover, with and without encryption and compression; and the
Java encoder of F5 of Aletheia without a comment, the encoder of PixelKnot.
SilentEye 0.4 needs Qt and has no command line: its stegos are made by the
transcription of its embedding below (ImageBMP::hideData). Invisible Secrets
and Camouflage are Windows programs: their files are built with the format
that stegdetect looks for.

steghide-search tries all the 2^32 seeds (stego_tools.steghide_search) on two
stegos made with a passphrase and on a cover. false-positives: metadata-check
and eof-check on FODB (FODB_DIR), the ALASKA2 JPEG covers and the test
images of Pillow (PILLOW_DIR); openstego-check and silenteye-check on the
covers of the LSB sets.
"""
from common import *
import gzip, math, shutil, subprocess, zlib
from multiprocessing import Pool
from PIL import Image
from aletheialib import attacks, stego_tools as st

OPENSTEGO_JAR = os.environ.get("OPENSTEGO_JAR", "openstego.jar")
T = os.path.join(E, "tools")
MESSAGE = b"Meet me at the old bridge at nine. Bring the documents.\n"
PASSWORD = "secret123"

def _rng_bytes(n, seed):
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()

# {{{ SilentEye: transcription of ImageBMP::hideData (SilentEye 0.4)
def _silenteye_embed(I, data, nb=3, header="SIGNATURE", dist="EQUI", colors=(0, 1, 2)):
    I = I.copy(); H, W = I.shape[:2]; nc = len(colors)
    swap = 255 - ((1 << nb) - 1)
    def groups(buf):
        bits = [(x >> k) & 1 for x in buf for k in range(8)]
        return [sum(v << k for k, v in enumerate(bits[i:i+nb])) for i in range(0, len(bits), nb)]
    head = math.ceil(32.0/(nc*nb))
    hx = hy = 0
    if header == "BOTTOM":
        hx = abs(head - W) % W; hy = H - math.ceil((hx + head - 1)/W)
    elif header == "SIGNATURE":
        hx, hy = math.floor(W*0.95), math.floor(H*0.95)
    ex, ey = (hx + head - 1) % W, hy + (hx + head - 1)//W
    def between(x, y):
        if hy == ey: return y == hy and hx <= x <= ex
        return (y == hy and x >= hx) or (y == ey and x <= ex) or hy < y < ey
    x, y, used = hx, hy, 0
    for val in groups(len(data).to_bytes(4, "little")):
        I[y, x, colors[used]] = (int(I[y, x, colors[used]]) & swap) + val; used += 1
        if used == nc:
            used = 0
            if x == W - 1: y += 1
            x = (x + 1) % W
    used = 0
    if header != "TOP": x, y = 0, 0
    step, bw, bh, inner = 1, 0, 0, 0
    if dist == "EQUI":
        nd = math.ceil(len(data)*8.0/(nc*nb)); step = (W*H - head)//nd
        if step <= 0: step = 1
        elif step >= 9:
            sq = math.floor(math.sqrt(step))
            if W < H:
                r = W/H; r *= 1/(r*2); bw = math.ceil(sq*r); bh = math.ceil(bw/r)
            else:
                r = H/W; r *= 1/(r*2); bh = math.ceil(sq*r); bw = math.ceil(bh/r)
            inner = min(bw//2, bh//2)
    def move(ox, oy, s):
        nx = ox + (bw if s >= 9 else s)
        if nx >= W: oy += bh if s >= 9 else nx//W
        return nx % W, oy
    if step >= 9: x, y = inner, inner
    vals = groups(data); i = 0
    while i < len(vals) and x < W and y < H:
        if between(x, y):
            x, y = move(ex, ey, 1); continue
        I[y, x, colors[used]] = (int(I[y, x, colors[used]]) & swap) + vals[i]; i += 1; used += 1
        if used == nc and i < len(vals):
            used = 0; x, y = move(x, y, step)
    return I

def _qcompress(b):
    return len(b).to_bytes(4, "big") + zlib.compress(b, 9)
# }}}

# {{{ stegos
def _run(cmd, **kw):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)

def make():
    """ The stegos, in T, and the list (tool, file, kind, expected) """
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    png = [sorted(glob.glob(f"{E}/{s}/cover/*"))[0] for s in ("div2klsb", "boss", "clicpro")]
    jpg = sorted(glob.glob(f"{E}/cal/cover/*.jpg"))[:3]
    rows = []
    def add(tool, name, kind, expected):
        rows.append((tool, os.path.join(T, name), kind, expected))
    with open(f"{T}/msg.txt", "wb") as f: f.write(MESSAGE)
    with open(f"{T}/msg.bin", "wb") as f: f.write(_rng_bytes(3000, 1))
    with open(f"{T}/big.bin", "wb") as f: f.write(_rng_bytes(140000, 2))
    for i, c in enumerate(png + jpg):
        add("cover", c, "cover", "none")
    # OpenStego
    os_cases = [("nopass", "msg.txt", ["-E"], None), ("nopass-binary", "msg.bin", ["-E"], None),
                ("nopass-uncompressed", "msg.txt", ["-E", "-C"], None), ("nopass-2bits", "big.bin", ["-E"], None),
                ("password", "msg.txt", ["-E", "-p", PASSWORD], PASSWORD),
                ("aes128", "msg.txt", ["-e", "-p", PASSWORD], PASSWORD),
                ("aes256", "msg.bin", ["-e", "-p", PASSWORD, "-A", "AES256"], PASSWORD)]
    for k, (name, msg, opts, pw) in enumerate(os_cases):
        cover = png[k % len(png)]
        out = f"openstego_{name}.png"
        _run(["java", "-jar", OPENSTEGO_JAR, "embed", "-mf", msg, "-cf", cover, "-sf", out] + opts, cwd=T)
        add("OpenStego", out, name, pw or "")
    # Steghide
    bmp = os.path.join(T, "cover.bmp")
    Image.open(png[0]).convert("RGB").save(bmp)
    sh_cases = [("aes128", jpg[0], "msg.txt", []), ("plain", jpg[1], "msg.txt", ["-e", "none"]),
                ("plain-uncompressed", jpg[2], "msg.txt", ["-e", "none", "-Z", "-K"]),
                ("bmp-plain", bmp, "msg.bin", ["-e", "none"]), ("bmp-aes128", bmp, "msg.txt", [])]
    for name, cover, msg, opts in sh_cases:
        out = f"steghide_{name}" + os.path.splitext(cover)[1]
        _run(["steghide", "embed", "-q", "-f", "-cf", cover, "-ef", msg, "-sf", out, "-p", PASSWORD] + opts, cwd=T)
        add("Steghide", out, name, PASSWORD)
    # PixelKnot: the Java encoder of F5 without a comment
    from aletheialib import utils
    utils.allow_f5_java()
    f5 = os.path.join(ALETHEIA, "aletheia-cache", "F5")
    for i, cover in enumerate(jpg):
        out = os.path.join(T, f"pixelknot_{i}.jpg")
        _run(["java", "Embed", "-p", PASSWORD, "-q", "90", "-c", "", "-e", f"{T}/msg.txt", cover, out], cwd=f5)
        add("PixelKnot", os.path.basename(out), "f5-no-comment", "")
    # SilentEye
    I = np.asarray(Image.open(png[0]).convert("RGB"))
    se_cases = [("default", _qcompress(b"2" + MESSAGE), {}),
                ("file-top-inline-2bits", _qcompress(b"5plan.txt<" + _rng_bytes(5000, 3)), dict(nb=2, header="TOP", dist="INLINE")),
                ("uncompressed-bottom-1bit-blue", b"2" + MESSAGE, dict(nb=1, header="BOTTOM", colors=(2,))),
                ("encrypted", _qcompress(_rng_bytes(96, 4)), {})]
    for name, data, kw in se_cases:
        out = f"silenteye_{name}.bmp"
        Image.fromarray(_silenteye_embed(I, data, **kw)).save(os.path.join(T, out))
        add("SilentEye", out, name, "")
    # Invisible Secrets and Camouflage (the formats of stegdetect)
    src = open(jpg[0], "rb").read()
    com = lambda b: b"\xFF\xFE" + (len(b) + 2).to_bytes(2, "big") + b
    d = _rng_bytes(300, 5)
    with open(f"{T}/invisible.jpg", "wb") as f:
        f.write(src[:2] + com(b"comment") + com(len(d).to_bytes(4, "little") + d) + src[2:])
    d = _rng_bytes(70000, 6)
    with open(f"{T}/invisible_split.jpg", "wb") as f:
        f.write(src[:2] + com(b"comment") + com(len(d).to_bytes(4, "little") + d[:65000]) + com(d[65000:]) + src[2:])
    with open(f"{T}/camouflage.jpg", "wb") as f:
        f.write(src + _rng_bytes(2, 7) + bytes(20) + _rng_bytes(500, 8))
    with open(f"{T}/camouflage.png", "wb") as f:
        f.write(open(png[0], "rb").read() + _rng_bytes(2, 9) + bytes(20) + _rng_bytes(200, 10))
    for name in ("invisible.jpg", "invisible_split.jpg"):
        add("Invisible Secrets", name, name.split(".")[0], "")
    for name in ("camouflage.jpg", "camouflage.png"):
        add("Camouflage", name, name.split(".")[1], "")
    return rows

def _signatures(path, password=None):
    """ Every signature found in a file: list of short names """
    found = []
    for level, msg in attacks.metadata_findings(path) or []:
        for key, name in (("PixelKnot", "PixelKnot"), ("Invisible Secrets", "Invisible Secrets"), ("F5 signature", "F5")):
            if key in msg: found.append(name)
    info = attacks.appended_data(path)
    if info and info["size"] and "Camouflage" in (info["kind"] or ""):
        found.append("Camouflage")
    if not path.lower().endswith((".jpg", ".jpeg")):
        I = np.asarray(Image.open(path).convert("RGB"))
        if st.openstego_check(I, password):
            found.append("OpenStego")
        if st.silenteye_check(I):
            found.append("SilentEye")
    S = st.steghide_samples(path)
    if S is not None and password and st.steghide_read(S, st.steghide_seed(password)):
        found.append("Steghide")
    return found

def stegos():
    rows = []
    for tool, path, kind, password in make():
        without = _signatures(path)
        with_pw = "+".join(_signatures(path, password)) if password else "—"
        rows.append([tool, os.path.basename(path), kind, "+".join(without), with_pw])
        print(rows[-1], file=sys.stderr, flush=True)
    write_csv("tools.csv", ["tool", "file", "kind", "found", "found_with_password"], rows)
# }}}

# {{{ Steghide without the passphrase
def steghide_search():
    files = [f"{T}/steghide_aes128.jpg", f"{T}/steghide_bmp-aes128.bmp", sorted(glob.glob(f"{E}/cal/cover/*.jpg"))[0]]
    rows = []
    lib = st.steghide_native_lib()
    if lib is None:
        print("No C compiler: the Python search of the seeds is much slower", file=sys.stderr, flush=True)
    for f in files:
        S = st.steghide_samples(f)
        found = st.steghide_search(S, WORKERS, lambda d, n: print(f"{os.path.basename(f)}: {d}/{n} parts ({100*d/n:.1f}%)",
                                                                   file=sys.stderr, flush=True) if d % 64 == 0 or d == n else None, lib)
        rows.append([os.path.basename(f), len(found), "; ".join(st.steghide_summary(r) for r in found),
                     " ".join(str(r["seed"]) for r in found), st.steghide_seed(PASSWORD)])
    write_csv("tools_steghide.csv", ["file", "found", "summary", "seeds", "seed_of_passphrase"], rows)
# }}}

# {{{ false positives
def _meta(f):
    found = []
    try:
        for level, msg in attacks.metadata_findings(f) or []:
            if "PixelKnot" in msg or "Invisible Secrets" in msg: found.append(msg)
        info = attacks.appended_data(f)
        if info and info["size"] and "Camouflage" in (info["kind"] or ""): found.append("Camouflage")
    except Exception:
        pass
    return f, found

def _pixels(f):
    try:
        I = np.asarray(Image.open(f).convert("RGB"))
    except Exception:
        return f, None
    found = []
    if st.openstego_check(I, extract=False): found.append("OpenStego")
    if st.silenteye_check(I): found.append("SilentEye")
    return f, found

def false_positives():
    sets = public_files({".jpg", ".jpeg", ".png", ".gif"})
    sets = {k: v for k, v in sets.items() if k in ("FODB", "Pillow test images")}
    sets["ALASKA2 JPEG"] = sorted(glob.glob(f"{E}/cal/cover/*.jpg"))
    rows = []
    with Pool(WORKERS) as pool:
        for name, files in sets.items():
            out = list(progress(pool.imap(_meta, files, chunksize=16), len(files), f"metadata {name}"))
            hits = [(f, m) for f, m in out if m]
            rows.append(["metadata-check, eof-check", name, len(files), len(hits), " | ".join(f"{os.path.basename(f)}: {m}" for f, m in hits[:5])])
        files = sorted(f for s in LSB_SETS for f in glob.glob(f"{E}/{s}/cover/*"))
        out = [r for r in progress(pool.imap(_pixels, files, chunksize=16), len(files), "openstego/silenteye") if r[1] is not None]
        hits = [(f, m) for f, m in out if m]
        rows.append(["openstego-check, silenteye-check", "LSB sets (covers)", len(out), len(hits), " | ".join(f"{os.path.basename(f)}: {m}" for f, m in hits[:5])])
    write_csv("tools_fp.csv", ["checks", "set", "images", "found", "examples"], rows)
# }}}

def table():
    print("\n## Tool signatures: stegos")
    print("| Tool | File | Kind | Found without the password | Found with the password |\n|---|---|---|---|---|")
    for r in read_csv("tools.csv"):
        print(f"| {r['tool']} | {r['file']} | {r['kind']} | {r['found'] or '-'} | {r['found_with_password'] or '-'} |")
    try:
        print("\n## Steghide without the passphrase")
        for r in read_csv("tools_steghide.csv"):
            print(f"| {r['file']} | {r['found']} | {r['summary']} | seeds {r['seeds']} (passphrase {r['seed_of_passphrase']}) |")
    except FileNotFoundError:
        pass
    try:
        print("\n## Tool signatures: false positives (covers)")
        for r in read_csv("tools_fp.csv"):
            print(f"| {r['checks']} | {r['set']} | {r['images']} | {r['found']} | {r['examples']} |")
    except FileNotFoundError:
        pass

if __name__ == "__main__":
    mode = sys.argv[1:] or ["stegos"]
    {"stegos": stegos, "steghide-search": steghide_search, "false-positives": false_positives,
     "table": table}[mode[0]]()
