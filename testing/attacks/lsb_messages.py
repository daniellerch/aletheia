"""Messages written sequentially in the LSBs (lsb-check): false positives on
the covers and on the random LSB embeddings of the LSB sets and on the
uncompressed images of SYSTEM_IMAGES, and detection of messages of several
kinds written in random layouts. Run after prepare.py."""
from common import *
import io, random, base64, zipfile, subprocess, warnings, contextlib
from multiprocessing import Pool
from imageio import imread
import aletheialib.attacks as A
from aletheialib.options.tools import _lsb_read
warnings.filterwarnings("ignore")

def found(path):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            I, err = _lsb_read(path)
        if err or (I.ndim == 3 and I.shape[2] > 4):
            return None
        return bool(A.lsb_messages(I))
    except Exception:
        return None

def false_positives(name, files):
    with Pool(WORKERS) as p:
        r = [x for x in p.map(found, files, chunksize=16) if x is not None]
    print(f"| {name} | {len(r)} | {sum(r)} |")

def embed(I, layout, payload):
    """ Writes payload from the first pixel in a layout of lsb_messages() """
    bits, name, scan, order = layout.split(",")
    bits = int(bits[1:])
    J = I[:,:,None] if I.ndim == 2 else I
    chans = [0] if name == "gray" else ["RGBA".index(c) for c in name]
    B = np.unpackbits(np.frombuffer(payload, np.uint8),
                      bitorder="little" if order == "lsb" else "big").reshape(-1, bits)
    w = [1 << i for i in range(bits)] if order == "lsb" else [1 << (bits-1-i) for i in range(bits)]
    vals = (B*np.array(w)).sum(axis=1).astype(np.uint8)
    X = J.transpose(1, 0, 2) if scan == "columns" else (J[::-1] if scan == "rows-bottom-up" else J)
    X = np.ascontiguousarray(X)
    V = X.reshape(-1, J.shape[2])
    sel = V[:, chans].reshape(-1)
    sel[:len(vals)] = (sel[:len(vals)] & np.uint8(256-(1 << bits))) | vals
    V[:, chans] = sel.reshape(-1, len(chans))
    X = V.reshape(X.shape)
    X = X.transpose(1, 0, 2) if scan == "columns" else (X[::-1] if scan == "rows-bottom-up" else X)
    return X[:,:,0] if I.ndim == 2 else X

def messages(rng):
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.txt", "Meet me at the old bridge at midnight.")
    return {
        "English text": b"Meet me at the old bridge at midnight, bring the documents.",
        "Spanish text": "Nos vemos en la estación a las ocho. ¡No faltes, es importante!".encode(),
        "16 characters": b"Attack at dawn!!",
        "Credentials": b"user=admin pass=Tr0ub4dor&3 host=10.0.0.7",
        "Base64 (40 characters)": base64.b64encode(rng.randbytes(30)),
        "Hex (40 characters)": rng.randbytes(20).hex().encode(),
        "JSON": b'{"user": "alice", "key": "x9f3k2", "time": "2026-12-02"}',
        "ZIP file": z.getvalue(),
    }

def detection(per_set=15):
    rng = random.Random(900000)
    covers = [f for ds in LSB_SETS for f in rng.sample(sorted(glob.glob(f"{E}/{ds}/cover/*")), per_set)]
    ok, exact, prefix, tot = {}, {}, {}, {}
    for f in covers:
        I = np.asarray(imread(f))
        layouts = [l for l in A._lsb_layouts(1 if I.ndim == 2 else I.shape[2]) if not l.endswith("msb9")]
        for kind, msg in messages(rng).items():
            layout = rng.choice(layouts)
            header = rng.choice([b"", len(msg).to_bytes(4, "big"), len(msg).to_bytes(3, "little")])
            J = embed(I, layout, header+msg)
            hits = [m for m in A.lsb_messages(J) if m["layout"] == layout]
            tot[kind] = tot.get(kind, 0)+1
            ok[kind] = ok.get(kind, 0)+bool(hits)
            data = A.lsb_message_data(J, hits[0]) if hits else b""
            exact[kind] = exact.get(kind, 0)+(data == msg)
            prefix[kind] = prefix.get(kind, 0)+data.startswith(msg)
    print(f"\n## Messages in the LSBs: detection ({len(covers)} covers, random layout and header)")
    print("| Message | Detected | Recovered exactly | Recovered, with extra characters at the end |\n|---|---|---|---|")
    for k in tot:
        print(f"| {k} | {ok[k]}/{tot[k]} | {exact[k]}/{tot[k]} | {prefix[k]-exact[k]}/{tot[k]} |")

if __name__ == "__main__":
    print("\n## Messages in the LSBs: false positives")
    print("| Images | Checked | With a message |\n|---|---|---|")
    for ds in LSB_SETS:
        for cond in ["cover", "lsbr040", "seq010"]:
            false_positives(f"{ds} {cond}", sorted(glob.glob(f"{E}/{ds}/{cond}/*")))
    extra = os.environ.get("SYSTEM_IMAGES")
    if extra:
        files = subprocess.run(["find", extra, "-type", "f", "(", "-iname", "*.png", "-o", "-iname", "*.bmp",
                                "-o", "-iname", "*.tif", "-o", "-iname", "*.tiff", "-o", "-iname", "*.pgm",
                                "-o", "-iname", "*.ppm", ")"], capture_output=True, text=True).stdout.split("\n")
        false_positives(f"System ({extra})", [f for f in files if f])
    detection()
