import os
import sys
import time

doc = "\n" \
"  Quick scan of a directory (without models):\n" \
"  - scan:      One line per image with what the quick checks find."


# Verdicts of an image, from the most severe finding
SCAN_VERDICTS = {
    "danger": "Hidden data detected",
    "warn": "Possible hidden data",
    "safe": "Nothing found",
    "skip": "Not checked",
}
SCAN_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff",
                   ".pgm", ".ppm", ".webp")


def _scan_files(path):
    """ The images of a directory and its subdirectories, by name """
    files = []
    for root, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            if name.lower().endswith(SCAN_EXTENSIONS):
                files.append(os.path.join(root, name))
    return files


def _lsbr_finding(I, mask):
    """ LSB replacement: the WS estimates confirmed by AUMP (the verdict of
        the ws command), or a message written sequentially from the first
        pixel (WS by prefixes). (tone, text) or None. A statistical estimate,
        not a proof: always a possible finding (about 1% of the covers of
        the public sets give one, and some images decompressed from a JPEG
        give large estimates) """
    import numpy as np
    import aletheialib.attacks as A
    planes = I[:, :, :3] if I.ndim == 3 else I
    payloads, aump_stats = A.lsbr_estimates(planes, mask)
    decision = A.lsbr_decision(payloads, aump_stats)
    seq = A.ws_sequential(planes, mask)
    if seq["found"]:
        return "warn", A.ws_sequential_message(seq)
    if decision != "stego":
        return None
    if min(payloads) >= A.LSBR_ALL_THRESHOLD:
        payload = float(np.mean(payloads))
    else:
        payload = max(payloads)
    return "warn", f"LSB replacement, estimated payload {payload:.2f} (WS confirmed by AUMP)"


def scan_image(path):
    """ The quick checks of an image: the signatures and data that do not
        need a model (data after the end, metadata, messages in the LSBs,
        OpenStego, SilentEye, transparency, LSB matching in synthetic
        images) and LSB replacement (WS confirmed by AUMP). Returns a dict
        with 'verdict' (danger, warn, safe or skip), 'findings' [(tone,
        text)] and 'error' """
    import numpy as np
    from imageio import imread
    import aletheialib.attacks as A
    import aletheialib.utils as U
    from aletheialib import stego_tools
    from aletheialib.options.structural import _lsb_image_error, synthetic_read

    out = {"verdict": "skip", "findings": [], "error": None}
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.verify()
    except Exception:
        out["error"] = "not a valid image"
        return out
    if U.image_type_error(path):
        out["error"] = U.image_type_error(path)
        return out
    if not U.is_8bit_image(path):
        out["error"] = "more than 8 bits per sample"
        return out
    findings = out["findings"]

    info = A.appended_data(path)
    if info and info["size"] > 0 and not info["camera"]:
        findings.append(("danger", A.appended_data_message(info)))
    for level, message in A.metadata_findings(path) or []:
        findings.append(("danger" if level == "danger" else "warn", message))

    if not _lsb_image_error(path):
        raw = np.asarray(imread(path))
        I = raw[:, :, 0] if raw.ndim == 3 and raw.shape[2] in [1, 2] else raw
        for m in A.lsb_messages(I):
            findings.append(("danger", A.lsb_message_summary(I, m)))
        rgb = np.asarray(Image.open(path).convert("RGB"))
        r = stego_tools.openstego_check(rgb)
        if r:
            findings.append(("danger", stego_tools.openstego_summary(r)))
        r = stego_tools.silenteye_check(rgb)
        if r:
            findings.append(("danger", stego_tools.silenteye_summary(r)))
        if raw.ndim == 3 and raw.shape[2] in [2, 4]:
            r = A.transparency_check(raw)
            if r["found"]:
                for line in A.transparency_messages(r):
                    if line.startswith("Hidden data found: "):
                        findings.append(("danger", line[len("Hidden data found: "):]))
                for m in r["messages"]:
                    findings.append(("danger", "Hidden data found in the transparent pixels: "
                                     + A.transparent_message_summary(raw, m)))
        f = _lsbr_finding(I, A.opaque_mask(raw))
        if f:
            findings.append(f)

    S, err = synthetic_read(path)
    if not err:
        r = A.synthetic_check(S)
        if r["verdict"] == "stego":
            findings.append(("danger", A.synthetic_check_message(r)))

    tones = [t for t, _ in findings]
    out["verdict"] = "danger" if "danger" in tones else ("warn" if "warn" in tones else "safe")
    return out


def _scan_init():
    # One thread per process: the processes already use all the cores
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass

def _scan_one(path):
    try:
        return path, scan_image(path)
    except Exception as e:
        return path, {"verdict": "skip", "findings": [], "error": str(e) or type(e).__name__}


def scan():
    if len(sys.argv) not in (3, 4):
        print(sys.argv[0], "scan <dir> [output.csv]\n")
        print("     Quick scan of the images of a directory and its subdirectories,")
        print("     without models: data after the end of the image, metadata and")
        print("     encoder signatures, messages in the LSBs, OpenStego, SilentEye,")
        print("     transparency, LSB matching in synthetic images and LSB replacement")
        print("     (WS confirmed by AUMP), a statistical estimate that is always shown as")
        print("     possible hidden data. One line per image with the verdict and the")
        print("     findings; with output.csv, also a CSV file. An image without")
        print("     findings may still contain data hidden by adaptive methods, that only")
        print("     the models (auto) detect. It runs WORKERS processes.")
        print("")
        sys.exit(0)

    path = sys.argv[2]
    if not os.path.isdir(path):
        print("Please, provide a valid directory")
        sys.exit(1)
    files = _scan_files(path)
    if not files:
        print("No images found")
        sys.exit(0)

    from multiprocessing import Pool
    workers = int(os.environ.get("WORKERS", min(os.cpu_count() or 1, 8)))
    total = len(files)
    sys.stderr.write(f"Scanning {total} images with {workers} processes\n")
    t0 = time.time()
    results = []
    counts = dict.fromkeys(SCAN_VERDICTS, 0)
    tty = sys.stderr.isatty()
    with Pool(workers, initializer=_scan_init) as pool:
        for i, (f, r) in enumerate(pool.imap(_scan_one, files, chunksize=4)):
            results.append((f, r))
            counts[r["verdict"]] += 1
            name = os.path.relpath(f, path)
            line = f"{name}: {SCAN_VERDICTS[r['verdict']]}"
            if r["error"]:
                line += f" ({r['error']})"
            if r["findings"]:
                line += ": " + "; ".join(text for _, text in r["findings"])
            if tty:
                sys.stderr.write("\r\033[K")
            print(line, flush=True)
            done = i + 1
            e = time.time() - t0
            progress = (f"Images: {done}/{total} ({100*done/total:.1f}%), "
                        f"~{e/done*(total-done)/60:.1f} min left")
            if tty:
                sys.stderr.write(progress + "\r")
            elif done % 100 == 0 or done == total:
                sys.stderr.write(progress + "\n")
            sys.stderr.flush()
    if tty:
        sys.stderr.write("\r\033[K")

    print("")
    print(", ".join(f"{SCAN_VERDICTS[k]}: {v}" for k, v in counts.items()))
    print("Only the quick checks were run: an image without findings may still")
    print("contain data hidden by adaptive methods (use auto on it).")

    if len(sys.argv) == 4:
        import csv
        with open(sys.argv[3], "w", newline="") as fo:
            w = csv.writer(fo)
            w.writerow(["file", "size_bytes", "verdict", "findings", "error"])
            for f, r in results:
                w.writerow([os.path.relpath(f, path), os.path.getsize(f), SCAN_VERDICTS[r["verdict"]],
                            " | ".join(text for _, text in r["findings"]), r["error"] or ""])
        print(f"Results saved in {sys.argv[3]}")
