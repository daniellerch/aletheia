
import os
import glob
import sys

import numpy as np
import aletheialib.utils
import aletheialib.attacks
from aletheialib.utils import download_octave_code

from imageio import imread
from multiprocessing import Pool as ThreadPool 
from multiprocessing import cpu_count

from PIL import Image
import aletheialib.octave_interface as O

# {{{ _lsb_image_error()
def _lsb_image_error(path):
    """ Error message if the structural LSB attacks can not analyze the
        image, or None. A JPEG is rejected: a message hidden in the LSB of
        the pixels does not survive JPEG compression, and the decompressed
        pixels give false positives """
    if aletheialib.utils.is_palette_image(path):
        return aletheialib.utils.PALETTE_ERROR[0].upper()+aletheialib.utils.PALETTE_ERROR[1:]
    if not aletheialib.utils.is_valid_image(path):
        return "Please, provide a valid image"
    if aletheialib.utils.is_jpeg_file(path):
        return ("JPEG images can not be analyzed with LSB replacement attacks: "
                "use an uncompressed image (PNG, BMP, TIFF, PGM...)")
    return None

def _lsb_files(files):
    """ Files that the structural LSB attacks can analyze """
    ok = []
    for f in files:
        err = _lsb_image_error(f)
        if err:
            print("WARNING: image ignored:", f, "-", err)
        else:
            ok.append(f)
    return ok
# }}}

# {{{ _read_planes()
def _read_planes(path):
    """ Read an image as gray (HxW) or color (HxWx3+). Gray images with an
        alpha channel (HxWx2) are returned as gray """
    I = np.asarray(imread(path))
    if I.ndim == 3 and I.shape[2] in [1, 2]:
        I = I[:,:,0]
    return I

def _read_planes_mask(path):
    """ _read_planes() and the pixels that are not fully transparent (None
        if all of them are analyzed) """
    I = np.asarray(imread(path))
    mask = aletheialib.attacks.opaque_mask(I)
    if mask is not None:
        n = int(np.count_nonzero(~mask))
        print(f"Transparent pixels left out: {n} ({100*n/mask.size:.1f}%); "
              "use transparency-check to analyze them")
    return _read_planes(path), mask
# }}}



# {{{ _print_lsbr()
def _print_lsbr(payloads, threshold=None, color_note=None, aump_stats=None, sequential=None):
    """ Prints the payload estimates of an LSB replacement attack and its
        verdict: any channel from `threshold` when one is given, otherwise
        aletheialib.attacks.lsbr_decision() with the AUMP statistics, or a
        sequential message found by aletheialib.attacks.ws_sequential() """
    import aletheialib.attacks
    labels = ["R", "G", "B"] if len(payloads) == 3 else [""]
    print("Estimated payload:", ", ".join(
        (l+" " if l else "")+str(round(v, 3)) for l, v in zip(labels, payloads)))
    if threshold is not None:
        found = [l for l, v in zip(labels, payloads) if v >= threshold]
        if not found:
            print("No hidden data found")
        elif labels == [""]:
            print("Hidden data found")
        else:
            print("Hidden data found in channel", ", ".join(found))
        return
    decision = aletheialib.attacks.lsbr_decision(payloads, aump_stats)
    if sequential and sequential["found"]:
        decision = "stego"
    if decision == "unreliable":
        print("No verdict: negative estimate, the image does not fit the model of the attack")
    elif decision == "stego":
        print("Hidden data found")
    else:
        print("No hidden data found")
    if sequential and sequential["found"]:
        print(aletheialib.attacks.ws_sequential_message(sequential))
    if color_note and len(payloads) == 3:
        print(color_note)
# }}}

def _aump_stats(I, threshold, mask=None):
    """ AUMP statistics of each channel, needed by the default verdict """
    import aletheialib.attacks
    if threshold is not None:
        return None
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    return [aletheialib.attacks.aump_image(X, mask=mask)[0] for X in planes]

def _threshold_arg(i=3):
    if len(sys.argv) > i:
        threshold = float(sys.argv[i])
        print("Using threshold:", threshold, "on any channel")
        return threshold
    return None

_SPA_RS_NOTE = ("Note: in color images SPA and RS give many false positives; "
                "WS is more reliable (see README-ATTACKS.md)")

doc = "\n" \
"  Structural LSB detectors (Statistical attacks to LSB replacement):\n" \
"  - spa:           Sample Pairs Analysis.\n" \
"  - rs:            RS attack.\n" \
"  - ws:            Weighted Stego Attack.\n" \
"  - triples:       Triples Attack.\n" \
"  - aump:          AUMP detector.\n" \
"  - spa-score:     Accuracy of SPA on a set of cover and stego images.\n" \
"  - ws-score:      Accuracy of WS on a set of cover and stego images.\n" \
"\n" \
"  JPEG compatibility (uncompressed images that come from a JPEG):\n" \
"  - jpeg-compatibility: Detect pixels modified after decompressing a JPEG.\n" \
"\n" \
"  Robust steganography (quantization index modulation):\n" \
"  - qim-check:     Detect QIM and similar robust embedding (DCT, wavelet, JPEG).\n" \
"\n" \
"  Synthetic images (graphics, icons, drawings, screenshots):\n" \
"  - synthetic-check: Detect ±1 changes (LSB matching) in the flat areas.\n"



# {{{ spa()
def spa():
    if len(sys.argv)<3:
        print(sys.argv[0], "spa <image> [threshold]\n")
        sys.exit(0)

    import aletheialib.utils
    import aletheialib.attacks
    from imageio import imread

    err = _lsb_image_error(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)

    threshold = _threshold_arg()
    I, mask = _read_planes_mask(sys.argv[2])
    if I.ndim == 2:
        payloads = [aletheialib.attacks.spa_image(I, None, mask)]
    else:
        payloads = [aletheialib.attacks.spa_image(I, c, mask) for c in range(3)]
    _print_lsbr(payloads, threshold, _SPA_RS_NOTE, _aump_stats(I, threshold, mask))
    sys.exit(0)
# }}}

# {{{ rs()
def rs():
    if len(sys.argv)<3:
        print(sys.argv[0], "rs <image> [threshold]\n")
        sys.exit(0)

    import numpy as np
    import aletheialib.utils
    import aletheialib.attacks
    from imageio import imread

    err = _lsb_image_error(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)

    threshold = _threshold_arg()
    I, mask = _read_planes_mask(sys.argv[2])
    if I.ndim == 2:
        payloads = [aletheialib.attacks.rs_image(I, None, mask)]
    else:
        payloads = [aletheialib.attacks.rs_image(I, c, mask) for c in range(3)]
    _print_lsbr(payloads, threshold, _SPA_RS_NOTE, _aump_stats(I, threshold, mask))
    sys.exit(0)
# }}}

# {{{ ws()
def ws(): 
    if len(sys.argv)<3:
        print(sys.argv[0], "ws <image> [threshold]\n")
        sys.exit(0)

    err = _lsb_image_error(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)

    threshold = _threshold_arg()
    I, mask = _read_planes_mask(sys.argv[2])
    sequential = None
    if threshold is None:
        payloads, aump_stats = aletheialib.attacks.lsbr_estimates(I[:,:,:3] if I.ndim == 3 else I, mask)
        sequential = aletheialib.attacks.ws_sequential(I[:,:,:3] if I.ndim == 3 else I, mask)
    elif I.ndim == 2:
        payloads, aump_stats = [aletheialib.attacks.ws_image(I, mask)], None
    else:
        payloads, aump_stats = [aletheialib.attacks.ws_image(I[:,:,c], mask) for c in range(3)], None
    _print_lsbr(payloads, threshold, aump_stats=aump_stats, sequential=sequential)
    sys.exit(0)
# }}}

# {{{ triples()
def triples():

    if len(sys.argv)<3:
        print(sys.argv[0], "triples <image> [threshold]\n")
        sys.exit(0)

    download_octave_code("TRIPLES")

    err = _lsb_image_error(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)


    threshold=0.05
    if len(sys.argv) == 4:
        threshold = float(sys.argv[3])
    print("Using threshold:", threshold)

    path = aletheialib.utils.absolute_path(sys.argv[2])
    im=Image.open(path)
    if im.mode in ['RGB', 'RGBA', 'RGBX']:
        beta_R = O._attack('TRIPLES', path, params={"channel":1})["data"][0][0]
        beta_G = O._attack('TRIPLES', path, params={"channel":2})["data"][0][0]
        beta_B = O._attack('TRIPLES', path, params={"channel":3})["data"][0][0]
        alpha_R = beta_R*2
        alpha_G = beta_G*2
        alpha_B = beta_B*2


        if alpha_R<threshold and alpha_G<threshold and alpha_B<threshold:
            print("No hidden data found")

        if alpha_R>=threshold:
            print("Hidden data found in channel R", round(alpha_R,3))
        if alpha_G>=threshold:
            print("Hidden data found in channel G", round(alpha_G,3))
        if alpha_B>=threshold:
            print("Hidden data found in channel B", round(alpha_B,3))

    else:
        beta = O._attack('TRIPLES', path, params={"channel":1})["data"][0][0]
        alpha = beta*2
        if alpha>=threshold:
            print("Hidden data found", round(alpha,3))
        else:
            print("No hidden data found")

    sys.exit(0)
# }}}

# {{{ aump()
def aump():
    if len(sys.argv)<3:
        print(sys.argv[0], "aump <image> [threshold]\n")
        sys.exit(0)

    err = _lsb_image_error(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)

    threshold = aletheialib.attacks.AUMP_THRESHOLD
    if len(sys.argv) == 4:
        threshold = float(sys.argv[3])
    print("Using threshold:", threshold)

    I, mask = _read_planes_mask(sys.argv[2])
    if I.ndim == 2:
        planes = [("", I)]
    else:
        planes = [(" in channel "+n, I[:,:,c]) for c, n in enumerate("RGB")]

    found = False
    stats = []
    for name, X in planes:
        stat, payload = aletheialib.attacks.aump_image(X, mask=mask)
        stats.append((name[-1:], stat))
        if np.isnan(stat):
            print("No verdict"+name+": all the blocks have saturated pixels")
        elif stat >= threshold:
            found = True
            print("Hidden data found"+name+". Estimated payload:", round(payload,3),
                  "(AUMP statistic: "+str(round(stat,3))+")")
    if not found:
        print("No hidden data found (AUMP statistic: "+", ".join(
            (l+" " if l else "")+str(round(v, 3)) for l, v in stats if not np.isnan(v))+")")
    sys.exit(0)
# }}}


# {{{ spa_score / ws_score
def spa_detect(p):
    f, threshold = p
    I = _read_planes(f)
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    if I.ndim == 2:
        payloads = [aletheialib.attacks.spa_image(I, None)]
    else:
        payloads = [aletheialib.attacks.spa_image(I, c) for c in range(3)]
    if threshold is not None:
        return max(payloads) >= threshold
    aump_stats = [aletheialib.attacks.aump_image(X)[0] for X in planes]
    return aletheialib.attacks.lsbr_decision(payloads, aump_stats) == "stego"

def ws_detect(p):
    f, threshold = p
    I = _read_planes(f)
    if threshold is not None:
        planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
        return max(aletheialib.attacks.ws_image(X) for X in planes) >= threshold
    if aletheialib.attacks.lsbr_decision(*aletheialib.attacks.lsbr_estimates(I)) == "stego":
        return True
    return aletheialib.attacks.ws_sequential(I[:,:,:3] if I.ndim == 3 else I)["found"]

def _score(command, detect):
    """ Accuracy of an attack on a directory of covers and one of stego
        images """
    if len(sys.argv)<4:
        print(sys.argv[0], command, "<test-cover-dir> <test-stego-dir> [threshold]\n")
        print("     test-cover-dir:    Directory containing cover images")
        print("     test-stego-dir:    Directory containing stego images")
        print("     threshold:         Threshold on any channel (default: the verdict rule, see README-ATTACKS.md)")
        print("")
        sys.exit(0)

    cover_files = _lsb_files(sorted(glob.glob(os.path.join(sys.argv[2], '*'))))
    stego_files = _lsb_files(sorted(glob.glob(os.path.join(sys.argv[3], '*'))))
    threshold = _threshold_arg(4)

    with ThreadPool(cpu_count()) as pool:
        pred_cover = np.array(pool.map(detect, [(f, threshold) for f in cover_files]), dtype=bool)
        pred_stego = np.array(pool.map(detect, [(f, threshold) for f in stego_files]), dtype=bool)

    ok_cover, ok_stego = int(np.sum(~pred_cover)), int(np.sum(pred_stego))
    if len(pred_cover):
        print(f"Covers reported as cover: {ok_cover}/{len(pred_cover)} ({ok_cover/len(pred_cover)*100:.1f}%)")
    if len(pred_stego):
        print(f"Stego images reported as stego: {ok_stego}/{len(pred_stego)} ({ok_stego/len(pred_stego)*100:.1f}%)")
    print("score:", (ok_cover+ok_stego)/(len(pred_cover)+len(pred_stego)))

def spa_score():
    _score("spa-score", spa_detect)

def ws_score():
    _score("ws-score", ws_detect)
# }}}


# {{{ jpeg_compatibility
def jpeg_compatibility_message(r):
    """ One line describing the result of attacks.jpeg_compatibility() """
    if r["verdict"] == "synthetic":
        return ("No verdict: synthetic image (flat colors with sharp edges), where the "
                "attack gives false positives; use synthetic-check")
    if r["verdict"] == "no-jpeg":
        return "Not applicable: the image does not come from a JPEG"
    if r["verdict"] == "quality-too-high":
        return (f"No verdict: it comes from a JPEG ({r['table']}), but the quality "
                "is too high for the attack")
    if r["verdict"] == "too-few-blocks":
        return "No verdict: too few blocks without clipped pixels"
    where = f"comes from a JPEG ({r['table']})"
    if r["grid"] != (0, 0):
        where += f", grid shifted by {r['grid'][0]} rows and {r['grid'][1]} columns (cropped)"
    if r["verdict"] == "stego":
        return (f"Hidden data found: the image {where}, and {r['incompatible']} of "
                f"{r['blocks']} blocks were modified after the decompression")
    return f"No hidden data found: the image {where}, and all its blocks are compatible" \
        if r["incompatible"] == 0 else \
        f"No hidden data found: the image {where}; {r['incompatible']} of {r['blocks']} blocks incompatible"

def jpeg_compatibility():
    if len(sys.argv) != 3:
        print(sys.argv[0], "jpeg-compatibility <image|dir>\n")
        print("     For uncompressed images (PNG, BMP, TIFF...) made by decompressing a JPEG:")
        print("     finds the quantization table and the blocks modified afterwards.")
        print("")
        sys.exit(0)
    path = sys.argv[2]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    elif os.path.isfile(path):
        files = [path]
    else:
        print("Please, provide a valid image or directory!\n")
        sys.exit(1)
    for f in files:
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        err = _lsb_image_error(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        I = _read_planes(f)
        r = aletheialib.attacks.jpeg_compatibility(I)
        print(prefix+jpeg_compatibility_message(r))
    sys.exit(0)
# }}}


# {{{ qim_check
def qim_check_message(r, jpeg_file=False):
    """ One line describing the result of attacks.qim_check() or
        attacks.qim_check_jpeg() """
    if r["verdict"] == "synthetic":
        return ("No verdict: synthetic image (flat colors with sharp edges), where the "
                "attack gives false positives; use synthetic-check")
    if jpeg_file:
        if r["verdict"] == "stego":
            n = len(r["positions"])
            return (f"Hidden data found: lattice of QIM without dither, delta {r['delta']} "
                    f"quantization steps, in {n} frequenc{'y' if n == 1 else 'ies'} "
                    f"({', '.join(r['positions'][:4])}{', ...' if n > 4 else ''}; z {r['score']:.1f})")
        return f"No lattice of QIM found (z {r['score']:.1f})"
    if r["verdict"] == "jpeg":
        return ("No verdict: the image comes from a JPEG, whose 8x8 grid hides the one of "
                "QIM. JPEG compatibility: " + jpeg_compatibility_message(r["jpeg"]))
    where = "the 8x8 DCT" if r["domain"] == "dct" else \
            f"the Haar wavelet (level {r['domain'][3:]})"
    if r["verdict"] == "stego" and r["jpeg"]:
        return (f"Hidden data found: the image has traces of a JPEG, but its luminance "
                f"fits no JPEG and has changes aligned with the grid of {where} "
                f"(score {r['score']:.1f})")
    if r["verdict"] == "stego":
        if r["lattice"]:
            n = len(r["positions"])
            return (f"Hidden data found: lattice of QIM without dither, delta about "
                    f"{r['delta']:g}, in {where}: {n} position{'s' if n != 1 else ''} "
                    f"({', '.join(r['positions'][:4])}{', ...' if n > 4 else ''}; "
                    f"score {r['score']:.1f})")
        return (f"Hidden data found: changes aligned with the grid of {where} "
                f"(score {r['score']:.1f}), as dither modulation, DC-QIM or STDM leave")
    return f"No hidden data found (score {r['score']:.1f})"

def qim_check():
    if len(sys.argv) != 3:
        print(sys.argv[0], "qim-check <image|dir>\n")
        print("     Robust embedding with quantization index modulation (QIM) and similar")
        print("     schemes. Uncompressed images: a lattice in the 8x8 DCT or the Haar")
        print("     wavelet, compared with the same measure in a shifted grid. JPEG")
        print("     images: a lattice in the quantized DCT coefficients. Dithered QIM in")
        print("     JPEG coefficients is not detected (see README-ATTACKS.md).")
        print("")
        sys.exit(0)
    path = sys.argv[2]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    elif os.path.isfile(path):
        files = [path]
    else:
        print("Please, provide a valid image or directory!\n")
        sys.exit(1)
    jpeg_toolbox = False
    for f in files:
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        if aletheialib.utils.is_palette_image(f):
            print(prefix+"Not checked: "+aletheialib.utils.PALETTE_ERROR)
            continue
        if not aletheialib.utils.is_valid_image(f):
            print(prefix+"Not checked: not a valid image")
            continue
        if aletheialib.utils.is_jpeg_file(f):
            if not jpeg_toolbox:
                aletheialib.utils.download_octave_jpeg_toolbox()
                jpeg_toolbox = True
            print(prefix+qim_check_message(aletheialib.attacks.qim_check_jpeg(f), True))
        else:
            print(prefix+qim_check_message(aletheialib.attacks.qim_check(_read_planes(f))))
    sys.exit(0)
# }}}


# {{{ synthetic_check
def synthetic_read(path):
    """ The image for synthetic_check(), or an error. Palette images are
        converted to RGB (RGBA if they have transparency): a ±1 change of
        the colors is what is looked for, not a message in the indices """
    if aletheialib.utils.is_palette_image(path):
        im = Image.open(path)
        im = im.convert("RGBA" if im.mode == "PA" or "transparency" in im.info else "RGB")
        return np.asarray(im), None
    if not aletheialib.utils.is_valid_image(path):
        return None, "not a valid image"
    if aletheialib.utils.is_jpeg_file(path):
        return None, ("a JPEG file does not keep ±1 changes in the pixels (for an "
                      "image that comes from a JPEG, use jpeg-compatibility)")
    return np.asarray(imread(path)), None

def synthetic_check():
    if len(sys.argv) != 3:
        print(sys.argv[0], "synthetic-check <image|dir>\n")
        print("     For synthetic images (graphics, icons, drawings, diagrams, screenshots):")
        print("     finds the ±1 changes of LSB matching in the areas of a flat color.")
        print("     Photographs and other natural images get no verdict.")
        print("")
        sys.exit(0)
    path = sys.argv[2]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    elif os.path.isfile(path):
        files = [path]
    else:
        print("Please, provide a valid image or directory!\n")
        sys.exit(1)
    for f in files:
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        I, err = synthetic_read(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        r = aletheialib.attacks.synthetic_check(I)
        print(prefix+aletheialib.attacks.synthetic_check_message(r))
    sys.exit(0)
# }}}
