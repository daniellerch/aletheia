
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
# }}}



# {{{ _print_lsbr()
def _print_lsbr(payloads, threshold=None, color_note=None, aump_stats=None):
    """ Prints the payload estimates of an LSB replacement attack and its
        verdict: any channel from `threshold` when one is given, otherwise
        aletheialib.attacks.lsbr_decision() with the AUMP statistics """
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
    if decision == "unreliable":
        print("No verdict: negative estimate, the image does not fit the model of the attack")
    elif decision == "stego":
        print("Hidden data found")
    else:
        print("No hidden data found")
    if color_note and len(payloads) == 3:
        print(color_note)
# }}}

def _aump_stats(I, threshold):
    """ AUMP statistics of each channel, needed by the default verdict """
    import aletheialib.attacks
    if threshold is not None:
        return None
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    return [aletheialib.attacks.aump_image(X)[0] for X in planes]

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
"  - aump:          AUMP detector.\n"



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
    I = _read_planes(sys.argv[2])
    if I.ndim == 2:
        payloads = [aletheialib.attacks.spa_image(I, None)]
    else:
        payloads = [aletheialib.attacks.spa_image(I, c) for c in range(3)]
    _print_lsbr(payloads, threshold, _SPA_RS_NOTE, _aump_stats(I, threshold))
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
    I = _read_planes(sys.argv[2])
    if I.ndim == 2:
        payloads = [aletheialib.attacks.rs_image(I, None)]
    else:
        payloads = [aletheialib.attacks.rs_image(I, c) for c in range(3)]
    _print_lsbr(payloads, threshold, _SPA_RS_NOTE, _aump_stats(I, threshold))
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
    I = _read_planes(sys.argv[2])
    if threshold is None:
        payloads, aump_stats = aletheialib.attacks.lsbr_estimates(I)
    elif I.ndim == 2:
        payloads, aump_stats = [aletheialib.attacks.ws_image(I)], None
    else:
        payloads, aump_stats = [aletheialib.attacks.ws_image(I[:,:,c]) for c in range(3)], None
    _print_lsbr(payloads, threshold, aump_stats=aump_stats)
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

    I = _read_planes(sys.argv[2])
    if I.ndim == 2:
        planes = [("", I)]
    else:
        planes = [(" in channel "+n, I[:,:,c]) for c, n in enumerate("RGB")]

    found = False
    for name, X in planes:
        stat, payload = aletheialib.attacks.aump_image(X)
        if np.isnan(stat):
            print("No verdict"+name+": all the blocks have saturated pixels")
        elif stat >= threshold:
            found = True
            print("Hidden data found"+name+". Estimated payload:", round(payload,3),
                  "(AUMP statistic: "+str(round(stat,3))+")")
    if not found:
        print("No hidden data found")
    sys.exit(0)
# }}}


# {{{ spa_score
def spa_detect(p):
    f, threshold = p
    I = _read_planes(f)
    if len(I.shape)==2:
        bitrate = aletheialib.attacks.spa_image(I, None)
    else:
        bitrate_R = aletheialib.attacks.spa_image(I, 0)
        bitrate_G = aletheialib.attacks.spa_image(I, 1)
        bitrate_B = aletheialib.attacks.spa_image(I, 2)
        bitrate = max(bitrate_R, bitrate_G, bitrate_B)

    if bitrate < threshold:
        return False
    return True

def spa_score():

    if len(sys.argv)<4:
        print(sys.argv[0], "spa-score <test-cover-dir> <test-stego-dir> [threshold]\n")
        print("     test-cover-dir:    Directory containing cover images")
        print("     test-stego-dir:    Directory containing stego images")
        print("     threshold:         Threshold on any channel (default: the rule of the ws command)")
        print("")
        sys.exit(0)

    cover_dir=sys.argv[2]
    stego_dir=sys.argv[3]

    cover_files = _lsb_files(sorted(glob.glob(os.path.join(cover_dir, '*'))))
    stego_files = _lsb_files(sorted(glob.glob(os.path.join(stego_dir, '*'))))

    threshold = _threshold_arg(4)

    batch=1000
    n_core = cpu_count()

    # Process thread pool in batches
    pred_cover = []
    for i in range(0, len(cover_files), batch):
        params_batch = zip(cover_files[i:i+batch], [threshold]*batch)
        pool = ThreadPool(n_core)
        pred_cover += pool.map(spa_detect, params_batch)
        pool.close()
        pool.terminate()
        pool.join()

    pred_stego = []
    for i in range(0, len(stego_files), batch):
        params_batch = zip(stego_files[i:i+batch], [threshold]*batch)
        pool = ThreadPool(n_core)
        pred_stego += pool.map(spa_detect, params_batch)
        pool.close()
        pool.terminate()
        pool.join()

    ok = np.sum(np.array(pred_cover)==0)+np.sum(np.array(pred_stego)==1)
    score = ok/(len(pred_cover)+len(pred_stego))
    print("score:", score)

# }}}

# {{{ ws_score
def ws_detect(p):
    f, threshold = p

    if not aletheialib.utils.is_valid_image(f):
        print("Please, provide a valid image:", f)
        return False

    I = _read_planes(f)
    if threshold is not None:
        planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
        return max(aletheialib.attacks.ws_image(X) for X in planes) >= threshold
    return aletheialib.attacks.lsbr_decision(*aletheialib.attacks.lsbr_estimates(I)) == "stego"


def ws_score():

    if len(sys.argv)<4:
        print(sys.argv[0], "ws-score <test-cover-dir> <test-stego-dir> [threshold]\n")
        print("     test-cover-dir:    Directory containing cover images")
        print("     test-stego-dir:    Directory containing stego images")
        print("     threshold:         Threshold on any channel (default: the rule of the ws command)")
        print("")
        sys.exit(0)

    cover_dir=sys.argv[2]
    stego_dir=sys.argv[3]

    cover_files = _lsb_files(sorted(glob.glob(os.path.join(cover_dir, '*'))))
    stego_files = _lsb_files(sorted(glob.glob(os.path.join(stego_dir, '*'))))

    threshold = _threshold_arg(4)


    batch=1000
    n_core = cpu_count()

    # Process thread pool in batches
    pred_cover = []
    for i in range(0, len(cover_files), batch):
        params_batch = zip(cover_files[i:i+batch], [threshold]*batch)
        pool = ThreadPool(n_core)
        pred_cover += pool.map(ws_detect, params_batch)
        pool.close()
        pool.terminate()
        pool.join()

    pred_stego = []
    for i in range(0, len(stego_files), batch):
        params_batch = zip(stego_files[i:i+batch], [threshold]*batch)
        pool = ThreadPool(n_core)
        pred_stego += pool.map(ws_detect, params_batch)
        pool.close()
        pool.terminate()
        pool.join()

    ok = np.sum(np.array(pred_cover)==0)+np.sum(np.array(pred_stego)==1)
    score = ok/(len(pred_cover)+len(pred_stego))
    print("score:", score)

# }}}





