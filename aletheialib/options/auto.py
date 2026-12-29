
import os
import sys
import glob
import aletheialib.utils
import numpy as np

from aletheialib.utils import download_octave_code
from aletheialib.utils import download_octave_jpeg_toolbox



doc = "\n" \
"  Automated tools:\n" \
"  - auto:      Try different steganalysis methods.\n" \
"  - dci:       Predict a set of images using DCI evaluation.\n" \
"  - dci-si:    Predict an image using the DCI-SI method."



# Probabilities are shown at most as 0.9: a model output is never certainty.
# Any value that would round to 1.0 is capped, not only an exact 1.
def _cap_probability(value):
    return min(value, 0.9) if value >= 0.95 else value

def _format_line(value, length, threshold=0.5, probability=True):
    # {{{
    if probability:
        value = _cap_probability(value)
    if value > threshold:
        return ("["+str(round(value,1))+"]").center(length, ' ')
    return str(round(value,1)).center(length, ' ')
    # }}}

def _format_line_2(value1, value2, length):
    # {{{
    value1 = _cap_probability(value1)
    v1 = str(round(value1,1))
    v2 = str(round(value2,1))
    if value1 > 0.5:
        return (f"[{v1}] ({v2})").center(length, ' ')
    return (f" {v1}  ({v2})").center(length, ' ')
    # }}}


def _lsbr_cell(path, length):
    """ LSBR column: WS payload estimate when aletheialib.attacks.lsbr_decision()
        (WS confirmed by AUMP) finds hidden data, 0 otherwise and '-' when the estimate is not reliable """
    import aletheialib.attacks
    from imageio import imread
    I = np.asarray(imread(path))
    mask = aletheialib.attacks.opaque_mask(I)
    if I.ndim == 3 and I.shape[2] in [1, 2]:
        I = I[:,:,0]
    if I.ndim == 3:
        I = I[:,:,:3]
    payloads, aump_stats = aletheialib.attacks.lsbr_estimates(I, mask)
    decision = aletheialib.attacks.lsbr_decision(payloads, aump_stats)
    if decision == "unreliable":
        return "-".center(length, ' ')
    if decision == "cover":
        return "0".center(length, ' ')
    # Spread over the three channels: their mean; in one channel: that one
    if min(payloads) >= aletheialib.attacks.LSBR_ALL_THRESHOLD:
        value = float(np.mean(payloads))
    else:
        value = max(payloads)
    return ("["+str(round(value, 2))+"]").center(length, ' ')


def _is_gray_image(path):
    """ Valid 8-bit grayscale image (with or without alpha) """
    from PIL import Image
    try:
        with Image.open(path) as image:
            gray = image.mode in ("L", "LA")
    except Exception:
        return False
    return (gray and aletheialib.utils.is_8bit_image(path)
            and not aletheialib.utils.image_type_error(path))


# {{{ _auto() v1
def _auto():

    if len(sys.argv)<3:
        print(sys.argv[0], "auto <image|dir> [dev]\n")
        sys.exit(0)

    if len(sys.argv)<4:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[3]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


    import aletheialib.models

    path = aletheialib.utils.absolute_path(sys.argv[2])

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, '*.*'))
    else:
        files = [path]

    nn = aletheialib.models.NN("effnetb0", inference=True)
    files = nn.filter_images(files)
    if len(files)==0:
        print("ERROR: please provide valid files")
        sys.exit(1)


    jpg_files = []
    bitmap_files = []
    for f in files:
        if aletheialib.utils.is_jpeg_file(f):
            jpg_files.append(f)
        else:
            bitmap_files.append(f)

    # TODO: Find model paths

    from aletheialib.models import load_model

    # JPG
    if len(jpg_files)>0:

        nn = load_model(nn, "effnetb0-A-alaska2-steghide")
        steghide_pred = nn.predict(jpg_files, 10)

        nn = load_model(nn, "effnetb0-A-alaska2-nsf5")
        nsf5_pred = nn.predict(jpg_files, 10)

        nn = load_model(nn, "effnetb0-A-alaska2-juniw")
        juniw_pred = nn.predict(jpg_files, 10)


        mx = 20
        print("")
        print(' '*mx + " Steghide   nsF5  J-UNIWARD *")
        print('-'*mx + "------------------------------")
        for i in range(len(jpg_files)):
            name = os.path.basename(nn.source_path(jpg_files[i]))
            if len(name)>mx:
                name = name[:mx-3]+"..."
            else:
                name = name.ljust(mx, ' ')
            
            print(name, 
                  _format_line(steghide_pred[i], 9),
                  _format_line(nsf5_pred[i], 8),
                  _format_line(juniw_pred[i], 8),
                  )



    # BITMAP
    if len(bitmap_files)>0:

        nn = load_model(nn, "effnetb0-A-alaska2-lsbr")
        lsbr_pred = nn.predict(bitmap_files, 10)

        nn = load_model(nn, "effnetb0-A-alaska2-lsbm")
        lsbm_pred = nn.predict(bitmap_files, 10)

        nn = load_model(nn, "effnetb0-A-alaska2-hill")
        hill_pred = nn.predict(bitmap_files, 10)



        mx = 20
        print("")
        print(' '*mx + "   LSBR      LSBM      HILL *")
        print('-'*mx + "-----------------------------")
        for i in range(len(bitmap_files)):
            name = os.path.basename(nn.source_path(bitmap_files[i]))
            if len(name)>mx:
                name = name[:mx-3]+"..."
            else:
                name = name.ljust(mx, ' ')
            
            print(name, 
                  _format_line(lsbr_pred[i], 10),
                  _format_line(lsbm_pred[i], 8),
                  _format_line(hill_pred[i], 8),
                  )


    print("")
    print("* Probability of steganographic content using the indicated method.\n")
# }}}

# {{{ auto() (v2: dci-si)
def auto():

    if len(sys.argv)<3:
        print(sys.argv[0], "auto <image|dir> [dev]\n")
        sys.exit(0)

    if len(sys.argv)<4:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[3]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


    import aletheialib.models
    import aletheialib.attacks
    import aletheialib.octave_interface as O
    from aletheialib.models import dci_si_method

    path = aletheialib.utils.absolute_path(sys.argv[2])

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, '*.*'))
    else:
        files = [path]

    # Grayscale images: the models are trained on color images and
    # filter_images rejects them, but the LSB replacement attack and the
    # appended-data and metadata checks do not depend on color
    gray_files = [f for f in files if _is_gray_image(f)]
    files = [f for f in files if f not in gray_files]

    nn = aletheialib.models.NN("effnetb0", inference=True)
    files = nn.filter_images(files)
    if len(files)==0 and len(gray_files)==0:
        print("ERROR: please provide valid files")
        sys.exit(1)


    jpg_files = []
    bitmap_files = []
    for f in files:
        if aletheialib.utils.is_jpeg_file(f):
            jpg_files.append(f)
        else:
            bitmap_files.append(f)


    # JPG
    if len(jpg_files)>0:

        download_octave_jpeg_toolbox()
        download_octave_code("NSF5_COLOR")
        download_octave_code("J_UNIWARD_COLOR")
        aletheialib.utils.check_bin("steghide")

        # OutGuess is not checked: its model flags any recompressed JPEG
        # (OutGuess saves with quality 75), with or without a message
        mx = 20
        print("")
        print(' '*mx + "  F5^    Steghide      nsF5          J-UNIWARD * ")
        print('-'*mx + "---------------------------------------------------")
        for i in range(len(jpg_files)):
            name = os.path.basename(nn.source_path(jpg_files[i]))
            if len(name)>mx:
                name = name[:mx-3]+"..."
            else:
                name = name.ljust(mx, ' ')
 
            steghide_dci, steghide_pred = dci_si_method(jpg_files[i], "steghide-sim")
            nsf5_dci, nsf5_pred = dci_si_method(jpg_files[i], "nsf5-color-sim")
            juniw_dci, juniw_pred = dci_si_method(jpg_files[i], "j-uniward-color-sim")
            f5_beta = max(0.0, aletheialib.attacks.calibration_f5_beta(nn.source_path(jpg_files[i])))

            print(name, 
                  _format_line(f5_beta, 7, aletheialib.attacks.CALIBRATION_F5_THRESHOLD, probability=False),
                  _format_line_2(steghide_pred, steghide_dci, 13),
                  _format_line_2(nsf5_pred, nsf5_dci, 13),
                  _format_line_2(juniw_pred, juniw_dci, 13),
                  )



    # BITMAP
    from aletheialib.options.structural import synthetic_read
    synthetic_rows = []
    if len(bitmap_files)>0:

        download_octave_code("S_UNIWARD_COLOR")
        download_octave_code("HILL_COLOR")
        mx = 20
        print("")
        print(' '*mx + "  LSBR^   LSBM          HILL          UNIWARD *")
        print('-'*mx + "------------------------------------------------")
        for i in range(len(bitmap_files)):
            name = os.path.basename(nn.source_path(bitmap_files[i]))
            if len(name)>mx:
                name = name[:mx-3]+"..."
            else:
                name = name.ljust(mx, ' ')
 
            source = nn.source_path(bitmap_files[i])
            # The models are trained with photographs: on a synthetic image
            # (flat colors with sharp edges) their output means nothing, and
            # synthetic_check() gives the verdict instead
            I, err = synthetic_read(source)
            if not err and aletheialib.attacks.is_synthetic(I):
                synthetic_rows.append(source)
                print(name, _lsbr_cell(source, 6), *["-".center(13, ' ')]*3)
                continue
            lsbm_dci, lsbm_pred = dci_si_method(bitmap_files[i], "lsbm-sim")
            hill_dci, hill_pred = dci_si_method(bitmap_files[i], "hill-color-sim")
            uniw_dci, uniw_pred = dci_si_method(bitmap_files[i], "s-uniward-color-sim")

            print(name, 
                  _lsbr_cell(source, 6),
                  _format_line_2(lsbm_pred, lsbm_dci, 13),
                  _format_line_2(hill_pred, hill_dci, 13),
                  _format_line_2(uniw_pred, uniw_dci, 13),
                  )


    # GRAYSCALE (only LSB replacement)
    gray_bitmaps = [f for f in gray_files if not aletheialib.utils.is_jpeg_file(f)]
    if len(gray_bitmaps)>0:
        mx = 20
        print("")
        print(' '*mx + "  LSBR^   (grayscale images)")
        print('-'*mx + "----------------------------")
        for f in gray_bitmaps:
            name = os.path.basename(f)
            name = name[:mx-3]+"..." if len(name)>mx else name.ljust(mx, ' ')
            print(name, _lsbr_cell(f, 6))

    # GRAYSCALE JPEG (only the F5 calibration, which uses the luminance)
    gray_jpegs = [f for f in gray_files if aletheialib.utils.is_jpeg_file(f)]
    if len(gray_jpegs)>0:
        download_octave_jpeg_toolbox()
        mx = 20
        print("")
        print(' '*mx + "  F5^    (grayscale JPEG images)")
        print('-'*mx + "--------------------------------")
        for f in gray_jpegs:
            name = os.path.basename(f)
            name = name[:mx-3]+"..." if len(name)>mx else name.ljust(mx, ' ')
            beta = max(0.0, aletheialib.attacks.calibration_f5_beta(f))
            print(name, _format_line(beta, 7, aletheialib.attacks.CALIBRATION_F5_THRESHOLD, probability=False))

    print("")
    eof_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        info = aletheialib.attacks.appended_data(source)
        if info and info["size"] > 0:
            name = os.path.basename(source)
            eof_lines.append(f"  {name}: {aletheialib.attacks.appended_data_message(info)}")
    if eof_lines:
        print("Data after the end of the image:")
        print("\n".join(eof_lines))
    else:
        print("Data after the end of the image: none")

    from aletheialib.options.tools import _lsb_read
    lsb_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        I, err = _lsb_read(source)
        if err:
            continue
        for m in aletheialib.attacks.lsb_messages(I):
            lsb_lines.append(f"  {os.path.basename(source)}: "
                             f"{aletheialib.attacks.lsb_message_summary(I, m)}")
    if lsb_lines:
        print("Message in the LSBs:")
        print("\n".join(lsb_lines))
    elif bitmap_files or gray_bitmaps:
        print("Message in the LSBs: none")

    from aletheialib.options.tools import _rgb_read
    from aletheialib import stego_tools
    tool_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        I, err = _rgb_read(source)
        if err:
            continue
        name = os.path.basename(source)
        r = stego_tools.openstego_check(I)
        if r:
            tool_lines.append(f"  {name}: {stego_tools.openstego_summary(r)}")
        r = stego_tools.silenteye_check(I)
        if r:
            tool_lines.append(f"  {name}: {stego_tools.silenteye_summary(r)}")
    if tool_lines:
        print("OpenStego and SilentEye:")
        print("\n".join(tool_lines))
    elif bitmap_files or gray_bitmaps:
        print("OpenStego and SilentEye: none")

    from aletheialib.options.tools import _transparency_read
    alpha_lines = []
    alpha_found = False
    for f in files + gray_files:
        source = nn.source_path(f)
        I, err = _transparency_read(source)
        if err:
            continue
        r = aletheialib.attacks.transparency_check(I)
        name = os.path.basename(source)
        alpha_found |= r["found"]
        for line in aletheialib.attacks.transparency_messages(r):
            alpha_lines.append(f"  {name}: {line}")
        for m in r["messages"]:
            alpha_lines.append(f"  {name}: Hidden data found in the transparent pixels: "
                               f"{aletheialib.attacks.transparent_message_summary(I, m)}")
    if alpha_lines:
        print("Transparent pixels and alpha channel:")
        print("\n".join(alpha_lines))

    from aletheialib.options.structural import jpeg_compatibility_message, _read_planes
    from imageio import imread
    seq_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        if _lsb_read(source)[1]:
            continue
        I = _read_planes(source)
        mask = aletheialib.attacks.opaque_mask(np.asarray(imread(source)))
        r = aletheialib.attacks.ws_sequential(I[:,:,:3] if I.ndim == 3 else I, mask)
        if r["found"]:
            seq_lines.append(f"  {os.path.basename(source)}: {aletheialib.attacks.ws_sequential_message(r)}")
    if seq_lines:
        print("Sequential message in the LSBs (WS by prefixes):")
        print("\n".join(seq_lines))
    elif bitmap_files or gray_bitmaps:
        print("Sequential message in the LSBs (WS by prefixes): none")

    compat_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        if _lsb_read(source)[1]:
            continue
        r = aletheialib.attacks.jpeg_compatibility(_read_planes(source))
        if r["verdict"] not in ("no-jpeg", "synthetic"):
            compat_lines.append(f"  {os.path.basename(source)}: {jpeg_compatibility_message(r)}")
    if compat_lines:
        print("JPEG compatibility (images that come from a JPEG):")
        print("\n".join(compat_lines))
    elif bitmap_files or gray_bitmaps:
        print("JPEG compatibility: no image comes from a JPEG")

    # Robust steganography: only the images with hidden data are listed (an
    # image that comes from a JPEG has no QIM verdict: the JPEG compatibility
    # section above covers it)
    from aletheialib.options.structural import qim_check_message
    qim_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        if aletheialib.utils.is_palette_image(source) or not aletheialib.utils.is_valid_image(source):
            continue
        if aletheialib.utils.is_jpeg_file(source):
            download_octave_jpeg_toolbox()
            r = aletheialib.attacks.qim_check_jpeg(source)
            jpeg_file = True
        else:
            r = aletheialib.attacks.qim_check(_read_planes(source))
            jpeg_file = False
        if r["verdict"] == "stego":
            qim_lines.append(f"  {os.path.basename(source)}: {qim_check_message(r, jpeg_file)}")
    if qim_lines:
        print("Robust steganography (QIM):")
        print("\n".join(qim_lines))
    else:
        print("Robust steganography (QIM): none")

    # Synthetic images: photographs get no verdict and are not listed
    synthetic_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        I, err = synthetic_read(source)
        if err:
            continue
        r = aletheialib.attacks.synthetic_check(I)
        if r["verdict"] in ("stego", "cover", "few-flat"):
            synthetic_lines.append(f"  {os.path.basename(source)}: "
                                  f"{aletheialib.attacks.synthetic_check_message(r)}")
    if synthetic_lines:
        print("LSB matching in synthetic images (graphics, icons, drawings):")
        print("\n".join(synthetic_lines))
    elif bitmap_files or gray_bitmaps:
        print("LSB matching in synthetic images: no synthetic image")

    meta_lines = []
    for f in files + gray_files:
        source = nn.source_path(f)
        for level, message in aletheialib.attacks.metadata_findings(source) or []:
            tag = "Hidden data indication" if level == "danger" else "Suspicious"
            meta_lines.append(f"  {os.path.basename(source)}: {tag}: {message}")
    if meta_lines:
        print("Metadata:")
        print("\n".join(meta_lines))
    else:
        print("Metadata: nothing suspicious")

    print("")
    print(" *  Probability of steganographic content using the indicated method")
    print("    (shown at most as 0.9).")
    print("( ) Accuracy (confidence) of the results using the DCI-SI technique.")   
    print(" ^  Instead of the probability: in LSBR the estimated payload (WS; '-' if")
    print("    the image does not fit the attack), and in F5 the calibration beta")
    print("    (modified nonzero AC coefficients, from 0.10).")
    if gray_files:
        print("    Grayscale images are only checked with LSBR (uncompressed) or F5 (JPEG),")
        print("    and for data after the end and metadata: the models are for color images.")
    if synthetic_rows:
        print("    '-' in LSBM, HILL and UNIWARD: synthetic image (flat colors with sharp")
        print("    edges); the models are trained with photographs and are not used. See")
        print("    LSB matching in synthetic images.")
    if bitmap_files or gray_bitmaps:
        print("    To inspect the bit planes of an uncompressed image:")
        print("    ./aletheia.py bit-planes <image> <output-dir>")
    if lsb_lines:
        print("    To save a message found in the LSBs:")
        print("    ./aletheia.py lsb-extract <image> <output-file>")
    if alpha_found:
        print("    To save the data of the transparent pixels:")
        print("    ./aletheia.py transparency-extract <image> <output-file>")
    print("")

# }}}

# {{{ dci()
def dci():

    if len(sys.argv)<4:
        print(sys.argv[0], "dci <sim> <img dir> [dev]\n")
        print("Example:");
        print(sys.argv[0], "dci steghide-sim images/\n")
        sys.exit(0)

    files = glob.glob(os.path.join(sys.argv[3], '*'))

    if len(sys.argv)<5:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[4]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    if not os.path.isdir(sys.argv[3]):
        print("ERROR: Please, provide a valid directory\n")
        sys.exit(1)

    if len(files)<10:
        print("ERROR: We need more images from the same actor\n")
        sys.exit(1)

    import shutil
    import tempfile
    import aletheialib.stegosim
    import aletheialib.models

    is_jpeg = aletheialib.utils.is_jpeg_file(files[0])
    for f in files:
        if aletheialib.utils.is_jpeg_file(f) != is_jpeg:
            print("ERROR: All images must be of the same type (all JPEG or none):", f, "\n")
            sys.exit(1)

    if not aletheialib.stegosim.is_compatible(sys.argv[2], files[0]):
        print("ERROR: Please, provide images compatible with this simulator\n")
        sys.exit(1)
    import numpy as np
    from aletheialib.models import load_model


    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    A_nn = aletheialib.models.NN("effnetb0", inference=True)
    files = A_nn.filter_images(files)
    if len(files)<10:
        print("ERROR: We need at least 10 valid color images from the same actor\n")
        sys.exit(1)
    A_files = files

    fn_sim=aletheialib.stegosim.embedding_fn(sys.argv[2])
    aletheialib.utils.download_sim_code(sys.argv[2])
    method = sys.argv[2]
    method = method.replace("-sim", "")
    embed_fn_saving = aletheialib.stegosim.is_embed_fn_saving(sys.argv[2])

    # Embed from the filtered images (RGB copies of RGBA files, no grayscale
    # ones), not from the original directory, so that A and B match.
    A_dir=tempfile.mkdtemp()
    original_path = {}
    for f in A_files:
        shutil.copy(f, A_dir)
        original_path[os.path.basename(f)] = A_nn.source_path(f)
    A_files = sorted(glob.glob(os.path.join(A_dir, '*')))

    B_dir=tempfile.mkdtemp()
    print("Preparing the B set ...")
    aletheialib.stegosim.embed_message(fn_sim, A_dir, "0.40", B_dir, 
                                       embed_fn_saving=embed_fn_saving)

    B_nn = aletheialib.models.NN("effnetb0", inference=True)
    A_files, B_files = aletheialib.utils.pair_by_basename(A_files, B_dir)
    if len(A_files)==0:
        print("ERROR: Cannot prepare the B set\n")
        shutil.rmtree(A_dir)
        shutil.rmtree(B_dir)
        sys.exit(1)

    # Make some replacements to adapt the name of the method with the name
    # of the model file
    method = method.replace("-color", "")
    method = method.replace("j-uniward", "juniw")
    method = method.replace("s-uniward", "uniw")

    A_nn = load_model(A_nn, "effnetb0-A-alaska2-"+method)
    B_nn = load_model(B_nn, "effnetb0-B-alaska2-"+method)

    # Predictions for the DCI method
    p_aa = A_nn.predict(A_files, 10)
    p_ab = A_nn.predict(B_files, 10)
    p_bb = B_nn.predict(B_files, 10)
    p_ba = B_nn.predict(A_files, 10)

    p_aa = np.round(p_aa).astype('uint8')
    p_ab = np.round(p_ab).astype('uint8')
    p_ba = np.round(p_ba).astype('uint8')
    p_bb = np.round(p_bb).astype('uint8')

    # Inconsistencies
    inc = ( (p_aa!=p_bb) | (p_ba!=0) | (p_ab!=1) ).astype('uint8')
    inc1 = (p_aa!=p_bb).astype('uint8')
    inc2 = ( (p_ba!=0) | (p_ab!=1) ).astype('uint8')
    inc2c = (p_ab!=1).astype('uint8')
    inc2s = (p_ba!=0).astype('uint8')


    for i in range(len(p_aa)):
        r = ""
        if inc[i]:
            r = str(round(p_aa[i],3))+" (inc)"
        else:
            r = round(p_aa[i],3)
        print(original_path.get(os.path.basename(A_files[i]), A_files[i]), "\t", r)

    """
    print("#inc:", np.sum(inc==1), "#incF1:", np.sum(inc1==1), "#incF2:", np.sum(inc2==1),
           "#incF2C", np.sum(inc2c), "#incF2S:", np.sum(inc2s))
    print("#no_inc:", len(A_files)-np.sum(inc==1))
    print("--")
    """
    print("DCI prediction score:", round(1-float(np.sum(inc==1))/(2*len(p_aa)),3))

    shutil.rmtree(A_dir)
    shutil.rmtree(B_dir)
# }}}

# {{{ dci_si()
def dci_si():

    if len(sys.argv)<4:
        print(sys.argv[0], "dci-si <sim> <image|dir> [dev] [model-file-A] [model-file-B]\n")
        print("Examples:");
        print(sys.argv[0], "dci-si steghide-sim image.jpg")
        print(sys.argv[0], "dci-si steghide-sim image.jpg 0")
        print(sys.argv[0], "dci-si steghide-sim image.jpg CPU modelA.h5 modelB.h5\n")
        sys.exit(0)

    method = sys.argv[2]
    path = sys.argv[3]

    if len(sys.argv)<5:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[4]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    model_A = None
    model_B = None
    if len(sys.argv)==7:
        model_A = sys.argv[5]
        model_B = sys.argv[6]
        if not os.path.isfile(model_A) or not  os.path.isfile(model_B):
            print("Model not found. Check the file path.")
            sys.exit(1)
        print("Using custom models:")
        print("- Model A:", model_A)
        print("- Model B:", model_B)

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


    import aletheialib.stegosim
    import aletheialib.models # XXX Print logs here
    from aletheialib.models import dci_si_method

    aletheialib.utils.download_sim_code(method.replace("juniw", "j-uniward"))

    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    else:
        files = [path]

    nn = aletheialib.models.NN("effnetb0", inference=True)
    files = nn.filter_images(files)
    if len(files)==0:
        print("ERROR: please provide valid color images")
        sys.exit(1)

    mx = 20

    print("")
    print('     IMAGE                  DCI-SI     PREDICTION ')
    print('  --------------------------------------------------')
    for image_path in files:

        # Fix uniward name
        method = method.replace("juniw", "j-uniward")

        # Check pair method/image
        if not aletheialib.stegosim.is_compatible(method, image_path):
            print("ERROR: Please, provide a compatible image for this method\n")
            sys.exit(1)

        dci_pred_score, aa_mean = dci_si_method(image_path, method, model_A, model_B)

        textpred = "cover"
        if aa_mean > 0.5:
            textpred = "stego"

        name = os.path.basename(nn.source_path(image_path))
        if len(name)>mx:
            name = name[:mx-3]+"..."
        else:
            name = name.ljust(mx, ' ')

        print(f"     {name}   {dci_pred_score:.3f}      {aa_mean:.3f} ({textpred})")

    print("")
    print("  DCI-SI: Accuracy (confidence) of the model.")   
    print("  PREDICTION: Probability of steganographic content using the indicated method.")   
    print("")
# }}}





