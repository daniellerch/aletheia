import os
import sys

doc = "\n" \
"  Tools:\n" \
"  - hpf:                   High-pass filter.\n" \
"  - print-diffs:           Differences between two images.\n" \
"  - print-dct-diffs:       Differences between the DCT coefficients of two JPEG images.\n" \
"  - print-pixels:          Print a range of pixels.\n" \
"  - print-coeffs:          Print a range of JPEG coefficients.\n" \
"  - rm-alpha:              Opacity of the alpha channel to 255.\n" \
"  - plot-histogram:        Plot histogram.\n" \
"  - plot-dct-histogram:    Plot DCT histogram.\n" \
"  - bit-planes:            Save the bit planes of each channel as images.\n" \
"  - eof-check:             Detect data after the end of the image.\n" \
"  - metadata-check:        Detect suspicious metadata and encoder signatures.\n" \
"  - metadata-extract:      Extract the suspicious metadata found by metadata-check.\n" \
"  - eof-extract:           Extract the data after EOF.\n" \
"  - lsb-check:             Detect messages written sequentially in the LSBs.\n" \
"  - lsb-extract:           Extract a message found by lsb-check.\n" \
"  - transparency-check:    Detect data hidden in transparent pixels and in the alpha channel.\n" \
"  - transparency-extract:  Extract the data of the transparent pixels.\n" \
"  - openstego-check:       Detect OpenStego data (without a password, or with one).\n" \
"  - openstego-extract:     Extract the message of OpenStego.\n" \
"  - silenteye-check:       Detect SilentEye data.\n" \
"  - silenteye-extract:     Extract the message of SilentEye.\n" \
"  - steghide-check:        Detect Steghide data without the passphrase (slow).\n" \
"  - print-metadata:        Print Exif metadata.\n" \
"  - download-external:     Download all the external code (Octave, F5, e4s).\n" \


# {{{ hpf
def hpf():

    if len(sys.argv) not in (4, 5):
        print(sys.argv[0], "hpf <input-image> <output-image> [gain]\n")
        print("Flat areas turn black and only the changes between neighboring")
        print("pixels remain: text or a drawing in a color almost equal to the")
        print("background shows up as bright outlines. The gain (default 1)")
        print("multiplies the result, try 4 or 16 if the outlines are faint.")
        print("")
        sys.exit(0)

    import aletheialib.attacks
    gain = float(sys.argv[4]) if len(sys.argv) == 5 else 1
    aletheialib.attacks.high_pass_filter(sys.argv[2], sys.argv[3], gain)
    sys.exit(0)
# }}}

# {{{ print_diffs
def print_diffs():

    if len(sys.argv)!=4:
        print(sys.argv[0], "print-diffs <cover image> <stego image>\n")
        print("")
        sys.exit(0)

    import aletheialib.utils
    import aletheialib.attacks

    cover = aletheialib.utils.absolute_path(sys.argv[2])
    stego = aletheialib.utils.absolute_path(sys.argv[3])
    if not os.path.isfile(cover):
        print("Cover file not found:", cover)
        sys.exit(1)
    if not os.path.isfile(stego):
        print("Stego file not found:", stego)
        sys.exit(1)

    aletheialib.attacks.print_diffs(cover, stego)
    sys.exit(0)
# }}}

# {{{ print_dct_diffs
def print_dct_diffs():

    if len(sys.argv)!=4:
        print(sys.argv[0], "print-dct-diffs <cover image> <stego image>\n")
        print("")
        sys.exit(0)

    import aletheialib.attacks
    import aletheialib.utils

    cover = aletheialib.utils.absolute_path(sys.argv[2])
    stego = aletheialib.utils.absolute_path(sys.argv[3])

    if not os.path.isfile(cover):
        print("Cover file not found:", cover)
        sys.exit(1)
    if not os.path.isfile(stego):
        print("Stego file not found:", stego)
        sys.exit(1)


    name, ext = os.path.splitext(cover)
    if ext.lower() not in [".jpeg", ".jpg"] or not os.path.isfile(cover):
        print("Please, provide a JPEG image!\n")
        sys.exit(1)

    name, ext = os.path.splitext(stego)
    if ext.lower() not in [".jpeg", ".jpg"] or not os.path.isfile(stego):
        print("Please, provide a JPEG image!\n")
        sys.exit(1)



    aletheialib.attacks.print_dct_diffs(cover, stego)
    sys.exit(0)
# }}}

# {{{ rm_alpha
def rm_alpha():

    if len(sys.argv)!=4:
        print(sys.argv[0], "rm-alpha <input-image> <output-image>\n")
        print("")
        sys.exit(0)

    import aletheialib.utils
    import aletheialib.attacks

    aletheialib.attacks.remove_alpha_channel(sys.argv[2], sys.argv[3])
    sys.exit(0)
# }}}

# {{{ plot_histogram
def plot_histogram():

    if len(sys.argv)<3:
        print(sys.argv[0], "plot-histogram <image>\n")
        print("")
        sys.exit(0)

    import imageio
    import aletheialib.utils
    from matplotlib import pyplot as plt

    fn = aletheialib.utils.absolute_path(sys.argv[2])
    I = imageio.imread(fn)
    data = []
    if len(I.shape) == 2:
        data.append(I.flatten())
    elif len(I.shape) == 3:
        for i in range(I.shape[2]):
            data.append(I[:,:,i].flatten())

    plt.hist(data, bins=256, range=(0, 256), 
            color=["r", "g", "b"][:len(data)], 
            label=["R", "G", "B"][:len(data)])
    plt.show()
    sys.exit(0)

# }}}

# {{{ plot_dct_histogram
def plot_dct_histogram():

    if len(sys.argv)<3:
        print(sys.argv[0], "plot-dct-histogram <image>\n")
        print("")
        sys.exit(0)

    import aletheialib.utils
    import aletheialib.jpeg
    from matplotlib import pyplot as plt

    fn = aletheialib.utils.absolute_path(sys.argv[2])
    name, ext = os.path.splitext(fn)
    if ext.lower() not in [".jpeg", ".jpg"] or not os.path.isfile(fn):
        print("Please, provide a JPEG image!\n")
        sys.exit(1)
    I = aletheialib.jpeg.JPEG(fn)
    channels = ["r", "g", "b"]
    dct_list = []
    for i in range(I.components()):
        dct = I.coeffs(i).flatten()
        dct_list.append(dct)
        #counts, bins = np.histogram(dct, range(-5, 5))
        #plt.plot(bins[:-1], counts, channels[i])
    plt.hist(dct_list, range(-100, 100), rwidth=1, color=["r", "g", "b"][:len(dct_list)])

    plt.show()
    sys.exit(0)
# }}}

# {{{ print_pixels()
def print_pixels():

    if len(sys.argv)!=5:
        print(sys.argv[0], "print-pixels <image> <width start>:<width end> <height start>:<height end>\n")
        print("Example:")
        print(sys.argv[0], "print-pixels test.png 400:410 200:220\n")
        print("")
        sys.exit(0)

    import imageio
    I = imageio.imread(sys.argv[2])

    w = sys.argv[3].split(":")
    h = sys.argv[4].split(":")
    ws = int(w[0])
    we = int(w[1])
    hs = int(h[0])
    he = int(h[1])


    if len(I.shape) == 2:
        print("Image shape:", I.shape[:2])
        print(I[hs:he, ws:we])
    else:
        print("Image shape:", I.shape[:2])
        for ch in range(I.shape[2]):
            print("Channel:", ch)
            print(I[hs:he, ws:we, ch])
            print()

# }}}

# {{{ print_coeffs()
def print_coeffs():

    if len(sys.argv)!=5:
        print(sys.argv[0], "print-coeffs <image> <width start>:<width end> <height start>:<height end>\n")
        print("Example:")
        print(sys.argv[0], "print-coeffs test.jpg 400:410 200:220\n")
        print("")
        sys.exit(0)

    w = sys.argv[3].split(":")
    h = sys.argv[4].split(":")
    ws = int(w[0])
    we = int(w[1])
    hs = int(h[0])
    he = int(h[1])


    fn, ext = os.path.splitext(sys.argv[2])
    if ext[1:].lower() not in ["jpg", "jpeg"]:
        print("ERROR: Please, provide a JPEG image")
        sys.exit(1)

    import aletheialib.utils
    from aletheialib.jpeg import JPEG

    img = aletheialib.utils.absolute_path(sys.argv[2])
    im_jpeg = JPEG(img)

    for i in range(im_jpeg.components()):
        coeffs = im_jpeg.coeffs(i)
        print("Image shape:", coeffs.shape)
        print("Channel:", i)
        print(coeffs[hs:he, ws:we])
        print()


# }}}

# {{{ bit_planes
def bit_planes():

    if len(sys.argv)!=4:
        print(sys.argv[0], "bit-planes <image> <output-dir>\n")
        print("Saves one black and white PNG per channel and bit: <name>_R0.png")
        print("is bit 0 (the LSB) of the red channel, white where the bit is 1.")
        print("Grayscale images give <name>_gray0.png ... <name>_gray7.png.")
        print("")
        sys.exit(0)

    import numpy as np
    from PIL import Image
    from aletheialib.options.structural import _lsb_image_error

    path, output_dir = sys.argv[2], sys.argv[3]
    if not os.path.isfile(path):
        print("Please, provide a valid image!\n")
        sys.exit(1)
    # Same images as the LSB attacks: the planes of a decompressed JPEG or of
    # palette indices say nothing about a message hidden in the pixels
    err = _lsb_image_error(path)
    if err:
        print(err)
        sys.exit(1)

    with Image.open(path) as image:
        if image.mode in ("L", "LA"):
            channels = [("gray", np.array(image.convert("L")))]
        else:
            rgb = np.array(image.convert("RGB"))
            channels = [(name, rgb[:,:,i]) for i, name in enumerate("RGB")]

    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    for label, values in channels:
        for bit in range(8):
            plane = (((values >> bit) & 1) * 255).astype(np.uint8)
            Image.fromarray(plane, "L").save(
                os.path.join(output_dir, f"{name}_{label}{bit}.png"))
    print(f"{len(channels)*8} bit planes saved in {output_dir}")
    sys.exit(0)
# }}}

# {{{ eof_check
def eof_check():

    if len(sys.argv)!=3:
        print(sys.argv[0], "eof-check <image|dir>\n")
        print("")
        sys.exit(0)

    import glob
    import aletheialib.attacks

    path = sys.argv[2]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    elif os.path.isfile(path):
        files = [path]
    else:
        print("Please, provide a valid image or directory!\n")
        sys.exit(1)

    for f in files:
        info = aletheialib.attacks.appended_data(f)
        message = aletheialib.attacks.appended_data_message(info)
        if len(files) > 1:
            print(os.path.basename(f)+":", message)
        else:
            print(message)
    sys.exit(0)
# }}}

# {{{ metadata_check
def metadata_check():

    if len(sys.argv)!=3:
        print(sys.argv[0], "metadata-check <image|dir>\n")
        print("")
        sys.exit(0)

    import glob
    import aletheialib.attacks

    path = sys.argv[2]
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.*')))
    elif os.path.isfile(path):
        files = [path]
    else:
        print("Please, provide a valid image or directory!\n")
        sys.exit(1)

    for f in files:
        findings = aletheialib.attacks.metadata_findings(f)
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        if findings is None:
            print(prefix+"Not checked (only JPEG, PNG and GIF are supported)")
        elif not findings:
            print(prefix+"No suspicious metadata")
        for level, message in findings or []:
            tag = "Hidden data indication" if level == "danger" else "Suspicious"
            print(prefix+f"{tag}: {message}")
    sys.exit(0)
# }}}

# {{{ metadata_extract
def metadata_extract():

    if len(sys.argv)!=4:
        print(sys.argv[0], "metadata-extract <input-image> <output-dir>\n")
        print("")
        sys.exit(0)

    if not os.path.isfile(sys.argv[2]):
        print("Please, provide a valid image!\n")
        sys.exit(1)

    import aletheialib.attacks
    from aletheialib.attacks import (metadata_fields, decode_encoded_run,
                                     _longest_base64_run, _appended_kind,
                                     METADATA_BASE64_RUN)
    fields = metadata_fields(sys.argv[2])
    if fields is None:
        print("Not checked (only JPEG, PNG and GIF are supported)")
        sys.exit(1)
    fields = [f for f in fields if f[2] is not None]
    if not fields:
        print("No suspicious metadata to extract")
        sys.exit(0)
    output_dir = sys.argv[3]
    os.makedirs(output_dir, exist_ok=True)
    for n, (level, message, data) in enumerate(fields, 1):
        path = os.path.join(output_dir, f"field{n}.bin")
        with open(path, "wb") as f:
            f.write(data)
        print(f"{message}: saved in {path}")
        if _longest_base64_run(data) >= METADATA_BASE64_RUN:
            decoded = decode_encoded_run(data)
            if decoded:
                encoding, _, content = decoded
                path = os.path.join(output_dir, f"field{n}-decoded.bin")
                with open(path, "wb") as f:
                    f.write(content)
                print(f"  {encoding} decoded ({len(content)} bytes, "
                      f"{_appended_kind(content)}): saved in {path}")
    sys.exit(0)
# }}}

# {{{ eof_extract
def eof_extract():

    if len(sys.argv)!=4:
        print(sys.argv[0], "eof-extract <input-image> <output-data>\n")
        print("")
        sys.exit(0)

    if not os.path.isfile(sys.argv[2]):
        print("Please, provide a valid image!\n")
        sys.exit(1)

    import aletheialib.attacks
    aletheialib.attacks.eof_extract(sys.argv[2], sys.argv[3])
    sys.exit(0)
# }}}

# {{{ lsb_check / lsb_extract
def _lsb_read(path):
    """ The image for the LSB message search (alpha kept), or an error """
    import numpy as np
    from imageio import imread
    from aletheialib.options.structural import _lsb_image_error
    err = _lsb_image_error(path)
    if err:
        return None, err
    I = np.asarray(imread(path))
    if I.ndim == 3 and I.shape[2] in [1, 2]:
        I = I[:,:,0]
    return I, None

def lsb_check():

    if len(sys.argv)!=3:
        print(sys.argv[0], "lsb-check <image|dir>\n")
        print("     Looks for a text or a file written from the first pixel in the LSBs,")
        print("     as simple LSB tools do (Stegano, stepic, stegpy, stego-lsb...).")
        print("")
        sys.exit(0)

    import glob
    import aletheialib.attacks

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
        I, err = _lsb_read(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        messages = aletheialib.attacks.lsb_messages(I)
        if not messages:
            print(prefix+"No message found in the LSBs")
        for m in messages:
            print(prefix+"Hidden data found in the LSBs: "+
                  aletheialib.attacks.lsb_message_summary(I, m))
    sys.exit(0)

def lsb_extract():

    if len(sys.argv) not in [4, 5]:
        print(sys.argv[0], "lsb-extract <input-image> <output-data> [layout]\n")
        print("     layout: one of those shown by lsb-check (default: the first one)")
        print("")
        sys.exit(0)

    import aletheialib.attacks

    I, err = _lsb_read(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)
    messages = aletheialib.attacks.lsb_messages(I)
    if len(sys.argv) == 5:
        messages = [m for m in messages if m["layout"] == sys.argv[4]]
    if not messages:
        print("No message found in the LSBs")
        sys.exit(1)
    data = aletheialib.attacks.lsb_message_data(I, messages[0])
    with open(sys.argv[3], "wb") as f:
        f.write(data)
    print("Saved to", sys.argv[3]+":", aletheialib.attacks.lsb_message_summary(I, messages[0]))
    sys.exit(0)
# }}}

# {{{ transparency_check / transparency_extract
def _transparency_read(path):
    """ The image with its alpha channel, or an error """
    import numpy as np
    from imageio import imread
    from aletheialib.options.structural import _lsb_image_error
    err = _lsb_image_error(path)
    if err:
        return None, err
    I = np.asarray(imread(path))
    if I.ndim != 3 or I.shape[2] not in [2, 4]:
        return None, "the image has no alpha channel"
    return I, None

def transparency_check():

    if len(sys.argv)!=3:
        print(sys.argv[0], "transparency-check <image|dir>\n")
        print("     Looks for data hidden in the color of the fully transparent pixels")
        print("     (whole bytes or LSBs) and in the LSBs of the alpha channel.")
        print("")
        sys.exit(0)

    import glob
    import aletheialib.attacks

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
        I, err = _transparency_read(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        r = aletheialib.attacks.transparency_check(I)
        for line in aletheialib.attacks.transparency_messages(r):
            print(prefix+line)
        for m in r["messages"]:
            print(prefix+"Hidden data found in the transparent pixels: "+
                  aletheialib.attacks.transparent_message_summary(I, m))
    sys.exit(0)

def transparency_extract():

    if len(sys.argv) not in [4, 5]:
        print(sys.argv[0], "transparency-extract <input-image> <output-data> [layout]\n")
        print("     Saves the message found by transparency-check in the transparent")
        print("     pixels or, if there is none, the bytes of their colors (layout")
        print("     bytes,RGB,rows by default). Layouts:")
        print("     bytes|b1|b2, RGB|BGR, rows|rows-bottom-up|columns[, msb|lsb]")
        print("")
        sys.exit(0)

    import aletheialib.attacks

    I, err = _transparency_read(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)
    if not (I[:,:,-1] == 0).any():
        print("No transparent pixels")
        sys.exit(1)
    messages = aletheialib.attacks.transparent_messages(I)
    if len(sys.argv) == 5:
        messages = [m for m in messages if m["layout"] == sys.argv[4]]
    if messages:
        data = aletheialib.attacks.transparent_message_data(I, messages[0])
        info = aletheialib.attacks.transparent_message_summary(I, messages[0])
    else:
        layout = sys.argv[4] if len(sys.argv) == 5 else "bytes,RGB,rows"
        if I.shape[2] == 2:
            layout = layout.replace("RGB", "gray").replace("BGR", "gray")
        if layout not in aletheialib.attacks.transparent_layouts(1 if I.shape[2] == 2 else 3):
            print("Unknown layout:", layout)
            sys.exit(1)
        data = aletheialib.attacks.transparent_stream(I, layout)
        info = (f"no message found; the "
                f"{aletheialib.attacks.transparent_layout_description(layout)} ({len(data)} bytes)")
    with open(sys.argv[3], "wb") as f:
        f.write(data)
    print("Saved to", sys.argv[3]+":", info)
    sys.exit(0)
# }}}

# {{{ print_metadata
def print_metadata():

    if len(sys.argv)!=3:
        print(sys.argv[0], "print-metadata <input-image>\n")
        print("")
        sys.exit(0)

    if not os.path.isfile(sys.argv[2]):
        print("Please, provide a valid image!\n")
        sys.exit(1)

    import aletheialib.attacks
    aletheialib.attacks.exif(sys.argv[2])
    sys.exit(0)
# }}}



# {{{ download_external
def download_external():

    if len(sys.argv)>3 or (len(sys.argv)==3 and sys.argv[2]!="--status"):
        print(sys.argv[0], "download-external [--status]\n")
        print("  Download all the external code used by Aletheia. The license of")
        print("  each resource is shown and must be accepted before downloading it.")
        print("  Resources already in the cache are skipped.\n")
        print("  --status:   Only show which resources are already downloaded.")
        print("")
        sys.exit(0)

    import aletheialib.utils as u

    currdir = os.path.dirname(u.__file__)
    cache_dir = os.path.join(os.path.dirname(currdir), 'aletheia-cache')
    octave_dir = os.path.join(cache_dir, 'octave')

    octave_code = [
        "WS", "TRIPLES", "AUMP",
        "SRM", "SRMQ1", "SCRMQ1", "GFR", "DCTR",
        "HUGO", "WOW", "HILL", "HILL_COLOR", "S_UNIWARD", "S_UNIWARD_COLOR",
        "J_UNIWARD", "J_UNIWARD_COLOR", "J_MIPOD", "J_MIPOD_COLOR",
        "NSF5", "NSF5_COLOR", "EBS", "EBS_COLOR", "UED", "UED_COLOR",
    ]

    # (name, file that marks it as downloaded, download function)
    # The JPEG toolbox goes first, since the JPEG methods need it.
    resources = [
        ("JPEG_TOOLBOX", os.path.join(cache_dir, 'jpeg_toolbox', 'Makefile'),
            u.download_octave_jpeg_toolbox),
    ]
    for name in octave_code:
        resources.append((name, os.path.join(octave_dir, name+'.m'),
            lambda name=name: u.download_octave_code(name)))

    # Data file needed by J-MIPOD, only if its code has been accepted
    def download_ixlnx():
        if (os.path.isfile(os.path.join(octave_dir, 'J_MIPOD.m')) or
            os.path.isfile(os.path.join(octave_dir, 'J_MIPOD_COLOR.m'))):
            u.download_octave_aux_file("ixlnx3_5.mat")
        else:
            print("Skipped: J_MIPOD has not been downloaded")

    resources += [
        ("ixlnx3_5.mat", os.path.join(octave_dir, 'ixlnx3_5.mat'),
            download_ixlnx),
        ("E4S", os.path.join(octave_dir, 'ensemble_training.m'),
            u.download_e4s),
        ("F5", os.path.join(cache_dir, 'F5', 'Extract.class'),
            u.download_F5),
    ]

    if len(sys.argv)<3:
        for name, path, download in resources:
            if os.path.isfile(path):
                continue
            print("\n==== "+name+" ====")
            # The download functions call sys.exit() when the license is
            # not accepted or the download fails: skip and go on.
            try:
                download()
            except SystemExit:
                pass

    print("\nExternal resources:")
    missing = 0
    for name, path, _ in resources:
        if os.path.isfile(path):
            print("  [x]", name)
        else:
            print("  [ ]", name)
            missing += 1
    if missing:
        print("\n", missing, "resources not downloaded\n")
    else:
        print("\nAll the external resources are downloaded\n")
    sys.exit(0)
# }}}


# {{{ tool signatures
def _rgb_read(path):
    """ The RGB pixels of a lossless image for the tool signatures, or an
        error """
    import numpy as np
    from PIL import Image
    import aletheialib.utils
    if not aletheialib.utils.is_valid_image(path):
        return None, "Please, provide a valid image"
    if aletheialib.utils.is_jpeg_file(path):
        return None, "JPEG images are not analyzed: OpenStego and SilentEye write lossless images"
    return np.asarray(Image.open(path).convert("RGB")), None

def _files(path):
    import glob
    if os.path.isdir(path):
        return sorted(f for f in glob.glob(os.path.join(path, '*.*')) if os.path.isfile(f))
    if os.path.isfile(path):
        return [path]
    print("Please, provide a valid image or directory!\n")
    sys.exit(1)

def _save(path, data):
    with open(path, "wb") as f:
        f.write(data)
    print(f"Message saved in {path} ({len(data)} bytes)")

def openstego_check():
    if len(sys.argv) not in (3, 4):
        print(sys.argv[0], "openstego-check <image|dir> [password]\n")
        print("     OpenStego (RandomLSB) writes a header that starts with OPENSTEGO at")
        print("     positions given by the password, or by a fixed seed without a password:")
        print("     the header proves that OpenStego was used, and without a password the")
        print("     message can be extracted (openstego-extract). With a password, also")
        print("     an encrypted message. To search the password: brute-force-openstego.")
        print("")
        sys.exit(0)
    from aletheialib.stego_tools import openstego_check, openstego_summary
    password = sys.argv[3] if len(sys.argv) == 4 else None
    files = _files(sys.argv[2])
    for f in files:
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        I, err = _rgb_read(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        r = openstego_check(I, password)
        if r:
            print(prefix+"Hidden data found: "+openstego_summary(r))
        else:
            print(prefix+"No OpenStego data found"+(" with that password" if password else " without a password"))
    sys.exit(0)

def openstego_extract():
    if len(sys.argv) not in (4, 5):
        print(sys.argv[0], "openstego-extract <image> <output-file> [password]\n")
        print("")
        sys.exit(0)
    import gzip
    from aletheialib.stego_tools import openstego_check, openstego_decrypt
    password = sys.argv[4] if len(sys.argv) == 5 else None
    I, err = _rgb_read(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)
    r = openstego_check(I, password)
    if not r:
        print("No OpenStego data found")
        sys.exit(1)
    message = r["message"]
    if r["encrypted"]:
        if not password:
            print("The message is encrypted: a password is needed")
            sys.exit(1)
        message = openstego_decrypt(r["data"], password, r["algorithm"])
        if message is not None and r["compressed"]:
            message = gzip.decompress(message)
    if message is None:
        print("The message can not be read")
        sys.exit(1)
    _save(sys.argv[3], message)
    sys.exit(0)

def silenteye_check():
    if len(sys.argv) != 3:
        print(sys.argv[0], "silenteye-check <image|dir>\n")
        print("     SilentEye writes the length of the message at a fixed position and")
        print("     the message at positions that only depend on that length, without a")
        print("     key. The message is found when it has the format of SilentEye (also")
        print("     when it is encrypted: it is compressed after the encryption).")
        print("")
        sys.exit(0)
    from aletheialib.stego_tools import silenteye_check, silenteye_summary
    files = _files(sys.argv[2])
    for f in files:
        prefix = os.path.basename(f)+": " if len(files) > 1 else ""
        I, err = _rgb_read(f)
        if err:
            print(prefix+"Not checked: "+err)
            continue
        r = silenteye_check(I)
        print(prefix+("Hidden data found: "+silenteye_summary(r) if r else "No SilentEye data found"))
    sys.exit(0)

def silenteye_extract():
    if len(sys.argv) != 4:
        print(sys.argv[0], "silenteye-extract <image> <output-file>\n")
        print("")
        sys.exit(0)
    from aletheialib.stego_tools import silenteye_check
    I, err = _rgb_read(sys.argv[2])
    if err:
        print(err)
        sys.exit(1)
    r = silenteye_check(I)
    if not r:
        print("No SilentEye data found")
        sys.exit(1)
    if r["message"] is None:
        print("The message is encrypted")
        sys.exit(1)
    _save(sys.argv[3], r["message"])
    sys.exit(0)

def steghide_check():
    if len(sys.argv) not in (3, 4):
        print(sys.argv[0], "steghide-check <image> [output-file]\n")
        print("     Steghide (JPEG and BMP) writes a magic number at positions given by")
        print("     a seed of 32 bits derived from the passphrase. All the 2^32 seeds are")
        print("     tried, as stegseek does: the header proves that Steghide was used and")
        print("     gives the size and the encryption; a message that is not encrypted is")
        print("     saved in output-file. It runs WORKERS processes. The search is")
        print("     compiled on first use with a C compiler (cc, or CC), and without one")
        print("     a much slower Python version is used.")
        print("")
        sys.exit(0)
    import time
    from aletheialib.stego_tools import steghide_samples, steghide_search, steghide_summary, steghide_native_lib
    path = sys.argv[2]
    if not os.path.isfile(path):
        print("Please, provide a valid image")
        sys.exit(1)
    samples = steghide_samples(path)
    if samples is None:
        print("Not checked: Steghide only uses JPEG and BMP images")
        sys.exit(0)
    workers = int(os.environ.get("WORKERS", min(os.cpu_count() or 1, 8)))
    lib = steghide_native_lib()
    if lib is None:
        sys.stderr.write("The C search of the seeds could not be compiled (a C compiler, "
                         "such as gcc, is needed): using the Python version, which is much slower.\n")
    t0 = time.time()
    def progress(done, total):
        e = time.time() - t0
        sys.stderr.write(f"Seeds: {done}/{total} parts ({100*done/total:.1f}%), "
                         f"~{e/done*(total-done)/60:.1f} min left    \r")
    found = steghide_search(samples, workers, progress, lib)
    sys.stderr.write("\n")
    if not found:
        print("No Steghide data found")
        sys.exit(0)
    for r in found:
        print("Hidden data found: "+steghide_summary(r))
        if len(sys.argv) == 4 and r.get("message") is not None:
            _save(sys.argv[3], r["message"])
    sys.exit(0)
# }}}
