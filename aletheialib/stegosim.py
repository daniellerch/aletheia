import os
import sys
import scipy
import logging
import numpy
import shlex
import string
import tempfile
import shutil
import numpy
import subprocess
import random

import numpy as np

from scipy.io import savemat, loadmat
from PIL import Image

from aletheialib import utils
from aletheialib import octave_interface 
from aletheialib.jpeg import JPEG

import multiprocessing
#from multiprocessing.dummy import Pool as ThreadPool 
from multiprocessing import Pool as ThreadPool 
from multiprocessing import cpu_count

from imageio import imread, imwrite

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

JPEG_METHODS = ["j_uniward", "j_uniward_color", "j_mipod", "j_mipod_color",
                "ebs", "ebs_color", "ued", "ued_color", "nsf5", "nsf5_color",
                "steghide", "outguess", "f5",
                "qim_jpeg", "qim_jpeg_dither", "dc_qim_jpeg", "stdm_jpeg"]

EMB_FN_SAVING_METHODS = ["j-uniward", "j-uniward-color", "j-mipod", 
"j-mipod-color", "ebs", "ebs-color", "ued", "ued-color", "nsf5", "nsf5-color",
"f5", "outguess", "steganogan", "steghide",
"qim-jpeg", "qim-jpeg-dither", "dc-qim-jpeg", "stdm-jpeg" ]

def is_compatible(name, path):
    """ JPEG simulators need JPEG images and spatial ones need bitmaps """
    is_jpeg = utils.is_jpeg_file(path)
    return is_jpeg == (name.replace("-sim", "").replace("-", "_") in JPEG_METHODS)

def is_embed_fn_saving(name):
    """ True if the simulator writes the output image itself (needs dst_path) """
    return name.replace("-sim", "") in EMB_FN_SAVING_METHODS


# {{{ embed_message()

# Formats in which a simulated stego image can be saved without loss. The
# output keeps the input name, so lossy formats (GIF palettes, lossy WebP)
# would alter the embedding changes.
LOSSLESS_EXTENSIONS = [".png", ".bmp", ".tif", ".tiff", ".pgm", ".ppm",
                       ".pnm", ".webp"]

def _imwrite_lossless(dst_path, X):
    ext = os.path.splitext(dst_path)[1].lower()
    if ext not in LOSSLESS_EXTENSIONS:
        raise ValueError(f"cannot save {ext} images without loss: "+dst_path)
    if ext == ".webp":
        # exact: keep the RGB values of transparent pixels
        imwrite(dst_path, X, lossless=True, exact=True)
    else:
        imwrite(dst_path, X)

def _resolve_payload(payload):
    """
    A range like '0.10-0.50' returns a random value inside it. Anything else
    (a single payload or a custom command, see custom()) is returned as is.
    """
    rng = str(payload).split('-')
    if len(rng) == 2:
        try:
            return numpy.random.uniform(float(rng[0]), float(rng[1]))
        except ValueError:
            pass
    return payload

def embed(params):
    i, path, output_dir, payload, dst_path, embed_fn_saving, embed_fn = params
    try:
        basename=os.path.basename(path)
        dst_path=os.path.join(output_dir, basename)
        numpy.random.seed(i)

        # fix issues with getcwd()
        try:
            _ = os.getcwd()
        except FileNotFoundError:
            os.chdir("/")

        payload = _resolve_payload(payload)
        if embed_fn_saving:
            embed_fn(path, payload, dst_path)
        else:
            X=embed_fn(path, payload)
            try:
                _imwrite_lossless(dst_path, X.astype('uint8'))
            except Exception as e:
                print(str(e))

    except Exception as e:
        print(str(e))


def embed_message(embed_fn, path, payload, output_dir, 
                  embed_fn_saving=False, show_debug_info=True):

    path=utils.absolute_path(path)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_dir=utils.absolute_path(output_dir)

    # Read filenames
    files=[]
    if os.path.isdir(path):
        for dirpath,_,filenames in os.walk(path):
            for f in filenames:
                path=os.path.abspath(os.path.join(dirpath, f))
                if not utils.is_valid_image(path):
                #if False: # XXX
                    if show_debug_info:
                        print("Warning, please provide a valid image: ", f)
                else:
                    files.append(path)
    else:
        if not utils.is_valid_image(path):
            return
        files=[path]

    # remove files already generated in a previous execution
    filtered_files = []
    for f in files:
        basename=os.path.basename(f)
        dst_path=os.path.join(output_dir, basename)
        if os.path.exists(dst_path) and os.path.getsize(dst_path)>0:
            if show_debug_info:
                print("Warning! file already exists, ignored:", dst_path)
            continue
        filtered_files.append(f)
    files = filtered_files
    del filtered_files


    params = []
    i = 0
    for f in files:
        params.append( (i, f, output_dir, payload, dst_path, embed_fn_saving, embed_fn) )
        i += 1


    # Process thread pool in batches
    batch=1000
    for i in range(0, len(params), batch):
        params_batch = params[i:i+batch]
        n_core=cpu_count()
        if show_debug_info:
            print("Using", n_core, "threads")
        pool = ThreadPool(n_core)
        results = pool.map(embed, params_batch)
        pool.close()
        pool.terminate()
        pool.join()


# }}}




def wow(path, payload):
    return octave_interface.embed('wow', path, payload)

def s_uniward(path, payload):
    return octave_interface.embed('s_uniward', path, payload)

def s_uniward_color(path, payload):
    return octave_interface.embed('s_uniward_color', path, payload)

def j_uniward(path, payload, dst_path):
    return octave_interface.embed('j_uniward', path, payload, dst_path)

def j_uniward_color(path, payload, dst_path):
    return octave_interface.embed('j_uniward_color', path, payload, dst_path)

def j_mipod(path, payload, dst_path):
    return octave_interface.embed('j_mipod', path, payload, dst_path)

def j_mipod_color(path, payload, dst_path):
    return octave_interface.embed('j_mipod_color', path, payload, dst_path)

def hugo(path, payload):
    return octave_interface.embed('hugo', path, payload)

def hill(path, payload):
    return octave_interface.embed('hill', path, payload)

def hill_color(path, payload):
    return octave_interface.embed('hill_color', path, payload)

def ebs(path, payload, dst_path):
    return octave_interface.embed('ebs', path, payload, dst_path)

def ebs_color(path, payload, dst_path):
    return octave_interface.embed('ebs_color', path, payload, dst_path)

def ued(path, payload, dst_path):
    return octave_interface.embed('ued', path, payload, dst_path)

def ued_color(path, payload, dst_path):
    return octave_interface.embed('ued_color', path, payload, dst_path)

def nsf5(path, payload, dst_path):
    return octave_interface.embed('nsf5', path, payload, dst_path)

def nsf5_color(path, payload, dst_path):
    return octave_interface.embed('nsf5_color', path, payload, dst_path)

def experimental(path, payload):
    return octave_interface.embed('experimental', path, payload)

def custom(path, command, dst_path):
    shutil.copyfile(path, dst_path)
    # The command is written by the user and needs a shell, but the image
    # path comes from a file name, so it is quoted
    q = shlex.quote(dst_path)
    cmd = command.replace('"<IMAGE>"', q).replace("'<IMAGE>'", q)
    cmd = cmd.replace("<IMAGE>", q)
    subprocess.run(cmd, shell=True, 
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)



# {{{ lsbm()
def lsbm(path, payload):
    s = int.from_bytes(os.urandom(4), 'big')
    numpy.random.seed(s)
    payload = float(payload)
    X = imread(path).astype('int16')
    Z = X.copy()
    prob = np.random.uniform(low=0., high=1, size=X.shape)
    msg = np.random.randint(0, 2, size=X.shape).astype('int16')
    sign = np.random.choice([-1, 1], size=X.shape).astype('int16')
    sign[X%2==msg] = 0
    sign[(X==0)&(sign==-1)] = 1
    sign[(X==255)&(sign==1)] = -1
    X[prob<payload] += sign[prob<payload]
    return X.astype('uint8')
# }}}

# {{{ lsbr()
def lsbr(path, payload):
    s = int.from_bytes(os.urandom(4), 'big')
    numpy.random.seed(s)
    payload = float(payload)
    X = imread(path)
    Z = X.copy()
    prob = np.random.uniform(low=0., high=1, size=X.shape)
    msg = np.random.randint(0, 2, size=X.shape).astype('uint8')
    X[prob<payload] = X[prob<payload] - X[prob<payload]%2 + msg[prob<payload]
    return X
# }}}

# {{{ _steghide_capacity()
def _steghide_capacity(path):
    """ Capacity in bytes estimated by steghide, or None """
    p=subprocess.run(["steghide", "info", os.path.abspath(path)],
                     input=b'n',
                     stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL,
                     env=dict(os.environ, LANG="C", LC_ALL="C"))
    output = p.stdout.decode(errors="replace")

    for line in output.splitlines():
        if "capacity" in line:  
            m = 1 
            line = line.replace("capacity: ", "") 
            if "KB" in line: 
                line = line.replace("KB", "") 
                m = 1024  
            elif "MB" in line:  
                line = line.replace("MB", "") 
                m = 1024*1024 
            elif "Byte" in line: 
                line = line.replace("Byte", "")  
            return int(float(line)*m) 
    return None
# }}}

# {{{ _secret_file()
def _secret_file(nbytes):
    """ Temporary file with random data to embed """
    fd, secret_path = tempfile.mkstemp(suffix=".data")
    with os.fdopen(fd, "wb") as secret:
        secret.write(os.urandom(nbytes))
    return secret_path
# }}}

# {{{ steghide()
def steghide(path, payload, dst_path):

    capacity = _steghide_capacity(path)
    if capacity is None:
        print("ERROR: can not get capacity for", path)
        sys.exit(1)

    nbytes = int(capacity*float(payload));

    password = ''.join(random.sample(string.ascii_letters+string.digits, 8))

    secret_path = _secret_file(nbytes)
    try:
        subprocess.run(["steghide", "embed", "-cf", os.path.abspath(path),
                        "-ef", secret_path, "-sf", os.path.abspath(dst_path),
                        "-p", password, "-Z", "-q"])
    finally:
        os.remove(secret_path)

# }}}

# {{{ f5()
def f5(path, payload, dst_path):

    # Payload in bits per nonzero AC coefficient, as in the other JPEG
    # simulators (DC coefficients are not counted)
    nz_ac = 0
    jpeg = JPEG(path)
    for i in range(jpeg.components()):
        coeffs = jpeg.coeffs(i)
        nz_ac += np.count_nonzero(coeffs) - np.count_nonzero(coeffs[0::8, 0::8])
    nbytes = int(round(nz_ac*float(payload)/8))

    # F5 decompresses the image and compresses it again (quality 80 by
    # default): keep the quality of the source image
    quality = utils.jpeg_quality(path, default=80)

    # Get the directory where the resources are installed
    dir_path = os.path.dirname(os.path.realpath(__file__))
    dir_path = os.path.join(dir_path, os.pardir, 'aletheia-cache', 'F5')
    utils.check_bin("java")   
    utils.allow_f5_java()

    print("payload:", payload, "bytes to hide:", nbytes, "quality:", quality)

    password = ''.join(random.sample(string.ascii_letters+string.digits, 8))

    # F5 uses AWT and needs a display: use a virtual one if there is none
    cmd = ["java", "Embed", "-p", password, "-q", str(quality), "-e", None,
           os.path.abspath(path), os.path.abspath(dst_path)]
    if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a"] + cmd

    secret_path = _secret_file(nbytes)
    cmd[cmd.index(None)] = secret_path
    try:
        p = subprocess.run(cmd, cwd=dir_path, stderr=subprocess.PIPE)
    finally:
        os.remove(secret_path)
    stderr = p.stderr.decode(errors="replace")
    sys.stderr.write(stderr)
    if "HeadlessException" in stderr:
        print("ERROR: F5 needs a graphical display. Set DISPLAY or install "
              "xvfb (xvfb-run)")
        if os.path.exists(dst_path) and os.path.getsize(dst_path)==0:
            os.remove(dst_path)

# }}}

# {{{ outguess()
def outguess(path, payload, dst_path):

    # XXX: We use steghide to estimate the capacity, this is not a good
    # option but Outguess does not provide this feature.
    capacity = _steghide_capacity(path)
    if capacity is None:
        print("ERROR: can not get capacity for", path)
        sys.exit(1)


    password = ''.join(random.sample(string.ascii_letters+string.digits, 8))


    # Outguess fails frequently, so we make several attempts while reducing 
    # the payload
    for i in range(100): 
        nbytes = int(capacity*float(payload));
        payload = float(payload)*0.9
        secret_path = _secret_file(nbytes)
        try:
            subprocess.run(["outguess", "-k", password, "-d", secret_path,
                            os.path.abspath(path), os.path.abspath(dst_path)],
                           stderr=subprocess.DEVNULL)
        finally:
            os.remove(secret_path)
        if os.path.exists(dst_path) and os.path.getsize(dst_path)>0:
            return
    print("WARNING: Outguess embedding failed:", path)

# }}}

# {{{ steganogan()
def steganogan(path, payload, dst_path):

    I = imread(path)
    capacity = 1
    for m in I.shape:
        capacity *= m
    nbytes = int(capacity*float(payload)/8);
    #print("nbytes:", nbytes)

    msg = ''.join(random.choice(string.ascii_letters+string.digits) for i in range(nbytes))
    # steganogan_cli loads the pretrained models with a restricted unpickler,
    # since they can not be loaded with torch.load(weights_only=True)
    cli = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                       "steganogan_cli.py")
    subprocess.run([sys.executable, cli, "encode", "--cpu",
                    os.path.abspath(path), msg, "-o", os.path.abspath(dst_path)])

# }}}

# {{{ QIM: quantization index modulation
#
# Robust embedding (watermarking-style): each message bit moves a transform
# coefficient to one of two interleaved lattices, delta*Z (bit 0) and
# delta*Z + delta/2 (bit 1), and the receiver decodes it by finding the
# nearest lattice, so the bit survives any noise smaller than delta/4 [1].
# Variants:
#   - QIM: the plain lattices.
#   - Dither modulation (DM): both lattices shifted by a secret dither,
#     uniform in [0, delta) and different for each coefficient [1].
#   - Distortion-compensated QIM (DC-QIM): the coefficient only moves a
#     fraction alpha of the way to the lattice point, with a secret dither;
#     the rest of the host remains as noise. It is the scalar Costa
#     scheme [2].
#   - Spread transform dither modulation (STDM): the bit is embedded in the
#     projection of a vector of coefficients on a secret direction, so the
#     change is spread over all of them [1].
# The coefficients are those of the luminance: mid frequencies of the 8x8
# orthonormal DCT (3 <= u+v <= 5, 15 per block) or the detail subbands
# (HL, LH) of level 2 of the orthonormal Haar wavelet. The change of the
# luminance is added to the three channels, which keeps the chrominance.
# The payload is the fraction of those coefficients that carry a message bit
# (in STDM, the fraction of blocks), chosen at random, and the message bits
# are random, as an encrypted message.
#
# [1] B. Chen and G. W. Wornell, "Quantization index modulation: a class of
#     provably good methods for digital watermarking and information
#     embedding", IEEE Trans. Information Theory 47(4), 2001.
# [2] J. J. Eggers, R. Bauml, R. Tzschoppe and B. Girod, "Scalar Costa
#     scheme for information embedding", IEEE Trans. Signal Processing
#     51(4), 2003.

QIM_DELTA = 16.0
STDM_DELTA = 40.0
DC_QIM_ALPHA = 0.7
QIM_DCT_BAND = [(u, v) for u in range(8) for v in range(8) if 3 <= u+v <= 5]

def _qim_rng():
    return np.random.default_rng(int.from_bytes(os.urandom(8), 'big'))

def _qim_quantize(x, bits, delta, dither=0.0, alpha=1.0):
    """ Moves x towards the lattice of each bit: delta*Z + dither + bit*delta/2 """
    offset = dither + bits*delta/2
    q = np.round((x-offset)/delta)*delta + offset
    return x + alpha*(q-x)

def qim_decode(y, delta, dither=0.0):
    """ Bit of the nearest lattice (bit 0: delta*Z + dither, bit 1: + delta/2) """
    r = np.mod(y-dither, delta)
    return ((r > delta/4) & (r < 3*delta/4)).astype(np.uint8)

def _qim_read(path):
    """ Image as float and its luminance (ITU-R BT.601, as in JPEG) """
    X = np.asarray(imread(path)).astype(np.float64)
    if X.ndim == 2:
        return X, X.copy()
    if X.shape[2] < 3:
        return X, X[:,:,0].copy()
    Y = 0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2]
    return X, Y

def _qim_write(X, Y, Y_stego):
    """ Adds the change of the luminance to the color channels (the alpha
        channel, if any, is kept) """
    D = Y_stego - Y
    S = X.copy()
    if S.ndim == 2:
        S += D
    elif S.shape[2] < 3:
        S[:,:,0] += D
    else:
        S[:,:,:3] += D[:,:,None]
    return np.clip(np.round(S), 0, 255).astype(np.uint8)

def block_dct(Y):
    """ Orthonormal 8x8 DCT of the whole blocks: array (rows, cols, 8, 8) """
    from scipy.fft import dctn
    h, w = Y.shape[0]//8*8, Y.shape[1]//8*8
    B = Y[:h,:w].reshape(h//8, 8, w//8, 8).transpose(0, 2, 1, 3)
    return dctn(B, axes=(2, 3), norm='ortho')

def block_idct(C, Y):
    """ Y with its whole 8x8 blocks replaced by the inverse DCT of C """
    from scipy.fft import idctn
    B = idctn(C, axes=(2, 3), norm='ortho')
    h, w = C.shape[0]*8, C.shape[1]*8
    Z = Y.copy()
    Z[:h,:w] = B.transpose(0, 2, 1, 3).reshape(h, w)
    return Z

def haar2(Y):
    """ Orthonormal 2D Haar of one level: LL, HL, LH, HH """
    a, b = Y[0::2,0::2], Y[0::2,1::2]
    c, d = Y[1::2,0::2], Y[1::2,1::2]
    return (a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2

def ihaar2(LL, HL, LH, HH):
    Y = np.empty((LL.shape[0]*2, LL.shape[1]*2))
    Y[0::2,0::2] = (LL+HL+LH+HH)/2
    Y[0::2,1::2] = (LL-HL+LH-HH)/2
    Y[1::2,0::2] = (LL+HL-LH-HH)/2
    Y[1::2,1::2] = (LL-HL-LH+HH)/2
    return Y

def dwt_detail(Y):
    """ Level 2 Haar of the whole 4x4 blocks: (HL2, LH2) and what is needed
        to invert it """
    h, w = Y.shape[0]//4*4, Y.shape[1]//4*4
    LL1, HL1, LH1, HH1 = haar2(Y[:h,:w])
    LL2, HL2, LH2, HH2 = haar2(LL1)
    return (HL2, LH2), (LL2, HH2, HL1, LH1, HH1)

def dwt_detail_inverse(details, rest, Y):
    HL2, LH2 = details
    LL2, HH2, HL1, LH1, HH1 = rest
    LL1 = ihaar2(LL2, HL2, LH2, HH2)
    Z = Y.copy()
    h, w = LL1.shape[0]*2, LL1.shape[1]*2
    Z[:h,:w] = ihaar2(LL1, HL1, LH1, HH1)
    return Z

def _qim_select(n, payload, rng):
    """ Random positions of round(payload*n) of n coefficients """
    k = int(round(min(max(float(payload), 0.0), 1.0)*n))
    return np.sort(rng.choice(n, size=k, replace=False))

def qim_dct_embed(Y, payload, delta, dithered, alpha, rng):
    """ QIM, DM or DC-QIM in the mid-frequency DCT coefficients. Returns the
        stego luminance and the key: positions, bits and dither """
    C = block_dct(Y)
    band = np.stack([C[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1)
    flat = band.reshape(-1)
    pos = _qim_select(flat.size, payload, rng)
    bits = rng.integers(0, 2, size=pos.size)
    dither = rng.uniform(0, delta, size=pos.size) if dithered else np.zeros(pos.size)
    flat[pos] = _qim_quantize(flat[pos], bits, delta, dither, alpha)
    band = flat.reshape(band.shape)
    for i, (u, v) in enumerate(QIM_DCT_BAND):
        C[:,:,u,v] = band[:,:,i]
    return block_idct(C, Y), {"pos": pos, "bits": bits, "dither": dither}

def qim_dct_coefficients(Y):
    """ The coefficients qim_dct_embed() uses, in its order """
    C = block_dct(Y)
    return np.stack([C[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1).reshape(-1)

def stdm_dct_embed(Y, payload, delta, rng):
    """ STDM: one bit per block, in the projection of its mid-frequency
        coefficients on a secret unit vector, with a secret dither """
    C = block_dct(Y)
    band = np.stack([C[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1)
    V = band.reshape(-1, len(QIM_DCT_BAND))
    pos = _qim_select(V.shape[0], payload, rng)
    U = rng.normal(size=(pos.size, V.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    bits = rng.integers(0, 2, size=pos.size)
    dither = rng.uniform(0, delta, size=pos.size)
    p = np.sum(V[pos]*U, axis=1)
    V[pos] += (_qim_quantize(p, bits, delta, dither)-p)[:,None]*U
    band = V.reshape(band.shape)
    for i, (u, v) in enumerate(QIM_DCT_BAND):
        C[:,:,u,v] = band[:,:,i]
    return block_idct(C, Y), {"pos": pos, "bits": bits, "dither": dither, "U": U}

def qim_dwt_embed(Y, payload, delta, rng):
    """ QIM in the HL and LH subbands of level 2 of the Haar wavelet """
    details, rest = dwt_detail(Y)
    flat = np.concatenate([d.reshape(-1) for d in details])
    pos = _qim_select(flat.size, payload, rng)
    bits = rng.integers(0, 2, size=pos.size)
    flat[pos] = _qim_quantize(flat[pos], bits, delta)
    n = details[0].size
    details = (flat[:n].reshape(details[0].shape), flat[n:].reshape(details[1].shape))
    return dwt_detail_inverse(details, rest, Y), {"pos": pos, "bits": bits}

def qim_dct(path, payload, delta=QIM_DELTA):
    X, Y = _qim_read(path)
    Ys, _ = qim_dct_embed(Y, payload, float(delta), False, 1.0, _qim_rng())
    return _qim_write(X, Y, Ys)

def qim_dct_dither(path, payload, delta=QIM_DELTA):
    X, Y = _qim_read(path)
    Ys, _ = qim_dct_embed(Y, payload, float(delta), True, 1.0, _qim_rng())
    return _qim_write(X, Y, Ys)

def dc_qim_dct(path, payload, delta=QIM_DELTA):
    X, Y = _qim_read(path)
    Ys, _ = qim_dct_embed(Y, payload, float(delta), True, DC_QIM_ALPHA, _qim_rng())
    return _qim_write(X, Y, Ys)

def stdm_dct(path, payload, delta=STDM_DELTA):
    X, Y = _qim_read(path)
    Ys, _ = stdm_dct_embed(Y, payload, float(delta), _qim_rng())
    return _qim_write(X, Y, Ys)

def qim_dwt(path, payload, delta=QIM_DELTA):
    X, Y = _qim_read(path)
    Ys, _ = qim_dwt_embed(Y, payload, float(delta), _qim_rng())
    return _qim_write(X, Y, Ys)

# JPEG variants: the same schemes on the quantized luminance coefficients of
# a JPEG file (mid frequencies, 3 <= u+v <= 5), which is how robust JPEG
# steganography survives a recompression: a step of delta quantization steps
# keeps the bit while the new quantization step is small enough. The step is
# an even integer, the dither of each coefficient an integer and the result
# is rounded to an integer, so the output is a JPEG with the same
# quantization tables.
# QIM_JPEG_DELTA 4: the coefficients that carry a bit end in 4Z (bit 0) or
# 4Z+2 (bit 1). DC-QIM and STDM need larger steps, since the rounding to an
# integer adds noise to the partial move (DC-QIM) or to the projection (STDM).
QIM_JPEG_DELTA = 4
DC_QIM_JPEG_DELTA = 8
STDM_JPEG_DELTA = 8

def jpeg_blocks(C):
    """ Coefficient array of jpeg_read (8x8 blocks in place) as an array
        (rows, cols, 8, 8) of its whole blocks """
    h, w = C.shape[0]//8*8, C.shape[1]//8*8
    return C[:h,:w].reshape(h//8, 8, w//8, 8).transpose(0, 2, 1, 3)

def _jpeg_unblocks(B, C):
    Z = C.copy()
    h, w = B.shape[0]*8, B.shape[1]*8
    Z[:h,:w] = B.transpose(0, 2, 1, 3).reshape(h, w)
    return Z

def qim_jpeg_coefficients(C):
    """ The coefficients the JPEG QIM simulators use, in their order """
    B = jpeg_blocks(C)
    return np.stack([B[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1).reshape(-1)

def _jpeg_even_delta(delta):
    delta = int(round(float(delta)))
    if delta < 2 or delta % 2:
        raise ValueError("delta must be an even integer of at least 2 for JPEG")
    return delta

def qim_jpeg_embed(C, payload, delta, dithered, alpha, rng):
    """ QIM, DM or DC-QIM in the quantized mid-frequency coefficients C
        (luminance, as read by jpeg_read). Returns the new coefficients and
        the key """
    B = jpeg_blocks(C).astype(np.float64)
    band = np.stack([B[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1)
    flat = band.reshape(-1)
    pos = _qim_select(flat.size, payload, rng)
    bits = rng.integers(0, 2, size=pos.size)
    dither = rng.integers(0, delta, size=pos.size).astype(np.float64) if dithered \
             else np.zeros(pos.size)
    flat[pos] = np.round(_qim_quantize(flat[pos], bits, delta, dither, alpha))
    band = flat.reshape(band.shape)
    for i, (u, v) in enumerate(QIM_DCT_BAND):
        B[:,:,u,v] = band[:,:,i]
    return _jpeg_unblocks(B, C), {"pos": pos, "bits": bits, "dither": dither}

def stdm_jpeg_embed(C, payload, delta, rng):
    """ STDM in the quantized mid-frequency coefficients: one bit per block.
        After rounding the vector to integers, the projection is checked and,
        if the bit would be decoded wrong, moved again """
    B = jpeg_blocks(C).astype(np.float64)
    band = np.stack([B[:,:,u,v] for u, v in QIM_DCT_BAND], axis=-1)
    V = band.reshape(-1, len(QIM_DCT_BAND))
    pos = _qim_select(V.shape[0], payload, rng)
    U = rng.normal(size=(pos.size, V.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    bits = rng.integers(0, 2, size=pos.size)
    dither = rng.uniform(0, delta, size=pos.size)
    W = V[pos]
    p = np.sum(W*U, axis=1)
    target = _qim_quantize(p, bits, delta, dither)
    W2 = np.round(W + (target-p)[:,None]*U)
    for _ in range(8):
        wrong = qim_decode(np.sum(W2*U, axis=1), delta, dither) != bits
        if not wrong.any():
            break
        # Move the coefficient with the largest weight in the direction that
        # brings the projection back to the target
        r = target[wrong] - np.sum(W2[wrong]*U[wrong], axis=1)
        k = np.argmax(np.abs(U[wrong]), axis=1)
        rows = np.flatnonzero(wrong)
        W2[rows, k] += np.sign(r*U[rows, k])
    V[pos] = W2
    band = V.reshape(band.shape)
    for i, (u, v) in enumerate(QIM_DCT_BAND):
        B[:,:,u,v] = band[:,:,i]
    return _jpeg_unblocks(B, C), {"pos": pos, "bits": bits, "dither": dither, "U": U}

def _qim_jpeg(path, payload, dst_path, embed):
    """ Reads the luminance coefficients, embeds and writes the JPEG """
    if not utils.is_jpeg_file(path):
        raise ValueError("a JPEG image is needed: "+path)
    C = octave_interface._jpeg_luma_many([path])[0]
    Cs, _ = embed(np.asarray(C, dtype=np.float64))
    octave_interface.jpeg_write_luma(path, Cs, dst_path)

def qim_jpeg(path, payload, dst_path, delta=QIM_JPEG_DELTA):
    d = _jpeg_even_delta(delta)
    _qim_jpeg(path, payload, dst_path,
              lambda C: qim_jpeg_embed(C, payload, d, False, 1.0, _qim_rng()))

def qim_jpeg_dither(path, payload, dst_path, delta=QIM_JPEG_DELTA):
    d = _jpeg_even_delta(delta)
    _qim_jpeg(path, payload, dst_path,
              lambda C: qim_jpeg_embed(C, payload, d, True, 1.0, _qim_rng()))

def dc_qim_jpeg(path, payload, dst_path, delta=DC_QIM_JPEG_DELTA):
    d = _jpeg_even_delta(delta)
    _qim_jpeg(path, payload, dst_path,
              lambda C: qim_jpeg_embed(C, payload, d, True, DC_QIM_ALPHA, _qim_rng()))

def stdm_jpeg(path, payload, dst_path, delta=STDM_JPEG_DELTA):
    d = _jpeg_even_delta(delta)
    _qim_jpeg(path, payload, dst_path,
              lambda C: stdm_jpeg_embed(C, payload, d, _qim_rng()))
# }}}

# {{{ adversarial_adaptive()
# XXX EXPERIMENTAL XXX

def ternary_entropyf(pP1, pM1):
    # {{{
    p0 = 1-pP1-pM1
    P = np.hstack((p0.flatten(), pP1.flatten(), pM1.flatten()))
    H = -P*np.log2(P)
    eps = 2.2204e-16
    H[P<eps] = 0
    H[P>1-eps] = 0
    return np.sum(H)
    # }}}

def calc_lambda(rho_p1, rho_m1, message_length, n):
    # {{{
    l3 = 1e+3
    m3 = float(message_length+1)
    iterations = 0
    while m3 > message_length:
        l3 = l3 * 2
        pP1 = (np.exp(-l3 * rho_p1)) / (1 + np.exp(-l3 * rho_p1) + np.exp(-l3 * rho_m1))
        pM1 = (np.exp(-l3 * rho_m1)) / (1 + np.exp(-l3 * rho_p1) + np.exp(-l3 * rho_m1))
        m3 = ternary_entropyf(pP1, pM1)

        iterations += 1
        if iterations > 10:
            return l3
    l1 = 0
    m1 = float(n)
    lamb = 0
    iterations = 0
    alpha = float(message_length)/n
    # limit search to 30 iterations and require that relative payload embedded 
    # is roughly within 1/1000 of the required relative payload
    while float(m1-m3)/n > alpha/1000.0 and iterations<300:
        lamb = l1+(l3-l1)/2
        pP1 = (np.exp(-lamb*rho_p1))/(1+np.exp(-lamb*rho_p1)+np.exp(-lamb*rho_m1))
        pM1 = (np.exp(-lamb*rho_m1))/(1+np.exp(-lamb*rho_p1)+np.exp(-lamb*rho_m1))
        m2 = ternary_entropyf(pP1, pM1)
        if m2 < message_length:
            l3 = lamb
            m3 = m2
        else:
            l1 = lamb
            m1 = m2
        iterations = iterations + 1
    return lamb
    # }}}

def embedding_simulator(x, rho_p1, rho_m1, m):
    # {{{
    n = x.shape[0]*x.shape[1]
    lamb = calc_lambda(rho_p1, rho_m1, m, n)
    pChangeP1 = (np.exp(-lamb * rho_p1)) / (1 + np.exp(-lamb * rho_p1) + np.exp(-lamb * rho_m1));
    pChangeM1 = (np.exp(-lamb * rho_m1)) / (1 + np.exp(-lamb * rho_p1) + np.exp(-lamb * rho_m1));
    y = x.copy()
    randChange = np.random.rand(y.shape[0], y.shape[1])
    y[randChange < pChangeP1] = y[randChange < pChangeP1] + 1;
    y[(randChange >= pChangeP1) & (randChange < pChangeP1+pChangeM1)] = y[(randChange >= pChangeP1) & (randChange < pChangeP1+pChangeM1)] - 1;
    # }}}
    return y

def adversarial_adaptive(path, payload):

    payload = float(payload)
    C = imread(path).astype('int16')
    S = C.copy()

    import aletheialib.models

    bn = os.path.basename(path)+'.npy'
    gradient_path = os.path.join("/tmp/gradients", bn)
    print("load gradient", gradient_path)
    gradient = np.load(gradient_path)
    gradient = gradient.reshape((gradient.shape[1:]))

    WET_COST = 10**10

    rho_p1 = np.ones(C.shape)*WET_COST
    rho_m1 = np.ones(C.shape)*WET_COST
    rho_p1[gradient<0] = 1
    rho_m1[gradient>0] = 1

    """
    rho = 1/gradient.reshape((gradient.shape[1:]))

    rho_p1 = rho.copy()
    rho_p1[rho_p1<0] = WET_COST

    rho_m1 = rho.copy()
    rho_m1[rho_m1>0] = WET_COST
    rho_m1 = np.abs(rho_m1)

    rho_p1 += 10e-3
    rho_m1 += 10e-3
    """




    #rho_p1 = np.ones(C.shape)
    #rho_m1 = np.ones(C.shape)

    for channel in range(S.shape[2]):
        num_bits = round(payload * S.shape[0]*S.shape[1])
        S[:,:,channel] = embedding_simulator(
            S[:,:,channel], 
            rho_p1[:,:,channel], 
            rho_m1[:,:,channel], 
            num_bits
        )
        #print("--")
        #print(C[:2,:10,channel])
        #print(S[:2,:10,channel])
        print("payload:", payload, num_bits, "channel:", channel, "modifs:", np.sum(np.abs(S[:,:,channel].astype("int16")-C[:,:,channel].astype("int16"))))

    return S.astype('uint8')
# }}}

# {{{ embedding_fn()
def embedding_fn(name):
    if name=="lsbr-sim":
        return lsbr
    if name=="lsbm-sim":
        return lsbm
    if name=="hugo-sim":
        return hugo
    if name=="wow-sim":
        return wow
    if name=="s-uniward-sim":
        return s_uniward
    if name=="s-uniward-color-sim":
        return s_uniward_color
    if name=="j-uniward-sim":
        return j_uniward
    if name=="j-uniward-color-sim":
        return j_uniward_color
    if name=="j-mipod-sim":
        return j_mipod
    if name=="j-mipod-color-sim":
        return j_mipod_color
    if name=="hill-sim":
        return hill
    if name=="hill-color-sim":
        return hill_color
    if name=="ebs-sim":
        return ebs
    if name=="ebs-color-sim":
        return ebs_color
    if name=="ued-sim":
        return ued
    if name=="ued-color-sim":
        return ued_color
    if name=="nsf5-sim":
        return nsf5
    if name=="nsf5-color-sim":
        return nsf5_color
    if name=="steghide-sim":
        return steghide
    if name=="outguess-sim":
        return outguess
    if name=="steganogan-sim":
        return steganogan
    if name=="f5-sim":
        return f5
    if name=="qim-dct-sim":
        return qim_dct
    if name=="qim-dct-dither-sim":
        return qim_dct_dither
    if name=="dc-qim-dct-sim":
        return dc_qim_dct
    if name=="stdm-dct-sim":
        return stdm_dct
    if name=="qim-dwt-sim":
        return qim_dwt
    if name=="qim-jpeg-sim":
        return qim_jpeg
    if name=="qim-jpeg-dither-sim":
        return qim_jpeg_dither
    if name=="dc-qim-jpeg-sim":
        return dc_qim_jpeg
    if name=="stdm-jpeg-sim":
        return stdm_jpeg
    #print(f"|{name}|")
    print("Unknown simulator:", name)
    sys.exit(1)
# }}}






