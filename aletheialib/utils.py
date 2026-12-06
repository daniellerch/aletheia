#!/usr/bin/python

import os
import re
import sys
import zipfile
import subprocess
from PIL import Image
import urllib.request
import urllib.error


EXTERNAL_RESOURCES='https://raw.githubusercontent.com/daniellerch/aletheia-external-resources/main/'

# {{{ octave_str()
def octave_str(s):
    """ Quote a string as an Octave literal, so that a file name can not
        break or inject Octave code """
    s = str(s)
    if s.isprintable():
        return "'" + s.replace("'", "''") + "'"
    # Newlines, control characters or bytes that are not valid UTF-8
    return "char(["+",".join(str(b) for b in os.fsencode(s))+"])"
# }}}

# {{{ run_octave()
def run_octave(m_code):
    """ Run Octave code without a shell """
    return subprocess.run(["octave", "-q", "--no-gui", "--eval", m_code],
                          stdout=subprocess.PIPE)
# }}}

# {{{ jpeg_quality()
def jpeg_quality(path, default=95):
    """ JPEG quality estimated by ImageMagick """
    try:
        p = subprocess.run(["identify", "-format", "%Q", os.path.abspath(path)],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return int(p.stdout)
    except Exception:
        return default
# }}}

def _more_than_8_bits(image):
    """ True if the samples of an opened PIL image have more than 8 bits.
        Pillow reads some 16-bit images (PNG, PPM) as 8-bit RGB, so the
        mode is not enough: the raw mode of the data is checked too """
    if image.mode in ["I", "F"] or image.mode.startswith("I;"):
        return True
    bps = getattr(image, "tag_v2", {}).get(258)
    if bps and max(bps if isinstance(bps, tuple) else (bps,)) > 8:
        return True
    for tile in image.tile:
        args = tile[3] if len(tile) > 3 else None
        if not isinstance(args, tuple):
            args = (args,)
        for a in args:
            if isinstance(a, str) and (";16" in a or ";32" in a):
                return True
            if isinstance(a, int) and a > 255 and tile[0] == "ppm":
                return True
    return False

def is_8bit_image(path):
    """ True if the image can be opened and has 8 bits per sample """
    try:
        with Image.open(path) as image:
            return not _more_than_8_bits(image)
    except Exception:
        return False

def is_jpeg_file(path):
    """ True if the file content is JPEG (signature FF D8 FF), whatever its
        extension """
    try:
        with open(path, "rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False

JPEG_EXTENSIONS = (".jpg", ".jpeg", ".jpe", ".jfif")

def image_type_error(path):
    """ Error message if the content (JPEG or not) does not match the file
        extension, or None. The rest of the pipeline keeps the file name, so
        both must agree """
    jpeg_ext = os.path.splitext(path)[1].lower() in JPEG_EXTENSIONS
    jpeg_content = is_jpeg_file(path)
    if jpeg_content and not jpeg_ext:
        return "it is a JPEG image, but its extension is not .jpg/.jpeg: rename it"
    if jpeg_ext and not jpeg_content:
        return "it has a JPEG extension but it is not a JPEG image: rename it with its real extension"
    return None

PALETTE_ERROR = ("palette images (GIF, PNG with a palette) are not supported: "
                 "the pixel-domain methods analyze pixel values, and the "
                 "message would be in the palette indices")

def is_palette_image(path):
    """ True if the image stores palette indices instead of pixel values """
    try:
        with Image.open(path) as image:
            return image.mode in ("P", "PA")
    except Exception:
        return False

def is_valid_image(path):

    try:
        image = Image.open(path)
    except Exception as e:
        print(str(e))
        return False

    # Steganalysis works on the 8-bit samples; reducing a 16-bit image to 8
    # bits would discard the bits that carry the message
    if _more_than_8_bits(image):
        print("Images with more than 8 bits per sample are not supported:", path)
        return False

    if image.mode in ("P", "PA"):
        print("Images with a palette are not supported:", path)
        return False

    try:
        image.verify()
    except Exception as e:
        print(str(e))
        return False

    return True

def absolute_path(path):

    if os.path.isabs(path):
        return path

    return os.path.join(os.getcwd(), path)



def natural_sort_key(s, _nsre=re.compile('([0-9]+)')):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(_nsre, s)]    


def pair_by_basename(A_files, B_dir):
    """Return (A, B) lists aligned by basename, skipping A files without B."""
    A_ok, B_ok = [], []
    for a in sorted(A_files):
        b = os.path.join(B_dir, os.path.basename(a))
        if os.path.isfile(b):
            A_ok.append(a)
            B_ok.append(b)
        else:
            print("WARNING: no B image for", a, "(ignored)")
    return A_ok, B_ok


def which(program):

    def is_exe(fpath):
        return os.path.isfile(fpath) and os.access(fpath, os.X_OK)

    fpath, fname = os.path.split(program)
    if fpath:
        if is_exe(program):
            return program
    else:
        for path in os.environ["PATH"].split(os.pathsep):
            exe_file = os.path.join(path, program)
            if is_exe(exe_file):
                return exe_file

    return None

def check_bin(cmd):
    import shutil
    if not shutil.which(cmd):
        print("ERROR: you need to install "+cmd+" to run this command!");
        sys.exit(1)

def allow_f5_java():
    """ F5 uses sun.security.provider.SecureRandom, which Java 9+ does not
        export: allow it for the java processes started from here. Java 8
        ignores JDK_JAVA_OPTIONS """
    flag = "--add-exports=java.base/sun.security.provider=ALL-UNNAMED"
    opts = os.environ.get("JDK_JAVA_OPTIONS", "")
    if flag not in opts:
        os.environ["JDK_JAVA_OPTIONS"] = (opts+" "+flag).strip()

# {{{ init_tensorflow_safe()
def init_tensorflow_safe(prefer_gpu: bool = True, quiet: bool = True):
    """
    Bomb-proof TensorFlow init with real GPU validation.

    Strategy:
      1) BEFORE importing tensorflow in the current process, run a tiny probe in a
         separate subprocess to check whether CUDA/GPU initialization actually works.
      2) If the probe fails (VirtualBox, missing drivers, broken CUDA/cuDNN, no device),
         force CPU-only via CUDA_VISIBLE_DEVICES=-1 in the current process.
      3) Import tensorflow only after the decision is made.

    IMPORTANT:
      - Call this function before importing tensorflow/keras anywhere else.
      - Call it only once (e.g., in your main entry point).
    """
    import os
    import sys
    import subprocess

    # Reduce TF native logs (C++). Setting to "3" hides ERROR lines too.
    if quiet:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    def gpu_probe_ok() -> bool:
        """Return True only if TF can see a GPU and execute a tiny op successfully."""
        if not prefer_gpu:
            return False

        # Quick heuristic: if there are no NVIDIA device files, GPU won't work.
        # This is very common in VMs/containers without GPU passthrough.
        if sys.platform.startswith("linux"):
            try:
                import glob
                if not glob.glob("/dev/nvidia*"):
                    return False
            except Exception:
                pass

        # Run a separate Python process to avoid polluting the main process.
        probe_code = r"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise SystemExit(2)
# Force a minimal GPU-related init path; if CUDA is broken, this often fails here.
x = tf.constant([1.0]) + tf.constant([2.0])
_ = x.numpy()
"""

        try:
            p = subprocess.run(
                [sys.executable, "-c", probe_code],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,  # keep it silent even if CUDA prints errors
                env=os.environ.copy(),
            )
            return p.returncode == 0
        except Exception:
            return False

    # Decide CPU vs GPU BEFORE importing TensorFlow in this process
    if not gpu_probe_ok():
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import tensorflow as tf
    return tf

# }}}

# {{{ download_octave_code()
def _license_not_accepted(local_license_file, message):
    """ The license is downloaded to show it: without acceptance it is
        removed, so the cache only keeps the licenses of the code it has """
    if os.path.isfile(local_license_file):
        os.remove(local_license_file)
    print(message)
    sys.exit(1)

def download_octave_code(method):

    currdir=os.path.dirname(__file__)
    basedir=os.path.abspath(os.path.join(currdir, os.pardir))
    cache_dir = os.path.join(basedir, 'aletheia-cache', 'octave')

    remote_octave_file = EXTERNAL_RESOURCES+'octave/code/'+method+'.m'
    remote_license_file = EXTERNAL_RESOURCES+'octave/code/'+method+'.LICENSE'

    local_octave_file = os.path.join(cache_dir, method+'.m')
    local_license_file = os.path.join(cache_dir, method+'.LICENSE')

    # Has the file already been downloaded?
    if os.path.isfile(local_octave_file): 
        return

    # Download the license if available
    os.makedirs(cache_dir, exist_ok=True)
    try:
        urllib.request.urlretrieve(remote_license_file, local_license_file)
    except:
        print("Error,", method, "license cannot be downloaded")
        sys.exit(1)


    # Accept license
    print("\nCODE:", method)
    print("\nTo proceed, kindly confirm your acceptance of the license and your")
    print("agreement to download the code from 'aletheia-external-resources'\n")

    print("LICENSE:\n")
    with open(local_license_file, 'r') as f:
        print(f.read())

    r = ""
    while r not in ["y", "n"]:
        r = input("Do you agree? (y/n): ")
        if r == "n":
            _license_not_accepted(local_license_file, "The terms have not been accepted\n")
        elif r == "y":
            break

    # Download code
    try:
        urllib.request.urlretrieve(remote_octave_file, local_octave_file)
    except:
        _license_not_accepted(local_license_file, f"Error, {method} code cannot be downloaded")

# }}}

# {{{ download_octave_aux_file()
def download_octave_aux_file(fname):

    currdir=os.path.dirname(__file__)
    basedir=os.path.abspath(os.path.join(currdir, os.pardir))
    cache_dir = os.path.join(basedir, 'aletheia-cache', 'octave')

    remote_octave_file = EXTERNAL_RESOURCES+'octave/code/'+fname
    local_octave_file = os.path.join(cache_dir, fname)

    # Has the file already been downloaded?
    if os.path.isfile(local_octave_file): 
        return

    # Download the file
    os.makedirs(cache_dir, exist_ok=True)
    try:
        urllib.request.urlretrieve(remote_octave_file, local_octave_file)
    except:
        print("Error,", fname, "code cannot be downloaded")
        sys.exit(1)

# }}}

# {{{ download_octave_jpeg_toolbox()
def download_octave_jpeg_toolbox():

    currdir=os.path.dirname(__file__)
    basedir=os.path.abspath(os.path.join(currdir, os.pardir))
    cache_dir = os.path.join(basedir, 'aletheia-cache')

    # Has the JPEG TOOLBOX already been downloaded?
    if os.path.isfile(os.path.join(cache_dir, 'jpeg_toolbox/Makefile')):
        return

    # Download the license if available
    os.makedirs(os.path.join(cache_dir, "jpeg_toolbox"), exist_ok=True)
    licpath = 'jpeg_toolbox/LICENSE'
    remote_license_file = EXTERNAL_RESOURCES+'octave/'+licpath
    local_license_file = os.path.join(cache_dir, licpath)
    try:
        urllib.request.urlretrieve(remote_license_file, local_license_file)
    except Exception as e:
        print("Error, JPEG TOOLBOX license cannot be downloaded")
        sys.exit(1)

    # Accept license
    print("\nTo use this command, you must accept the license of the JPEG TOOLBOX. In that")
    print("case, we will download the JPEG TOOLBOX from 'aletheia-external-resources'.\n")
    with open(local_license_file, 'r') as f:
        print(f.read())

    r = ""
    while r not in ["y", "n"]:
        r = input("Do you accept the license? (y/n): ")
        if r == "n":
            _license_not_accepted(local_license_file, "The license has not been accepted\n")
        elif r == "y":
            break


    # Download Mathlab file
    f = 'JPEG_READ_STRUCT.m'
    remote_file = EXTERNAL_RESOURCES+'octave/code/'+f
    local_file = os.path.join(cache_dir, 'octave', f)
    os.makedirs(os.path.join(cache_dir, "octave"), exist_ok=True)
    try:
        urllib.request.urlretrieve(remote_file, local_file)
    except Exception as e:
        print(remote_file)
        print(local_file)
        print("Error, JPEG_READ_STRUCT cannot be downloaded")
        sys.exit(1)


    # Download JPEG TOOLBOX
    for f in ['jpeg_read.c', 'jpeg_write.c', 'Makefile']:
        remote_file = EXTERNAL_RESOURCES+'octave/jpeg_toolbox/'+f
        local_file = os.path.join(cache_dir, 'jpeg_toolbox/'+f)
        try:
            urllib.request.urlretrieve(remote_file, local_file)
        except:
            print("Error,", remote_file, "cannot be downloaded")
            sys.exit(1)


    subprocess.run(["make"], cwd=os.path.join(cache_dir, 'jpeg_toolbox'))




    
# }}}

# {{{ download_F5()
def download_F5():

    currdir=os.path.dirname(__file__)
    basedir=os.path.abspath(os.path.join(currdir, os.pardir))
    cache_dir = os.path.join(basedir, 'aletheia-cache')

    # Has the F5 already been downloaded and compiled?
    if os.path.isfile(os.path.join(cache_dir, 'F5/Extract.class')):
        return

    print("")
    r = ""
    while r not in ["y", "n"]:
        r = input("Do you agree to download the F5 software from 'aletheia-external-resources'? (y/n): ")
        if r == "n":
            sys.exit(1)
        elif r == "y":
            break

    # Download F5
    remote_file = EXTERNAL_RESOURCES+'steganography-tools/F5.zip'
    local_file = os.path.join(cache_dir, 'F5.zip')
    try:
        urllib.request.urlretrieve(remote_file, local_file)
    except:
        print("Error,", remote_file, "cannot be downloaded")
        sys.exit(1)

    # Unzip
    F5_path = os.path.join(cache_dir, "F5")
    with zipfile.ZipFile(local_file, 'r') as zip_file:
        zip_file.extractall(cache_dir)

    subprocess.run(["make"], cwd=F5_path)

    
# }}}

# {{{ download_sim_code()
def download_sim_code(method):
    """ Download the external code needed by an embedding simulator """

    method = method.replace("-sim", "")
    octave_sims = ["hugo", "wow", "s-uniward", "s-uniward-color", "hill",
                   "hill-color", "j-uniward", "j-uniward-color", "j-mipod",
                   "j-mipod-color", "ebs", "ebs-color", "ued", "ued-color",
                   "nsf5", "nsf5-color"]
    if method.startswith("j-") or method in ["ebs", "ebs-color", "ued",
            "ued-color", "nsf5", "nsf5-color", "wow", "f5"]:
        download_octave_jpeg_toolbox()
    if method in octave_sims:
        download_octave_code(method.upper().replace("-", "_"))
    if method.startswith("j-mipod"):
        download_octave_aux_file("ixlnx3_5.mat")
    if method == "f5":
        download_F5()
# }}}

# {{{ download_e4s()
def download_e4s():

    currdir=os.path.dirname(__file__)
    basedir=os.path.abspath(os.path.join(currdir, os.pardir))
    cache_dir = os.path.join(basedir, 'aletheia-cache', 'octave')

    # Has the e4s already been downloaded?
    if os.path.isfile(os.path.join(cache_dir, 'ensemble_training.m')):
        return

    # Download the license if available
    os.makedirs(cache_dir, exist_ok=True)
    licpath = 'e4s.LICENSE'
    remote_license_file = EXTERNAL_RESOURCES+'octave/code/'+licpath
    local_license_file = os.path.join(cache_dir, licpath)
    try:
        urllib.request.urlretrieve(remote_license_file, local_license_file)
    except Exception as e:
        print("Error, e4s license cannot be downloaded")
        sys.exit(1)

    # Accept license
    print("\nENSEMBLE CLASSIFERS FOR STEGANALYSIS (e4s)\n")
    print("\nTo proceed, kindly confirm your acceptance of the license and your")
    print("agreement to download the code from 'aletheia-external-resources'\n")
    with open(local_license_file, 'r') as f:
        print(f.read())

    r = ""
    while r not in ["y", "n"]:
        r = input("Do you accept the license? (y/n): ")
        if r == "n":
            _license_not_accepted(local_license_file, "The license has not been accepted\n")
        elif r == "y":
            break

    # Download
    for f in ['ensemble_fit.m', 'ensemble_predict.m', 'ensemble_testing.m', 'ensemble_training.m']:
        remote_file = EXTERNAL_RESOURCES+'octave/code/'+f
        local_file = os.path.join(cache_dir, f)
        try:
            urllib.request.urlretrieve(remote_file, local_file)
        except:
            print("Error,", remote_file, "cannot be downloaded")
            sys.exit(1)



    
# }}}


