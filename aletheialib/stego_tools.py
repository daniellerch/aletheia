#!/usr/bin/env python3

"""
Signatures of steganography tools: data that a tool writes in a known place
and format, which proves that the tool was used (not a statistical
estimate).

- OpenStego (RandomLSB, its default algorithm): a header that starts with
  the stamp OPENSTEGO, written in the LSBs of positions chosen by
  java.util.Random. The seed comes from the password, and without a
  password it is a constant, so the header (and the message, when it is
  not encrypted) can be read without knowing anything.
- Steghide: a 24-bit magic number at positions chosen by a generator with
  2^32 seeds, which can all be tried without the password (as stegseek
  does).
- SilentEye (BMP and other lossless images): the length of the message at
  a fixed position and the message spread at fixed positions, without a
  key.
"""

import gzip
import hashlib
import os
import zlib

import numpy as np


# {{{ java.util.Random
class JavaRandom:
    """ java.util.Random (48-bit linear congruential generator) """
    MULT = 0x5DEECE66D
    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.seed = (seed ^ self.MULT) & self.MASK

    def next(self, bits):
        self.seed = (self.seed * self.MULT + 0xB) & self.MASK
        return self.seed >> (48 - bits)

    def next_int(self, n):
        if n & (n - 1) == 0:
            return (n * self.next(31)) >> 31
        while True:
            bits = self.next(31)
            val = bits % n
            if bits - val + (n - 1) < 2**31:
                return val
# }}}

# {{{ OpenStego
OPENSTEGO_STAMP = b"OPENSTEGO"
OPENSTEGO_DEFAULT_SEED = 98234782    # StringUtil.passwordHash() without a password
OPENSTEGO_HEADER = len(OPENSTEGO_STAMP) + 1 + 8 + 8   # stamp, version, fixed part, crypto algorithm

def openstego_seed(password):
    """ Seed of OpenStego for a password (StringUtil.passwordHash) """
    if not password:
        return OPENSTEGO_DEFAULT_SEED
    return int(hashlib.md5(password.encode("utf-8")).hexdigest()[:15], 16)

class _OpenStegoReader:
    """ Bits of RandomLSB in the order OpenStego writes them: x, y, channel
        (0 blue, 1 green, 2 red) and bit, never the same twice """
    def __init__(self, I, seed):
        self.I = I
        self.H, self.W = I.shape[:2]
        self.rand = JavaRandom(seed)
        self.used = set()
        self.bits_used = 1

    def read_byte(self):
        v = 0
        r = self.rand
        for _ in range(8):
            while True:
                x = r.next_int(self.W)
                y = r.next_int(self.H)
                c = r.next_int(3)
                b = r.next_int(self.bits_used)
                key = (x, y, c, b)
                if key not in self.used:
                    break
            self.used.add(key)
            v = (v << 1) | ((int(self.I[y, x, 2 - c]) >> b) & 1)
        return v

    def read(self, n):
        return bytes(self.read_byte() for _ in range(n))

def openstego_check(I, password=None, extract=True):
    """ Data of OpenStego RandomLSB in an RGB image (H x W x 3, uint8).

        Returns None if there is no OpenStego header for that password
        (None: no password), otherwise a dict with 'version', 'length'
        (bytes of the message as stored), 'bits' (LSBs used per channel),
        'name' (file name of the message), 'compressed', 'encrypted',
        'algorithm', and, with extract, 'data' (the message as stored) and
        'message' (uncompressed, or None if it is encrypted or damaged).
    """
    if I.ndim != 3 or I.shape[2] < 3 or I.dtype != np.uint8:
        return None
    reader = _OpenStegoReader(I, openstego_seed(password))
    if reader.read(len(OPENSTEGO_STAMP)) != OPENSTEGO_STAMP:
        return None
    rest = reader.read(OPENSTEGO_HEADER - len(OPENSTEGO_STAMP))
    version = rest[0]
    length = int.from_bytes(rest[1:5], "little")
    bits, name_len, compressed, encrypted = rest[5], rest[6], rest[7] == 1, rest[8] == 1
    algorithm = rest[9:17].rstrip(b"\x00").decode("latin-1")
    H, W = I.shape[:2]
    capacity = W*H*3*max(bits, 1)//8
    if not 1 <= bits <= 8 or length > capacity:
        return None
    r = {"version": version, "length": length, "bits": bits,
         "name": reader.read(name_len).decode("utf-8", "replace"),
         "compressed": compressed, "encrypted": encrypted,
         "algorithm": algorithm if encrypted else ""}
    if extract:
        reader.bits_used = bits
        data = reader.read(length)
        r["data"] = data
        r["message"] = None
        if not encrypted:
            try:
                r["message"] = gzip.decompress(data) if compressed else data
            except (OSError, EOFError, zlib.error):
                pass
    return r

def openstego_decrypt(data, password, algorithm):
    """ Message of OpenStego encrypted with a password (OpenStegoCrypto:
        PBES2 with HMAC-SHA256 and AES-128 or AES-256, or PBE with MD5 and
        DES), or None if it can not be decrypted """
    try:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives import padding
    except ImportError:
        return None
    salt = bytes([0x28, 0x5F, 0x71, 0xC9, 0x1E, 0x35, 0x0A, 0x62])
    n = data[0]
    params, msg = data[1:1+n], data[1+n:]
    try:
        if algorithm.upper() == "DES":
            return None
        size = 32 if algorithm.upper() == "AES256" else 16
        # the IV is the last OCTET STRING of 16 bytes of the DER parameters
        i = params.rfind(b"\x04\x10")
        iv = params[i+2:i+18]
        key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 7, size)
        d = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
        plain = d.update(msg) + d.finalize()
        u = padding.PKCS7(128).unpadder()
        return u.update(plain) + u.finalize()
    except Exception:
        return None
# }}}

# {{{ Steghide
STEGHIDE_MAGIC = 0x73688D           # "shs", 24 bits
STEGHIDE_A = 1367208549              # PseudoRandomSource: value = A*value + C
STEGHIDE_C = 1
STEGHIDE_ALGORITHMS = ["none", "twofish", "rijndael-128", "rijndael-192",
    "rijndael-256", "saferplus", "rc2", "xtea", "serpent", "safer-sk64",
    "safer-sk128", "cast-256", "loki97", "gost", "threeway", "cast-128",
    "blowfish", "des", "tripledes", "enigma", "arcfour", "panama", "wake"]
STEGHIDE_MODES = ["ecb", "cbc", "ofb", "cfb", "nofb", "ncfb", "ctr", "stream"]

def steghide_seed(password):
    """ Seed of Steghide for a passphrase: the four 32-bit words of its MD5
        (little endian) xored """
    h = hashlib.md5(password.encode("utf-8")).digest()
    s = 0
    for i in range(4):
        s ^= int.from_bytes(h[4*i:4*i+4], "little")
    return s

def steghide_samples(path):
    """ The samples of Steghide in its order and their embedded values, or
        None if the format is not supported: (values, samples per vertex,
        modulus). JPEG: the nonzero DCT coefficients of each component, block
        by block, |c| mod 2, 3 per vertex. BMP of 24 bits: the pixels as
        stored, ((R^G)&1)<<1 | ((R^B)&1), 2 per vertex, modulus 4; BMP of 8
        bits: the palette index mod 4, 3 per vertex; of 1 or 4 bits: mod 2, 2
        per vertex. """
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:2] == b"\xFF\xD8":
        import jpeglib
        dct = jpeglib.read_dct(path)
        values = []
        for c in [dct.Y, dct.Cb, dct.Cr][:3 if dct.has_chrominance else 1]:
            # jpeglib: blocks as (rows, columns, 8, 8), natural order
            v = c.reshape(-1).astype(np.int32)
            values.append(v[v != 0])
        v = np.concatenate(values)
        return (np.abs(v) % 2).astype(np.uint8), 3, 2
    if head[:2] == b"BM":
        with open(path, "rb") as f:
            raw = f.read()
        offset = int.from_bytes(raw[10:14], "little")
        hsize = int.from_bytes(raw[14:18], "little")
        if hsize < 40:
            return None
        width = int.from_bytes(raw[18:22], "little", signed=True)
        height = abs(int.from_bytes(raw[22:26], "little", signed=True))
        bitcount = int.from_bytes(raw[28:30], "little")
        compression = int.from_bytes(raw[30:34], "little")
        if compression != 0 or bitcount not in (1, 4, 8, 24):
            return None
        stride = (width*bitcount + 31)//32*4
        rowbytes = (width*bitcount + 7)//8
        data = np.frombuffer(raw[offset:offset+stride*height], np.uint8).reshape(height, stride)[:, :rowbytes]
        if bitcount == 24:
            px = data[:, :width*3].reshape(-1, 3).astype(np.uint8)
            b, g, r = px[:, 0] & 1, px[:, 1] & 1, px[:, 2] & 1
            return (((r ^ g) << 1) | (r ^ b)).astype(np.uint8), 2, 4
        bits = np.unpackbits(data, axis=1)[:, :width*bitcount].reshape(height, width, bitcount)
        idx = (bits * (1 << np.arange(bitcount-1, -1, -1))).sum(axis=2).reshape(-1)
        if bitcount == 8:
            return (idx % 4).astype(np.uint8), 3, 4
        return (idx % 2).astype(np.uint8), 2, 2
    return None

class _SteghideSelector:
    """ Selector of Steghide: a pseudorandom permutation of 0..n-1 computed
        lazily (the sample of each position of the embedded data) """
    def __init__(self, n, seed):
        self.n = n
        self.value = seed & 0xFFFFFFFF
        self.X, self.Y, self.rev = [], [], {}

    def _rand(self, m):
        self.value = (STEGHIDE_A*self.value + STEGHIDE_C) & 0xFFFFFFFF
        return int(float(m) * (self.value / 4294967296.0))

    def _idx(self, v, m):
        i = self.rev.get(v)
        return i if i is not None and i < m else None

    def __getitem__(self, i):
        X, Y = self.X, self.Y
        while len(X) <= i:
            j = len(X)
            X.append(0); Y.append(0)
            k = j + self._rand(self.n - j)
            p = self._idx(k, j)
            if p is not None:
                X[j] = Y[p]; self.rev[Y[p]] = j
                if X[j] > j:
                    Y[j] = j
                if X[p] > j:
                    Y[p] = j
                    l = self._idx(Y[p], j)
                    if l is not None:
                        Y[p] = Y[l]
            else:
                X[j] = k; self.rev[k] = j
                Y[j] = j
            if X[j] > j:
                p = self._idx(Y[j], j)
                if p is not None:
                    Y[j] = Y[p]
        return X[i]

class _SteghideBits:
    """ Embedded bits read with a seed, least significant first """
    def __init__(self, samples, seed):
        self.values, self.spv, self.mod = samples
        self.sel = _SteghideSelector(len(self.values), seed)
        self.nbits = 1 if self.mod == 2 else 2
        self.pos = 0
        self.buf = []

    def read(self, n):
        while len(self.buf) < n:
            if self.pos + self.spv > len(self.values):
                raise EOFError
            ev = 0
            for _ in range(self.spv):
                ev = (ev + int(self.values[self.sel[self.pos]])) % self.mod
                self.pos += 1
            self.buf += [(ev >> b) & 1 for b in range(self.nbits)]
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

def _crc32_msb_table():
    t = []
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if c & 0x80000000 else (c << 1) & 0xFFFFFFFF
        t.append(c)
    return t
_CRC32_MSB = _crc32_msb_table()

def _crc32_msb(data):
    """ CRC-32 without reflection (as bzip2; MHASH_CRC32 of Steghide) """
    c = 0xFFFFFFFF
    for x in data:
        c = ((c << 8) & 0xFFFFFFFF) ^ _CRC32_MSB[(c >> 24) ^ x]
    return c ^ 0xFFFFFFFF

def _bits_value(bits):
    return sum(b << i for i, b in enumerate(bits))

def _bits_bytes(bits):
    n = len(bits)//8
    return bytes(_bits_value(bits[8*i:8*i+8]) for i in range(n))

def steghide_read(samples, seed, extract=True):
    """ Header (and message, if it is not encrypted) of Steghide with a seed,
        or None if the magic or the header do not match """
    r = _SteghideBits(samples, seed)
    try:
        if _bits_value(r.read(24)) != STEGHIDE_MAGIC:
            return None
        version = 0
        while r.read(1)[0]:
            version += 1
            if version > 0:
                return None
        algo = _bits_value(r.read(5))
        mode = _bits_value(r.read(3))
        nplain = _bits_value(r.read(32))
    except EOFError:
        return None
    capacity = len(samples[0])//samples[1]*r.nbits
    if algo >= len(STEGHIDE_ALGORITHMS) or nplain == 0 or nplain > capacity:
        return None
    out = {"seed": seed & 0xFFFFFFFF, "algorithm": STEGHIDE_ALGORITHMS[algo],
           "mode": STEGHIDE_MODES[mode], "bits": nplain, "encrypted": algo != 0}
    if not extract or algo != 0:
        return out
    try:
        plain = r.read(nplain)
    except EOFError:
        return None
    pos = 0
    out["compressed"] = bool(plain[pos]); pos += 1
    if out["compressed"]:
        nunc = _bits_value(plain[pos:pos+32]); pos += 32
        rest = plain[pos:]
        rest = rest[:len(rest)//8*8]
        try:
            data = zlib.decompress(_bits_bytes(rest))
        except zlib.error:
            out["message"] = None
            return out
        plain = [(byte >> b) & 1 for byte in data for b in range(8)][:nunc]
        pos = 0
    checksum = plain[pos]; pos += 1
    crc = None
    if checksum:
        crc = _bits_value(plain[pos:pos+32]); pos += 32
    name = b""
    while pos + 8 <= len(plain):
        c = _bits_value(plain[pos:pos+8]); pos += 8
        if c == 0:
            break
        name += bytes([c])
    message = _bits_bytes(plain[pos:])
    out["name"] = name.decode("latin-1")
    out["message"] = message
    out["crc_ok"] = None if crc is None else _crc32_msb(message) == crc
    return out
# }}}

# {{{ Steghide without the passphrase
STEGHIDE_CHUNK = 1 << 22
STEGHIDE_MAXOUT = 1 << 16
_STEGHIDE_SAMPLES = None
_STEGHIDE_SCAN = None

def steghide_native_lib():
    """ Path of the search of the seeds in C (steghide_scan.c), compiled on
        first use into aletheia-cache, or ~/.cache/aletheia if that can not
        be written. None if it can not be compiled. """
    import hashlib, platform, subprocess, tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "steghide_scan.c")
    if not os.path.isfile(src):
        return None
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    name = f"steghide_scan-{platform.machine()}-{tag}.so"
    dirs = [os.path.normpath(os.path.join(here, os.pardir, "aletheia-cache", "steghide")),
            os.path.join(os.path.expanduser("~"), ".cache", "aletheia")]
    for d in dirs:
        if os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
            os.close(fd)
        except OSError:
            continue
        try:
            r = subprocess.run([os.environ.get("CC", "cc"), "-O3", "-shared", "-fPIC", "-o", tmp, src],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode == 0:
                os.chmod(tmp, 0o755)
                os.replace(tmp, os.path.join(d, name))
                return os.path.join(d, name)
        except OSError:
            pass
        if os.path.exists(tmp):
            os.remove(tmp)
        return None
    return None

def _steghide_init(samples, lib=None):
    global _STEGHIDE_SAMPLES, _STEGHIDE_SCAN
    _STEGHIDE_SAMPLES = samples
    _STEGHIDE_SCAN = None
    if lib:
        import ctypes
        f = ctypes.CDLL(lib).steghide_scan
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                      ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        values = np.ascontiguousarray(samples[0], dtype=np.uint8)
        _STEGHIDE_SCAN = (f, values)

def _steghide_chunk(start):
    """ Seeds of [start, start+STEGHIDE_CHUNK) whose first values give the
        magic and version 0 (the selection without its rare repetitions,
        which steghide_read() then checks exactly) """
    if _STEGHIDE_SCAN is not None:
        f, values = _STEGHIDE_SCAN
        out = np.zeros(STEGHIDE_MAXOUT, np.uint32)
        found = f(values.ctypes.data, len(values), _STEGHIDE_SAMPLES[1], _STEGHIDE_SAMPLES[2],
                  start, STEGHIDE_CHUNK, out.ctypes.data, STEGHIDE_MAXOUT)
        if found <= STEGHIDE_MAXOUT:
            return [int(x) for x in out[:found]]
    return _steghide_chunk_numpy(start)

def _steghide_chunk_numpy(start):
    values, spv, mod = _STEGHIDE_SAMPLES
    n = len(values)
    nbits = 1 if mod == 2 else 2
    expected = [(STEGHIDE_MAGIC >> i) & 1 for i in range(24)] + [0]
    seeds = np.arange(start, start + STEGHIDE_CHUNK, dtype=np.uint64).astype(np.uint32)
    v = seeds.copy()
    A, C = np.uint32(STEGHIDE_A), np.uint32(STEGHIDE_C)
    j = 0
    bit = 0
    with np.errstate(over="ignore"):
        while bit < len(expected) and len(seeds):
            ev = np.zeros(len(seeds), np.uint8)
            for _ in range(spv):
                v = v*A + C
                k = j + (np.float64(n - j) * (v.astype(np.float64) / 4294967296.0)).astype(np.int64)
                ev += values[np.minimum(k, n - 1)]
                j += 1
            ev %= mod
            keep = np.ones(len(seeds), bool)
            for b in range(nbits):
                if bit < len(expected):
                    keep &= ((ev >> b) & 1) == expected[bit]
                    bit += 1
            seeds, v = seeds[keep], v[keep]
    return [int(s) for s in seeds]

def steghide_search(samples, workers=1, progress=None, lib=None):
    """ Seeds of Steghide that give a valid header, trying the 2^32 seeds,
        with the C search of steghide_native_lib() if lib is given, or with
        numpy (much slower). progress(done, total) is called after each part.
        Returns a list of the results of steghide_read() (usually one or
        none). """
    from multiprocessing import Pool
    starts = list(range(0, 1 << 32, STEGHIDE_CHUNK))
    candidates = []
    with Pool(workers, initializer=_steghide_init, initargs=(samples, lib)) as pool:
        for i, c in enumerate(pool.imap_unordered(_steghide_chunk, starts)):
            candidates += c
            if progress:
                progress(i + 1, len(starts))
    found = []
    for s in candidates:
        r = steghide_read(samples, s)
        if r:
            found.append(r)
    return found
# }}}

# {{{ SilentEye
SILENTEYE_EQUI_STEP_MIN = 9
SILENTEYE_FORMATS = {0: "bytes", 2: "UTF-8 text", 3: "Latin-1 text", 4: "ASCII text", 5: "file"}

class _SilentEyeLayout:
    """ Positions of SilentEye in an image (ImageBMP of its source, also used
        for PNG and TIFF): the header with the length (32 bits) at the top,
        the bottom or at 95% of the width and height, and the data inline
        or spread over the image (EQUI) with a step that depends on the
        length. nb bits of each used color (R, G, B order), least
        significant bits of the data first. """
    def __init__(self, W, H, nb, colors, header, dist):
        self.W, self.H, self.nb, self.colors = W, H, nb, colors
        self.header, self.dist = header, dist
        self.ncol = len(colors)
        self.head_n = int(np.ceil(32.0/(self.ncol*nb)))
        hx = hy = 0
        if header == "BOTTOM":
            hx = abs(self.head_n - W) % W
            hy = H - int(np.ceil((hx + self.head_n - 1)/float(W)))
        elif header == "SIGNATURE":
            hx, hy = int(np.floor(W*0.95)), int(np.floor(H*0.95))
        self.head_start = (hx, hy)
        self.head_end = ((hx + self.head_n - 1) % W, hy + (hx + self.head_n - 1)//W)

    def capacity(self):
        return (self.nb*self.ncol*(self.W*self.H - self.head_n))//8

    def in_header(self, x, y):
        (sx, sy), (ex, ey) = self.head_start, self.head_end
        if sy == ey:
            return y == sy and sx <= x <= ex
        return (y == sy and x >= sx) or (y == ey and x <= ex) or sy < y < ey

    def step(self, size):
        step = 1
        if self.dist == "EQUI":
            W, H = self.W, self.H
            avail = W*H - self.head_n
            ndata = int(np.ceil(size*8.0/(self.ncol*self.nb)))
            step = int(np.floor(avail/float(ndata))) if ndata else 0
            if step <= 0:
                step = 1
            elif step >= SILENTEYE_EQUI_STEP_MIN:
                sq = int(np.floor(np.sqrt(step)))
                if W < H:
                    ratio = W/float(H); ratio *= 1/(ratio*2)
                    self.bw = int(np.ceil(sq*ratio)); self.bh = int(np.ceil(self.bw/ratio))
                else:
                    ratio = H/float(W); ratio *= 1/(ratio*2)
                    self.bh = int(np.ceil(sq*ratio)); self.bw = int(np.ceil(self.bh/ratio))
                px, py = self.bw//2, self.bh//2
                self.inner = px if px <= py else py
        return step

    def move(self, x, y, step):
        if step >= SILENTEYE_EQUI_STEP_MIN:
            nx = x + self.bw
            if nx >= self.W:
                y += self.bh
        else:
            nx = x + step
            if nx >= self.W:
                y += nx//self.W
        return nx % self.W, y

def _silenteye_values(I, layout, x, y, n, step=None):
    """ n values read from (x, y): the header (step None, pixel by pixel) or
        the data (moving by step, skipping the header block) """
    W, H = layout.W, layout.H
    vals = []
    mask = (1 << layout.nb) - 1
    c = 0
    while len(vals) < n and x < W and y < H:
        if step is not None and layout.in_header(x, y):
            hx, hy = layout.head_end
            x, y = layout.move(hx, hy, 1)
            continue
        vals.append(int(I[y, x, layout.colors[c]]) & mask)
        c += 1
        if c == layout.ncol:
            c = 0
            if step is None:
                if x == W - 1:
                    y += 1
                x = (x + 1) % W
            elif len(vals) < n:
                x, y = layout.move(x, y, step)
    return vals, x, y

def _silenteye_bytes(vals, nb, nbytes):
    bits = [(v >> b) & 1 for v in vals for b in range(nb)]
    return bytes(sum(bits[8*i+k] << k for k in range(8)) for i in range(min(nbytes, len(bits)//8)))

def _silenteye_read(I, layout, nbytes=None):
    """ (size, data) of a layout, or None if the length does not fit """
    W, H = layout.W, layout.H
    x, y = layout.head_start
    vals, x, y = _silenteye_values(I, layout, x, y, int(np.ceil(32.0/layout.nb)))
    size = int.from_bytes(_silenteye_bytes(vals, layout.nb, 4), "little")
    if size == 0 or size > layout.capacity():
        return None
    if layout.header != "TOP":
        x, y = 0, 0
    step = layout.step(size)
    if step >= SILENTEYE_EQUI_STEP_MIN:
        x = y = layout.inner
    n = size if nbytes is None else min(size, nbytes)
    vals, _, _ = _silenteye_values(I, layout, x, y, int(np.ceil(n*8.0/layout.nb)), step)
    return size, _silenteye_bytes(vals, layout.nb, n)

def _qcompressed(data):
    """ Data of Qt's qCompress (4 bytes of length, big endian, and a zlib
        stream), or None """
    if len(data) < 6 or data[4] != 0x78 or (data[4]*256 + data[5]) % 31:
        return None
    try:
        out = zlib.decompress(data[4:])
    except zlib.error:
        return None
    return out if len(out) == int.from_bytes(data[:4], "big") else None

def _silenteye_message(raw):
    """ (format, name, message) of the bytes of SilentEye before compression
        (a format digit, the file name and '<' for a file) """
    if not raw or raw[0] - 48 not in SILENTEYE_FORMATS:
        return None
    kind = SILENTEYE_FORMATS[raw[0] - 48]
    body, name = raw[1:], ""
    if kind == "file":
        i = body.find(b"<")
        if i < 0:
            return None
        name, body = body[:i].decode("utf-8", "replace"), body[i+1:]
    return kind, name, body

def silenteye_check(I):
    """ Data of SilentEye in an RGB image (H x W x 3, uint8), trying every
        position of the header, number of bits (1 to 6), distribution and
        set of colors. A result needs data that SilentEye writes: a
        message compressed by Qt (also an encrypted one, which SilentEye
        compresses after the encryption), or a text with its format digit.

        Returns None or a dict with 'header', 'distribution', 'bits',
        'colors', 'size', 'compressed', 'encrypted', 'format', 'name' and
        'message' (None if it is encrypted). """
    if I.ndim != 3 or I.shape[2] < 3 or I.dtype != np.uint8:
        return None
    H, W = I.shape[:2]
    color_sets = [(0, 1, 2), (0, 1), (0, 2), (1, 2), (0,), (1,), (2,)]
    for header in ("SIGNATURE", "TOP", "BOTTOM"):
        for dist in ("EQUI", "INLINE"):
            for nb in (3, 2, 1, 4, 5, 6):
                for colors in color_sets:
                    layout = _SilentEyeLayout(W, H, nb, colors, header, dist)
                    if header == "SIGNATURE" and (W - layout.head_start[0]) + (H - layout.head_start[1])*W < layout.head_n:
                        continue
                    first = _silenteye_read(I, layout, 6)
                    if first is None:
                        continue
                    size, head = first
                    plausible = (len(head) >= 6 and head[4] == 0x78) or \
                                (len(head) >= 1 and head[0] - 48 in SILENTEYE_FORMATS)
                    if not plausible:
                        continue
                    size, data = _silenteye_read(I, layout)
                    r = {"header": header, "distribution": dist, "bits": nb,
                         "colors": "".join("RGB"[c] for c in colors), "size": size}
                    raw = _qcompressed(data)
                    if raw is not None:
                        m = _silenteye_message(raw)
                        if m:
                            return {**r, "compressed": True, "encrypted": False,
                                    "format": m[0], "name": m[1], "message": m[2]}
                        return {**r, "compressed": True, "encrypted": True,
                                "format": "", "name": "", "message": None}
                    m = _silenteye_message(data)
                    if m and m[0] != "bytes" and _is_text(m[2]):
                        return {**r, "compressed": False, "encrypted": False,
                                "format": m[0], "name": m[1], "message": m[2]}
    return None

def _is_text(b):
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if len(s) < 4 or len(set(s)) < 4 or max(s.count(ch) for ch in set(s)) > 0.4*len(s):
        return False
    return sum(ch.isprintable() or ch in "\n\r\t" for ch in s) >= 0.95*len(s)
# }}}

# {{{ summaries
def _size(n):
    return f"{n} bytes"

def openstego_summary(r):
    name = f"'{r['name']}', " if r["name"] else ""
    if r["encrypted"]:
        how = f"encrypted ({r['algorithm']})"
    elif r.get("message") is not None:
        how = f"{_size(len(r['message']))}" + (", compressed" if r["compressed"] else "")
    else:
        how = _size(r["length"])
    return f"OpenStego (RandomLSB) header, message {name}{how}"

def silenteye_summary(r):
    bits = "1 bit" if r["bits"] == 1 else f"{r['bits']} bits"
    where = f"header {r['header'].lower()}, {r['distribution'].lower()}, {bits} of {r['colors']}"
    if r["encrypted"]:
        return f"SilentEye data, {_size(r['size'])}, encrypted ({where})"
    name = f"'{r['name']}', " if r["name"] else ""
    return f"SilentEye data, {r['format']}, {name}{_size(len(r['message']))} ({where})"

def steghide_summary(r):
    if r["encrypted"]:
        return (f"Steghide data, {r['bits']//8} bytes, encrypted with "
                f"{r['algorithm']} ({r['mode']}); the passphrase is needed to read it")
    if r.get("message") is None:
        return f"Steghide data, {r['bits']//8} bytes, not encrypted, but it can not be read"
    name = f"'{r['name']}', " if r.get("name") else ""
    crc = {True: ", checksum OK", False: ", wrong checksum", None: ""}[r.get("crc_ok")]
    return (f"Steghide data, message {name}{_size(len(r['message']))}, not encrypted"
            f"{', compressed' if r.get('compressed') else ''}{crc}")
# }}}
