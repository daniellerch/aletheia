#!/usr/bin/python

import os
import sys
import shutil
import magic
import ntpath
import tempfile

from aletheialib import stegosim, utils

import numpy as np
import scipy.stats
from scipy import ndimage
from cmath import sqrt
from imageio import imread, imsave

from PIL import Image, JpegImagePlugin
from PIL.ExifTags import TAGS, GPSTAGS, IFD

from aletheialib.jpeg import JPEG

from numpy.lib.stride_tricks import sliding_window_view


def _as_native_int_tuples(items):
    return [tuple(int(v) for v in item) for item in items]


def _print_list(items, line_size):
    for i in range(0, len(items), line_size):
        print(items[i:i+line_size])



# -- EXIF --

# {{{ exif()
def _exif_value(tag, data, endian="<"):
    if not isinstance(data, bytes):
        return data
    if isinstance(tag, str) and tag.startswith("XP"):
        # XPComment, XPAuthor...: UTF-16
        return data.decode("utf-16-le", errors="replace").rstrip("\x00")
    if tag == "UserComment" and len(data) >= 8:
        # 8-byte charset prefix
        text = data[8:]
        if not data[:8].startswith(b"UNICODE"):
            enc = "latin-1"
        elif text[:2] in (b"\xff\xfe", b"\xfe\xff"):
            enc = "utf-16"
        else:
            # without BOM, the byte order of the Exif data
            enc = "utf-16-le" if endian == "<" else "utf-16-be"
        return text.decode(enc, errors="replace").rstrip("\x00")
    try:
        return data.decode()
    except UnicodeDecodeError:
        h = data[:32].hex()
        return h + ("..." if len(data) > 32 else "") + f" ({len(data)} bytes)"

def exif(filename):
    image = Image.open(filename)
    exifdata = image.getexif()
    endian = getattr(exifdata, "endian", None) or "<"
    for tag_id, data in exifdata.items():
        if tag_id in (IFD.Exif, IFD.GPSInfo):
            # offsets of the sub-IFDs, shown below
            continue
        tag = TAGS.get(tag_id, tag_id)
        print(f"{tag:25}: {_exif_value(tag, data, endian)}")
    for ifd_id, names in ((IFD.Exif, TAGS), (IFD.GPSInfo, GPSTAGS)):
        for tag_id, data in exifdata.get_ifd(ifd_id).items():
            tag = names.get(tag_id, tag_id)
            print(f"{tag:25}: {_exif_value(tag, data, endian)}")


# }}}$


# -- SAMPLE PAIR ATTACK --

# {{{ spa()
"""
    Sample Pair Analysis attack. 
    Return alpha, the payload
"""
def spa(filename, channel=0): 
    return spa_image(imread(filename), channel)

def spa_image(image, channel=0):
    if image.ndim == 3:
        I = image[:,:,channel or 0]
    else:
        I = image

    r = I[:-1,:]
    s = I[1:,:]

    # we only care about the lsb of the next pixel
    lsb_is_zero = np.equal(np.bitwise_and(s, 1), 0)
    lsb_non_zero = np.bitwise_and(s, 1)
    msb = np.bitwise_and(I, 0xFE)

    r_less_than_s = np.less(r, s)
    r_greater_than_s = np.greater(r, s)

    x = np.sum(np.logical_or(np.logical_and(lsb_is_zero, r_less_than_s),
                             np.logical_and(lsb_non_zero, r_greater_than_s)).astype(int))

    y = np.sum(np.logical_or(np.logical_and(lsb_is_zero, r_greater_than_s),
                             np.logical_and(lsb_non_zero, r_less_than_s)).astype(int))

    k = np.sum(np.equal(msb[:-1,:], msb[1:,:]).astype(int))

    a=2*k
    b=2*(2*x-r.size)
    c=y-x

    # Without pairs whose MSBs are equal (k=0) the equation is linear
    if k==0:
        if b==0:
            print("WARNING: SPA can not estimate the payload of this image")
            return 0.0
        return 2*(-c/b)

    bp=(-b+sqrt(b**2-4*a*c))/(2*a)
    bm=(-b-sqrt(b**2-4*a*c))/(2*a)

    beta=min(bp.real, bm.real) # embedding rate
    alpha = 2*beta # payload
    return alpha
# }}}


# -- WS --

# {{{ ws_image()
def _local_variance(X):
    """ Variance of each 3x3 window (E[X^2] - E[X]^2), for the inner pixels """
    s = ndimage.uniform_filter(X, 3)
    s2 = ndimage.uniform_filter(X*X, 3)
    return (s2 - s*s)[1:-1, 1:-1]

def ws_image(X):
    """ Weighted Stego-image payload estimate (2*beta) of one channel, with the
        moderated weights of Ker & Böhme (Revisiting Weighted Stego-Image
        Steganalysis, SPIE 2008).

        Pixels whose 3x3 neighbourhood contains a value of the pairs 0-1 or
        254-255 are left out: in saturated areas the cover prediction is
        biased and the estimate of clean images can reach 0.4. The pairs,
        and not 0 and 255, keep the same pixels with and without embedding.
    """
    S = np.asarray(X, dtype=float)
    if S.shape[0] < 3 or S.shape[1] < 3:
        return 0.0
    Sbar = S + 1 - 2*np.mod(S, 2)
    w = 1/(5 + _local_variance(S))
    saturated = (ndimage.maximum_filter(S, 3) >= 254) | (ndimage.minimum_filter(S, 3) <= 1)
    keep = ~saturated[1:-1, 1:-1]
    if keep.mean() < 0.05:
        return 0.0
    w = w*keep
    w = w/w.sum()
    C = S[1:-1, 1:-1]
    X_hat = 0.25*(-S[:-2, :-2] - S[2:, :-2] - S[2:, 2:] - S[:-2, 2:]
                  + 2*(S[1:-1, :-2] + S[1:-1, 2:] + S[:-2, 1:-1] + S[2:, 1:-1]))
    return float(2*np.sum(w*(C - X_hat)*(C - Sbar[1:-1, 1:-1])))
# }}}

# {{{ lsbr_decision()
# Verdict of LSB replacement (README-ATTACKS.md): the WS payload estimates,
# confirmed by the AUMP statistic, which rejects most of the false positives
# of WS and so allows lower WS thresholds. With one channel, WS from
# LSBR_THRESHOLD and AUMP from LSBR_AUMP_GRAY, or WS alone from
# LSBR_GRAY_WS_ALONE (large messages). With three, WS in all of them
# from LSBR_ALL_THRESHOLD (tools usually spread the message over R, G and B)
# or in one from LSBR_ONE_THRESHOLD (a message in a single channel), and AUMP
# from LSBR_AUMP_COLOR in some channel. Chosen for at most 1.5% of false
# positives on each set of 1000 covers (BOSSbase, BOWS2, ALASKA2, DIV2K,
# CLIC). A clearly negative WS estimate means that the image does not fit the
# model of the attack, so there is no verdict. An AUMP statistic that cannot
# be computed (NaN, all the blocks saturated) counts as 0.
LSBR_THRESHOLD = 0.035
LSBR_AUMP_GRAY = 1.5
LSBR_GRAY_WS_ALONE = 0.08
LSBR_ALL_THRESHOLD = 0.02
LSBR_ONE_THRESHOLD = 0.3
LSBR_AUMP_COLOR = 0
LSBR_NEGATIVE = -0.1

def lsbr_estimates(I):
    """ WS payload estimates and AUMP statistics of each channel of a gray
        (HxW) or color (HxWx3) image """
    I = np.asarray(I)
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    payloads = [ws_image(X) for X in planes]
    aump_stats = [aump_image(X)[0] for X in planes]
    return payloads, aump_stats

def lsbr_decision(payloads, aump_stats):
    """ 'stego', 'cover' or 'unreliable' for the WS estimates and AUMP
        statistics of one channel (grayscale) or of the three color channels """
    payloads = list(payloads)
    aump = max(0.0 if np.isnan(a) else a for a in aump_stats)
    if min(payloads) <= LSBR_NEGATIVE:
        return "unreliable"
    if len(payloads) == 1:
        found = ((payloads[0] >= LSBR_THRESHOLD and aump >= LSBR_AUMP_GRAY)
                 or payloads[0] >= LSBR_GRAY_WS_ALONE)
    else:
        found = ((min(payloads) >= LSBR_ALL_THRESHOLD or max(payloads) >= LSBR_ONE_THRESHOLD)
                 and aump >= LSBR_AUMP_COLOR)
    return "stego" if found else "cover"
# }}}


# -- AUMP --

# {{{ aump_image()
# Threshold on the AUMP statistic, measured on uncompressed covers (ALASKA2,
# BOSSbase, lena: 14 images and 56 crops of 256x256): no false positives, and
# detection of LSB replacement from a payload of about 0.05-0.10. The
# statistic is not N(0,1) on real covers, so it is not used as a p-value.
AUMP_THRESHOLD = 3

def aump_image(X, m=16, d=5):
    """ AUMP detector for LSB replacement in one channel (L. Fillatre,
        Adaptive Steganalysis of Least Significant Bit Replacement in
        Grayscale Natural Images, IEEE TSP 2011). Port of the public domain
        AUMP.m, with two changes: only the columns that fit in blocks of m
        pixels are used, and blocks with saturated pixels (0 or 255) are
        skipped, since the polynomial model does not hold where the image is
        clipped. If all the blocks are skipped it returns NaN.

        Returns (statistic, payload). The statistic is the detector output.
        The payload is the same weighted sum normalized by the weights, as in
        WS, corrected for the leverage of the local fit (the fit includes the
        pixel, so it keeps only 1-h of its change). It tends to underestimate
        by 10-15 % (weights are computed on the stego image) """
    X = np.asarray(X, dtype='float64')
    X = X[:, :X.shape[1]//m*m]
    q = d+1
    x1 = np.arange(1, m+1)/m
    H = np.stack([x1**i for i in range(q)], axis=1)
    P = H @ np.linalg.pinv(H)
    leverage = np.diag(P)
    # Blocks of m consecutive pixels of a row, as columns
    Y = X.reshape(-1, m).T
    if Y.shape[1] == 0:
        raise ValueError("image too small for AUMP")
    Ypred = P @ Y
    sig2 = np.maximum(np.sum((Y-Ypred)**2, axis=0)/(m-q), 1.0)

    keep = ~np.any((Y == 0) | (Y == 255), axis=0)
    if not np.any(keep):
        return float("nan"), float("nan")   # nothing to analyze
    Y, Ypred, sig2 = Y[:, keep], Ypred[:, keep], sig2[keep]

    Kn = Y.shape[1]
    Ybar = Y+1-2*np.mod(Y, 2)
    terms = (Y-Ybar)*(Y-Ypred)/sig2

    s_n2 = Kn/np.sum(1/sig2)
    statistic = np.sqrt(s_n2/(Kn*(m-q)))*np.sum(terms)
    payload = 2*np.sum(terms)/(np.sum(1-leverage)*np.sum(1/sig2))
    return float(statistic), float(payload)
# }}}


# -- RS ATTACK --

# {{{ solve()
def solve(a, b, c):
    sq = np.sqrt(b**2 - 4*a*c)
    return ( -b + sq ) / ( 2*a ), ( -b - sq ) / ( 2*a )
# }}}

# {{{ window_smoothness()
def window_smoothness(windows):
    """ RS smoothness (sum of absolute horizontal and vertical first
        differences) of each window, over the trailing two axes. """
    horizontal = np.abs(windows[..., :, :-1] - windows[..., :, 1:]).sum(axis=(-2, -1))
    vertical = np.abs(windows[..., :-1, :] - windows[..., 1:, :]).sum(axis=(-2, -1))
    return horizontal + vertical
# }}}

# {{{ difference()
def difference(I, mask, rows_per_chunk=256):
    """ R-S over the overlapping windows of I with top-left corners in
        range(m-x) x range(n-y). Rows are processed in chunks to bound
        the memory used by the window stack. """
    cmask = -mask
    cmask[mask > 0] = 0
    abs_mask = np.abs(mask)
    x, y = abs_mask.shape
    m, n = I.shape

    windows = sliding_window_view(I, (x, y))[:m-x, :n-y]
    R = S = 0
    for start in range(0, windows.shape[0], rows_per_chunk):
        w = windows[start:start+rows_per_chunk]
        flipped = ((w + cmask) ^ abs_mask) - cmask
        sign = np.sign(window_smoothness(flipped) - window_smoothness(w))
        R += np.count_nonzero(sign == 1)
        S += np.count_nonzero(sign == -1)

    N = windows.shape[0] * windows.shape[1]
    return float(R)/N - float(S)/N
# }}}

# {{{ rs()
def rs(filename, channel=0):
    return rs_image(np.asarray(imread(filename)), channel)

def rs_image(image, channel=0):
    if image.ndim == 3:
        I = image[:,:,channel or 0]
    else:
        I = image
    I = I.astype(int)

    mask = np.array( [[0, 0, 0], [0, 1, 0], [0, 0, 0]] )
    d0 = difference(I, mask)
    d1 = difference(I^1, mask)

    mask = -mask
    n_d0 = difference(I, mask)
    n_d1 = difference(I^1, mask)

    p0, p1 = solve(2*(d1+d0), (n_d0-n_d1-d1-3*d0), (d0-n_d0))
    if np.abs(p0) < np.abs(p1):
        z = p0
    else:
        z = p1

    return z / (z-0.5)
# }}}

# -- CALIBRATION --

# {{{ calibration()
def H_i(dct, k, l, i):
    dct_kl = dct[k::8,l::8].flatten()
    return sum(np.abs(dct_kl) == i)

def H_i_all(dct, i):
    dct_kl = dct.flatten()
    return sum(np.abs(dct_kl) == i)


def beta_kl(dct_0, dct_b, k, l):
    h00 = H_i(dct_0, k, l, 0)
    h01 = H_i(dct_0, k, l, 1)
    h02 = H_i(dct_0, k, l, 2)
    hb0 = H_i(dct_b, k, l, 0)
    hb1 = H_i(dct_b, k, l, 1)
    return (h01*(hb0-h00) + (hb1-h01)*(h02-h01)) / (h01**2 + (h02-h01)**2)


def _calibration_chop(src_path, dst_path):
    """ Calibration reference image (Fridrich et al., Breaking F5): crop 4
        pixels from the top and left and re-encode with the same
        quantization tables and chroma subsampling as the source, so both
        images are comparable in the DCT domain. """
    src = Image.open(src_path)
    cropped = src.crop((4, 4, src.size[0], src.size[1]))
    options = {"qtables": src.quantization}
    # get_sampling() returns -1 for single-channel and CMYK JPEGs, where
    # chroma subsampling does not apply.
    subsampling = JpegImagePlugin.get_sampling(src)
    if subsampling != -1:
        options["subsampling"] = subsampling
    cropped.save(dst_path, "JPEG", **options)


def calibration_f5(path):
    """ it uses jpeg_toolbox """
    import jpeg_toolbox as jt

    tmpdir = tempfile.mkdtemp()
    predfile = os.path.join(tmpdir, 'img.jpg')
    _calibration_chop(path, predfile)
    im_jpeg = jt.load(path)
    impred_jpeg = jt.load(predfile)
    shutil.rmtree(tmpdir)

    beta_list = []
    for i in range(im_jpeg["jpeg_components"]):
        dct_b = im_jpeg["coef_arrays"][i]
        dct_0 = impred_jpeg["coef_arrays"][i]
        b01 = beta_kl(dct_0, dct_b, 0, 1)   
        b10 = beta_kl(dct_0, dct_b, 1, 0)   
        b11 = beta_kl(dct_0, dct_b, 1, 1)
        beta = (b01+b10+b11)/3
        alpha = beta*2 # payload
        if alpha > 0.05:
            print("Hidden data found in channel "+str(i)+":", round(alpha,3))
        else:
            print("No hidden data found in channel "+str(i))



def calibration_chisquare_mode(path):
    """ it uses jpeg_toolbox """
    import jpeg_toolbox as jt

    tmpdir = tempfile.mkdtemp()
    predfile = os.path.join(tmpdir, 'img.jpg')
    _calibration_chop(path, predfile)
    im_jpeg = jt.load(path)
    impred_jpeg = jt.load(predfile)
    shutil.rmtree(tmpdir)

    beta_list = []
    for i in range(im_jpeg["jpeg_components"]):
        dct = im_jpeg["coef_arrays"][i]
        dct_estim = impred_jpeg["coef_arrays"][i]
        
        p_list = []
        for k in range(4):
            for l in range(4):
                if (k, l) == (0, 0):
                    continue

                f_exp, f_obs = [], []
                for j in range(5):
                    h  = H_i(dct, k, l, j)
                    h_estim = H_i(dct_estim, k, l, j)
                    if h<5 or h_estim<5:
                        break
                    f_exp.append(h_estim)
                    f_obs.append(h)
                #print(f_exp, f_obs)

                if len(f_obs) < 2:
                    continue
                # chisquare needs both histograms with the same total
                f_exp = np.array(f_exp, dtype=float)
                f_exp *= sum(f_obs)/f_exp.sum()
                chi, p = scipy.stats.chisquare(f_obs, f_exp)
                p_list.append(p)

        p = np.mean(p_list)
        if p < 0.05:
            print("Hidden data found in channel "+str(i)+". p-value:", np.round(p, 6))
        else:
            print("No hidden data found in channel "+str(i))




# Calibration estimates beta from the luminance only: the chroma histograms
# are too small and noisy (beta up to 0.20 on clean covers). Threshold measured
# on ALASKA2 covers and F5 images: no false positives on the covers, detection
# from about 0.2 bits per nonzero AC coefficient.
CALIBRATION_F5_THRESHOLD = 0.10

# Low-frequency modes used to estimate beta and to choose the first
# compression, and histogram bins (|coefficient| 0..8) compared
_CALIBRATION_MODES = [(0, 1), (1, 0), (1, 1)]
_CALIBRATION_BINS = 8
# Double compression is chosen only if it reduces the fit error below this
# fraction of the error of a single compression
_DOUBLE_COMPRESSION_ERROR_RATIO = 0.8

def _calibration_hist(dct, k, l):
    a = np.abs(dct[k::8, l::8]).ravel().astype(int)
    a = np.minimum(a, _CALIBRATION_BINS+1)
    return np.bincount(a, minlength=_CALIBRATION_BINS+2).astype(float)

def _calibration_fit(dct_b, dct_0):
    """ beta and the error of the F5 model (h0 + beta*h1, then
        (1-beta)*hj + beta*h(j+1)) explaining the histograms of the image
        from those of the reference """
    beta = np.mean([beta_kl(dct_0, dct_b, k, l) for k, l in _CALIBRATION_MODES])
    J = _CALIBRATION_BINS
    error = 0.0
    for k, l in _CALIBRATION_MODES:
        H = _calibration_hist(dct_b, k, l)
        h = _calibration_hist(dct_0, k, l)
        model = (1-beta)*h[:J+1] + beta*h[1:J+2]
        model[0] = h[0] + beta*h[1]
        error += np.sum((H[:J+1]-model)**2)
    return beta, error

def _calibration_references(src_path, tmpdir, qualities):
    """ Calibration references: the image cropped by 4 pixels and compressed
        with its own tables and subsampling ("none"), and, for each candidate
        first quality q, compressed with q and then with its own tables, which
        reproduces a double compression """
    src = Image.open(src_path)
    options = {"qtables": src.quantization}
    subsampling = JpegImagePlugin.get_sampling(src)
    first = {}
    if subsampling != -1:
        options["subsampling"] = subsampling
        first["subsampling"] = subsampling
    cropped = src.crop((4, 4, src.size[0], src.size[1]))
    refs = [(None, os.path.join(tmpdir, "none.jpg"))]
    cropped.save(refs[0][1], "JPEG", **options)
    for q in qualities:
        p1 = os.path.join(tmpdir, "q%d_first.jpg" % q)
        cropped.save(p1, "JPEG", quality=q, **first)
        p2 = os.path.join(tmpdir, "q%d.jpg" % q)
        Image.open(p1).save(p2, "JPEG", **options)
        refs.append((q, p2))
    return refs

def calibration_f5_estimate(filename, qualities=range(50, 101)):
    """ F5 calibration attack (Fridrich, Goljan, Hogea, Breaking F5) with the
        double compression correction of the same paper.

        Returns (beta, first_quality): beta is the estimated fraction of
        nonzero AC luminance coefficients modified by F5 (not the payload),
        and first_quality the estimated quality of a previous compression, or
        None. F5 always recompresses, so a stego image made from a JPEG is
        double compressed; without the correction the calibrated reference
        does not reproduce it and beta is high even without a message.

        Each candidate first compression (standard tables of quality 50-100,
        or none) gives a reference and a beta; the candidate whose reference
        best explains the histograms of the image is chosen, if it is clearly
        better than a single compression. On ALASKA2 covers
        recompressed by F5 the first quality is found within 2 (Q75 → 73-75,
        Q90 → 90-91), and the median beta without message drops from 0.15 to
        0.00 (Q75) and from 0.07 to 0.02 (Q90) """
    from aletheialib.octave_interface import _jpeg_luma_many
    tmpdir = tempfile.mkdtemp()
    try:
        refs = _calibration_references(filename, tmpdir, qualities)
        Y = _jpeg_luma_many([filename] + [p for _, p in refs])
    finally:
        shutil.rmtree(tmpdir)
    dct_b = Y[0]
    fits = [(q,) + _calibration_fit(dct_b, dct_0) for (q, _), dct_0 in zip(refs, Y[1:])]
    single = fits[0]
    # A first quality close to the current one is the same as a single
    # compression, and a double compression is only accepted when it explains
    # the histograms clearly better: otherwise single-compressed images get a
    # noisier beta (on F5 images made from bitmaps, detection at 0.2 bits per
    # coefficient dropped from 83 % to 67 %)
    quality = utils.jpeg_quality(filename, default=None)
    double = [f for f in fits[1:]
              if quality is None or abs(f[0]-quality) > 2]
    if double:
        best = min(double, key=lambda f: f[2])
        if best[2] < _DOUBLE_COMPRESSION_ERROR_RATIO*single[2]:
            return float(best[1]), best[0]
    return float(single[1]), None

# {{{ double_compression()
# Double quantization leaves bumps and gaps in the histograms of the DCT
# coefficients (Lukáš & Fridrich, DFRWS 2003; Popescu & Farid, IH 2004): with a
# single compression the histogram of |c| of a low-frequency mode decreases
# smoothly, with two different quantization steps it goes up and down. The
# statistic is the sum of the increases of that histogram (|c| = 1..15)
# divided by its total, the largest over 8 low-frequency modes. It detects a
# second compression with similar or higher quality than the first; the same
# quality and a much lower quality leave no trace in the histograms.
DOUBLE_COMPRESSION_THRESHOLD = 0.09
_DOUBLE_COMPRESSION_MODES = [(0,1), (1,0), (1,1), (0,2), (2,0), (1,2), (2,1), (2,2)]
_DOUBLE_COMPRESSION_BINS = 15

def double_compression_statistic(dct):
    """ Histogram irregularity of the luminance DCT coefficients (see above) """
    R = _DOUBLE_COMPRESSION_BINS
    best = 0.0
    for k, l in _DOUBLE_COMPRESSION_MODES:
        v = np.abs(dct[k::8, l::8].ravel()).astype(np.int64)
        h = np.bincount(np.minimum(v, R+1), minlength=R+2)[1:R+1].astype(float)
        if h.sum() < 200:
            continue
        best = max(best, np.maximum(0, np.diff(h)).sum()/h.sum())
    return float(best)

def double_compression(filename, threshold=DOUBLE_COMPRESSION_THRESHOLD):
    """ (detected, statistic, first_quality). The first quality is estimated
        only when double compression is detected, with the reference of the
        calibration attack that best explains the histograms """
    statistic = double_compression_statistic(JPEG(filename).coeffs(0))
    if statistic <= threshold:
        return False, statistic, None
    return True, statistic, _first_quality_estimate(filename)

def _first_quality_estimate(filename, qualities=range(50, 101)):
    from aletheialib.octave_interface import _jpeg_luma_many
    tmpdir = tempfile.mkdtemp()
    try:
        refs = _calibration_references(filename, tmpdir, qualities)[1:]
        Y = _jpeg_luma_many([filename] + [p for _, p in refs])
    finally:
        shutil.rmtree(tmpdir)
    errors = [(_calibration_fit(Y[0], dct_0)[1], q) for (q, _), dct_0 in zip(refs, Y[1:])]
    return min(errors)[1]
# }}}

def calibration_f5_beta(filename):
    """ Estimated beta, see calibration_f5_estimate() """
    return calibration_f5_estimate(filename)[0]

def calibration_f5_octave_jpeg(filename, return_result=False,
                               threshold=CALIBRATION_F5_THRESHOLD):
    """ It uses JPEG from octave """
    beta, first_quality = calibration_f5_estimate(filename)
    if return_result:
        return beta
    if first_quality is not None:
        print("Double compression detected. Estimated first quality:",
              first_quality)
    if beta > threshold:
        print("Hidden data found. Modified nonzero AC coefficients (beta):",
              round(beta,3))
    else:
        print("No hidden data found. beta:", round(beta,3))

# }}}


# -- NAIVE ATTACKS

# {{{ _filter_channels()
def _filter_channels(I, kernel):
    """ Apply a 2D kernel to each color channel, in float. The alpha channel
        is kept as is """
    I = I.astype('float64')
    if I.ndim == 2:
        return ndimage.convolve(I, kernel)
    n_color = {2: 1, 4: 3}.get(I.shape[2], I.shape[2])
    If = I.copy()
    for c in range(n_color):
        If[:,:,c] = ndimage.convolve(I[:,:,c], kernel)
    return If
# }}}

# {{{ high_pass_filter()
def high_pass_filter(input_image, output_image): 

    I = imread(input_image)
    kernel = np.array([[-1, -1, -1],
                       [-1,  8, -1],
                       [-1, -1, -1]])
    If = _filter_channels(I, kernel)
    # The residual can be negative: save its magnitude
    If = np.clip(np.abs(If), 0, 255)
    imsave(output_image, If.astype('uint8'))
# }}}

# {{{ low_pass_filter()
def low_pass_filter(input_image, output_image): 

    I = imread(input_image)
    kernel = np.ones((3, 3))/9
    If = _filter_channels(I, kernel)
    If = np.clip(np.round(If), 0, 255)
    imsave(output_image, If.astype('uint8'))
# }}}

# {{{ imgdiff()
def imgdiff(image1, image2): 

    I1 = imread(image1).astype('int16')
    I2 = imread(image2).astype('int16')
    np.set_printoptions(threshold=sys.maxsize)

    if len(I1.shape) != len(I2.shape):
        print("Error, both images must have the same dimensionality")
        sys.exit(1)

    if len(I1.shape) == 2:
        D = I1 - I2
        print(D)
    
    elif len(I1.shape) == 3:
        D1 = I1[:,:,0] - I2[:,:,0]
        D2 = I1[:,:,1] - I2[:,:,1]
        D3 = I1[:,:,2] - I2[:,:,2]
        print("Channel 1:")
        print(D1)
        print("Channel 2:")
        print(D2)
        print("Channel 3:")
        print(D3)
    else:
        print("Error, too many dimensions:", I1.shape)



# }}}

# {{{ imgdiff_pixels()
def imgdiff_pixels(image1, image2): 

    I1 = imread(image1).astype('int16')
    I2 = imread(image2).astype('int16')
    np.set_printoptions(threshold=sys.maxsize)

    if len(I1.shape) != len(I2.shape):
        print("Error, both images must have the same dimensionality")
        sys.exit(1)

    if len(I1.shape) == 2:
        D = I1 - I2
        pairs = list(zip(I1.ravel(), D.ravel()))
        print(np.array(pairs, dtype=('i4,i4')).reshape(I1.shape))


    elif len(I1.shape) == 3:
        D1 = I1[:,:,0] - I2[:,:,0]
        D2 = I1[:,:,1] - I2[:,:,1]
        D3 = I1[:,:,2] - I2[:,:,2]
        print("Channel 1:")
        pairs = list(zip(I1[:,:,0].ravel(), D1.ravel()))
        pairs_diff = [p for p in pairs if p[1]!=0]
        #print(np.array(pairs, dtype=('i4,i4')).reshape(I1[:,:,0].shape))
        print(pairs_diff)
        print("Channel 2:")
        pairs = list(zip(I1[:,:,1].ravel(), D2.ravel()))
        pairs_diff = [p for p in pairs if p[1]!=0]
        #print(np.array(pairs, dtype=('i4,i4')).reshape(I1[:,:,1].shape))
        print(pairs_diff)
        print("Channel 3:")
        pairs = list(zip(I1[:,:,2].ravel(), D3.ravel()))
        pairs_diff = [p for p in pairs if p[1]!=0]
        #print(np.array(pairs, dtype=('i4,i4')).reshape(I1[:,:,2].shape))
        print(pairs_diff)
    else:
        print("Error, too many dimensions:", I1.shape)



# }}}

# {{{ print_diffs()
def print_diffs(cover, stego): 

    C = imread(cover).astype('int16')
    S = imread(stego).astype('int16')
    np.set_printoptions(threshold=sys.maxsize)

    if len(C.shape) != len(S.shape):
        print("Error, both images must have the same dimensionality")
        sys.exit(1)

    if len(C.shape) == 2:
        D = S - C
        pairs = list(zip(C.ravel(), S.ravel(), D.ravel()))
        pairs_diff = _as_native_int_tuples(p for p in pairs if p[2]!=0)
        _print_list(pairs_diff, 5)


    elif len(C.shape) == 3:
        D1 = S[:,:,0] - C[:,:,0]
        D2 = S[:,:,1] - C[:,:,1]
        D3 = S[:,:,2] - C[:,:,2]
        print("\nChannel 1:")
        pairs = list(zip(C[:,:,0].ravel(), S[:,:,0].ravel(), D1.ravel()))
        pairs_diff = _as_native_int_tuples(p for p in pairs if p[2]!=0)
        _print_list(pairs_diff, 5)
        print("\nChannel 2:")
        pairs = list(zip(C[:,:,1].ravel(), S[:,:,1].ravel(), D2.ravel()))
        pairs_diff = _as_native_int_tuples(p for p in pairs if p[2]!=0)
        _print_list(pairs_diff, 5)
        print("\nChannel 3:")
        pairs = list(zip(C[:,:,2].ravel(), S[:,:,2].ravel(), D3.ravel()))
        pairs_diff = _as_native_int_tuples(p for p in pairs if p[2]!=0)
        _print_list(pairs_diff, 5)
    else:
        print("Error, too many dimensions:", C.shape)



# }}}

# {{{ print_dct_diffs()
def print_dct_diffs(cover, stego): 
    #import jpeg_toolbox as jt

    def print_dct_list(l, ln):
        mooc = 0
        for i in range(0, len(l), ln):
            print(l[i:i+ln])
            v = l[i:i+ln][0][2]
            if np.abs(v) > 1:
                mooc += 1

    C_jpeg = JPEG(cover)
    #C_jpeg = jt.load(cover)
    S_jpeg = JPEG(stego)
    #S_jpeg = jt.load(stego)
    for i in range(C_jpeg.components()):
    #for i in range(C_jpeg["jpeg_components"]):
        C = C_jpeg.coeffs(i)
        S = S_jpeg.coeffs(i)
        #C = C_jpeg["coef_arrays"][i]
        #S = S_jpeg["coef_arrays"][i]
        if C.shape!=S.shape:
            print("WARNING! channels with different size. Channel: ", i)
            continue
        D = S-C
        print("\nChannel "+str(i)+":")
        pairs = list(zip(C.ravel(), S.ravel(), D.ravel()))
        pairs_diff = _as_native_int_tuples(p for p in pairs if p[2]!=0)
        print_dct_list(pairs_diff, 5)


    print("\nCommon DCT coefficients frequency variation:")
    for i in range(C_jpeg.components()):
        print("\nChannel "+str(i)+":")
        nz_coeffs = np.count_nonzero(C_jpeg.coeffs(i))
        changes = np.sum(np.abs(C_jpeg.coeffs(i)-S_jpeg.coeffs(i)))
        rate = round(changes/nz_coeffs, 4)
        print(f"non zero coeffs: {nz_coeffs}, changes: {changes}, rate: {rate}")
        print("H BAR    COVER      STEGO       DIFF")
        print("------------------------------------")
        for v in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
            cover = np.sum(C_jpeg.coeffs(i)==v)
            stego = np.sum(S_jpeg.coeffs(i)==v)
            var = stego-cover
            print(f"{v:+}: {cover:10d} {stego:10d} {var:10d}")


# }}}

# {{{ remove_alpha_channel()
def remove_alpha_channel(input_image, output_image): 

    I = imread(input_image)
    print(I.shape)
    if I.shape[2] != 4:
        print("Please provide a RGBA image")
        sys.exit(1)
    I[:,:,3] = 255;
    imsave(output_image, I)
# }}}

# {{{ _image_end()
def _jpeg_end(raw):
    """ Offset after the EOI marker, following the JPEG segments (so an
        FF D9 inside the EXIF thumbnail or the hidden data is not used) """
    i = 2 # after SOI
    while i+2 <= len(raw):
        if raw[i] != 0xFF:
            return None
        marker = raw[i+1]
        if marker == 0xFF: # fill byte
            i += 1
            continue
        if marker == 0xD9: # EOI
            return i+2
        if marker == 0x01 or 0xD0 <= marker <= 0xD7: # no length
            i += 2
            continue
        if i+4 > len(raw):
            return None
        length = int.from_bytes(raw[i+2:i+4], 'big')
        i += 2+length
        if marker == 0xDA: # SOS: entropy-coded data until the next marker
            while i+1 < len(raw):
                if raw[i] == 0xFF and raw[i+1] != 0x00 and \
                   not 0xD0 <= raw[i+1] <= 0xD7 and raw[i+1] != 0xFF:
                    break
                i += 1
    return None

def _png_end(raw):
    """ Offset after the IEND chunk """
    i = 8 # after the signature
    while i+12 <= len(raw):
        length = int.from_bytes(raw[i:i+4], 'big')
        ctype = raw[i+4:i+8]
        i += 12+length
        if ctype == b"IEND":
            return i if i <= len(raw) else None
    return None

def _gif_end(raw):
    """ Offset after the trailer (0x3B) """
    def skip_sub_blocks(i):
        while i < len(raw) and raw[i] != 0:
            i += raw[i]+1
        return i+1
    i = 13 # header + logical screen descriptor
    if raw[10] & 0x80: # global color table
        i += 3*2**((raw[10] & 0x07)+1)
    while i < len(raw):
        if raw[i] == 0x3B: # trailer
            return i+1
        elif raw[i] == 0x21: # extension
            i = skip_sub_blocks(i+2)
        elif raw[i] == 0x2C: # image descriptor
            flags = raw[i+9]
            i += 10
            if flags & 0x80: # local color table
                i += 3*2**((flags & 0x07)+1)
            i = skip_sub_blocks(i+1) # LZW minimum code size + data
        else:
            return None
    return None

def _image_end(raw):
    """ Offset where the image ends, according to its format, or None """
    try:
        if raw[:2] == b"\xFF\xD8":
            return _jpeg_end(raw)
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return _png_end(raw)
        if raw[:6] in [b"GIF87a", b"GIF89a"]:
            return _gif_end(raw)
    except IndexError:
        pass
    return None
# }}}

# {{{ eof_extract()
def eof_extract(input_image, output_data): 

    raw = open(input_image, 'rb').read()
    if not (raw[:2] == b"\xFF\xD8" or raw[:8] == b"\x89PNG\r\n\x1a\n" or
            raw[:6] in [b"GIF87a", b"GIF89a"]):
        print("Please provide a JPG, GIF or PNG file")
        sys.exit(1)

    end = _image_end(raw)
    if end is None:
        print("Error: the end of the image can not be found (corrupted file?)")
        sys.exit(1)

    data = raw[end:]
    if len(data)==0:
        print("No data found")
        sys.exit(0)
    with open(output_data, 'wb') as outf:
        outf.write(data)

    ft = magic.Magic(mime=True).from_file(output_data)
    print("\nData extracted from", input_image, "to", output_data, "("+ft+")\n")

# }}}

# {{{ appended_data()
# StegoScan implements the same check (appendedDataResult in app.js): keep the
# signatures, the text rule and the camera trailers identical in both.
APPENDED_SIGNATURES = [
    (0, b"PK\x03\x04", "ZIP archive (or a ZIP-based document)"),
    (0, b"PK\x05\x06", "ZIP archive (empty)"),
    (0, b"Rar!\x1a\x07", "RAR archive"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z archive"),
    (0, b"\x1f\x8b", "gzip data"),
    (0, b"BZh", "bzip2 data"),
    (0, b"\xfd7zXZ\x00", "xz data"),
    (0, b"%PDF", "PDF document"),
    (0, b"\x89PNG\r\n\x1a\n", "PNG image"),
    (0, b"\xff\xd8\xff", "JPEG image"),
    (0, b"GIF8", "GIF image"),
    (0, b"\x7fELF", "ELF executable"),
    (0, b"MZ", "Windows executable"),
    (0, b"Salted__", "OpenSSL encrypted data"),
    (0, b"-----BEGIN PGP", "PGP armored data"),
    (4, b"ftyp", "MP4/MOV video"),
    (0, b"RIFF", "RIFF data (WAV/AVI/WebP)"),
    (0, b"ID3", "MP3 audio"),
    (0, b"OggS", "Ogg data"),
]

def _appended_kind(data):
    for offset, signature, name in APPENDED_SIGNATURES:
        if data[offset:offset+len(signature)] == signature:
            return name
    head = data[:4096]
    printable = sum(1 for b in head if 32 <= b < 127 or b in (9, 10, 13))
    if printable >= 0.95*len(head):
        return "text"
    return "unrecognized binary data (possibly encrypted)"

def _jpeg_app_segments(raw):
    """ (marker, payload) of the segments before the first SOS """
    segments = []
    i = 2
    while i+4 <= len(raw) and raw[i] == 0xFF:
        marker = raw[i+1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD9, 0xDA):
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = int.from_bytes(raw[i+2:i+4], 'big')
        segments.append((marker, raw[i+4:i+2+length]))
        i += 2+length
    return segments

_XMP_PREFIXES = (b"http://ns.adobe.com/xap/1.0/\x00",
                 b"http://ns.adobe.com/xmp/extension/\x00")
_XMP_CONTAINER_KEYS = (b"MotionPhoto", b"MicroVideo", b"Container:Directory")

def _camera_trailer(raw, data):
    """ Description of a trailer that cameras and phones add, or None """
    if data.count(0) == len(data):
        return "zero padding"
    if data[-4:] == b"SEFT":
        return "Samsung metadata trailer (SEF)"
    if raw[:2] != b"\xFF\xD8":
        return None
    segments = _jpeg_app_segments(raw)
    if data[:3] == b"\xFF\xD8\xFF" and any(m == 0xE2 and p[:4] == b"MPF\x00"
                                           for m, p in segments):
        return "additional images of a multi-picture file (MPF), such as a gain map"
    for m, p in segments:
        if m == 0xE1 and p.startswith(_XMP_PREFIXES) and \
           any(k in p for k in _XMP_CONTAINER_KEYS):
            return "motion photo or gain map declared in the XMP metadata"
    return None

def appended_data(path):
    """ Data after the end of a JPEG, PNG or GIF image.

        Returns None when the format is not supported or its end can not be
        found, otherwise a dict with 'size' (0 when there is nothing),
        'offset', 'kind' and 'camera' (description of a known camera
        trailer, or None when it is not one).
    """
    with open(path, 'rb') as f:
        raw = f.read()
    end = _image_end(raw)
    if end is None:
        return None
    data = raw[end:]
    if not data:
        return {"size": 0, "offset": end, "kind": None, "camera": None}
    return {"size": len(data), "offset": end, "kind": _appended_kind(data),
            "camera": _camera_trailer(raw, data)}

# {{{ metadata_findings()
# StegoScan implements the same check (metadataFindings in app.js): keep the
# rules, thresholds and messages identical in both.
METADATA_LARGE = 1024    # bytes of a comment or text chunk considered large
METADATA_BASE64_RUN = 200 # base64/hex-like characters in a row

_KNOWN_APP_PREFIXES = {
    0xE0: (b"JFIF\x00", b"JFXX\x00"),
    0xE1: (b"Exif\x00", b"http://ns.adobe.com/"),
    0xE2: (b"ICC_PROFILE\x00", b"MPF\x00", b"FPXR\x00", b"urn:iso:std:iso:ts:21496"),
    0xEB: (b"JP",),
    0xEC: (b"Ducky",),
    0xED: (b"Photoshop 3.0\x00", b"Adobe_CM"),
    0xEE: (b"Adobe",),
}
_PNG_KNOWN_CHUNKS = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"cHRM", b"gAMA", b"iCCP",
    b"sBIT", b"sRGB", b"cICP", b"mDCV", b"mDCv", b"cLLI", b"cLLi", b"tEXt",
    b"zTXt", b"iTXt", b"bKGD", b"hIST", b"pHYs", b"sPLT", b"eXIf", b"tIME",
    b"acTL", b"fcTL", b"fdAT", b"oFFs", b"pCAL", b"sCAL", b"sTER", b"gIFg",
    b"gIFx", b"dSIG", b"caBX", b"iDOT", b"vpAg",
}
_PNG_SKIPPED_TEXT_KEYS = (b"XML:com.adobe.xmp", b"Raw profile type")
_GIF_KNOWN_APPS = (b"NETSCAPE2.0", b"ANIMEXTS1.0", b"XMP DataXMP", b"ICCRGBG1012")
_GD_JPEG_COMMENT = b"CREATOR: gd-jpeg v1.0"

def _longest_base64_run(data):
    best = run = 0
    for b in data:
        if (48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or b in (43, 47, 61)):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best

def _embedded_content(data):
    """ ('danger'|'warn', description) of what a text field carries, or None """
    for offset, signature, name in APPENDED_SIGNATURES:
        if data[offset:offset+len(signature)] == signature:
            return ("danger", name)
    run = _longest_base64_run(data)
    if run >= METADATA_BASE64_RUN:
        return ("warn", f"a base64/hex-like string of {run} characters")
    head = data[:4096]
    printable = sum(1 for b in head if 32 <= b < 127 or b in (9, 10, 13) or b >= 128)
    if len(data) >= 64 and printable < 0.95*len(head):
        return ("warn", "binary data")
    return None

def _text_findings(where, data):
    content = _embedded_content(data)
    if content:
        return [(content[0], f"{where} contains {content[1]} ({len(data)} bytes)")]
    if len(data) > METADATA_LARGE:
        return [("warn", f"Large {where} ({len(data)} bytes)")]
    return []

def _jpeg_metadata_findings(raw):
    findings = []
    segments = _jpeg_app_segments(raw)
    for marker, payload in segments:
        if marker == 0xFE:
            findings += _text_findings("JPEG comment", payload)
        elif 0xE0 <= marker <= 0xEF:
            known = _KNOWN_APP_PREFIXES.get(marker, ())
            if any(payload.startswith(p) for p in known):
                continue
            name = f"APP{marker-0xE0} segment"
            content = _embedded_content(payload)
            if content and content[0] == "danger":
                findings.append(("danger", f"Unknown {name} contains {content[1]} ({len(payload)} bytes)"))
            elif len(payload) > METADATA_LARGE:
                findings.append(("warn", f"Unknown {name} ({len(payload)} bytes)"))

    # Layout of the Java encoder of James R. Weeks (F5, Stegosuite): JFIF 1.00, both
    # quantization tables in one DQT and the four Huffman tables in one DHT.
    # libjpeg writes each table in its own segment.
    jfif_100 = any(m == 0xE0 and p[:7] == b"JFIF\x00\x01\x00" for m, p in segments)
    one_dqt = [len(p) for m, p in segments if m == 0xDB] == [130]
    one_dht = [len(p) for m, p in segments if m == 0xC4] == [416]
    if jfif_100 and one_dqt and one_dht:
        gd_comment = any(m == 0xFE and p.startswith(_GD_JPEG_COMMENT) for m, p in segments)
        if gd_comment:
            findings.append(("danger", "F5 signature: gd-jpeg comment written by the Java "
                                       "encoder of F5, not by gd/libjpeg"))
        else:
            findings.append(("warn", "Encoded with the Java encoder of James R. Weeks, "
                                     "used by F5 and Stegosuite"))
    return findings

def _png_metadata_findings(raw):
    import zlib
    findings = []
    i = 8
    while i+12 <= len(raw):
        length = int.from_bytes(raw[i:i+4], 'big')
        ctype = raw[i+4:i+8]
        data = raw[i+8:i+8+length]
        i += 12+length
        if ctype == b"IEND":
            break
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            key, _, rest = data.partition(b"\x00")
            if key.startswith(_PNG_SKIPPED_TEXT_KEYS):
                continue
            try:
                if ctype == b"tEXt":
                    text = rest
                elif ctype == b"zTXt":
                    text = zlib.decompress(rest[1:])
                else:
                    compressed = rest[0] == 1
                    text = rest[2:].split(b"\x00", 2)[2]
                    if compressed:
                        text = zlib.decompress(text)
            except Exception:
                text = rest
            name = key.decode("latin-1", "replace")
            findings += _text_findings(f"PNG text chunk '{name}'", text)
        elif ctype not in _PNG_KNOWN_CHUNKS:
            name = ctype.decode("latin-1", "replace")
            content = _embedded_content(data)
            if content and content[0] == "danger":
                findings.append(("danger", f"Unknown PNG chunk '{name}' contains {content[1]} ({length} bytes)"))
            else:
                findings.append(("warn", f"Unknown PNG chunk '{name}' ({length} bytes)"))
    return findings

def _gif_metadata_findings(raw):
    findings = []
    def sub_blocks(i):
        data = bytearray()
        while i < len(raw) and raw[i] != 0:
            data += raw[i+1:i+1+raw[i]]
            i += raw[i]+1
        return bytes(data), i+1
    i = 13
    if raw[10] & 0x80:
        i += 3*2**((raw[10] & 0x07)+1)
    while i < len(raw):
        if raw[i] == 0x3B:
            break
        if raw[i] == 0x21:
            label = raw[i+1]
            if label == 0xFF:
                app_id = raw[i+3:i+14]
                data, i = sub_blocks(i+2+1+raw[i+2])
                if app_id not in _GIF_KNOWN_APPS:
                    name = app_id.decode("latin-1", "replace")
                    findings.append(("warn", f"Unknown GIF application extension '{name}' ({len(data)} bytes)"))
            else:
                data, i = sub_blocks(i+2)
                if label == 0xFE:
                    findings += _text_findings("GIF comment", data)
        elif raw[i] == 0x2C:
            flags = raw[i+9]
            i += 10
            if flags & 0x80:
                i += 3*2**((flags & 0x07)+1)
            _, i = sub_blocks(i+1)
        else:
            break
    return findings

def metadata_findings(path):
    """ Suspicious metadata and encoder signatures of a JPEG, PNG or GIF
        image: list of ('danger'|'warn', message), or None when the format
        is not supported """
    with open(path, 'rb') as f:
        raw = f.read()
    try:
        if raw[:2] == b"\xFF\xD8":
            return _jpeg_metadata_findings(raw)
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return _png_metadata_findings(raw)
        if raw[:6] in (b"GIF87a", b"GIF89a"):
            return _gif_metadata_findings(raw)
    except IndexError:
        return None
    return None
# }}}

def appended_data_message(info):
    """ One line describing the result of appended_data() """
    if info is None:
        return "Not checked (only JPEG, PNG and GIF are supported, or the file is corrupted)"
    if info["size"] == 0:
        return "No data after the end of the image"
    if info["camera"]:
        return (f"{info['size']} bytes after the end of the image: "
                f"{info['camera']}. Usually added by the camera, not hidden data")
    return (f"Hidden data found after the end of the image: {info['size']} "
            f"bytes at offset {info['offset']}, {info['kind']}")
# }}}



# {{{ lsb_messages()
# StegoScan implements the same search (lsbMessages in app.js): keep the
# layouts, the signatures and the text rule identical in both.
#
# Simple LSB tools write the message sequentially from the first pixel. The
# bits are read in each layout: bits per value (1: bit 0; 2: bits 1-0),
# channels (R, G, B, RGB, BGR; A, RGBA and BGRA with alpha), pixel order
# (rows from the top, rows from the bottom as stored in BMP files, or
# columns) and bit order in the byte (MSB or LSB first; "msb9": MSB first,
# 8 values per byte and the 9th marks the last byte, as in stepic). The
# message is a
# file signature or a text, at the start or after a header of up to
# LSB_MAX_OFFSET bytes (a length, for example).
import re
LSB_SCAN_BYTES = 2048
LSB_MAX_OFFSET = 8
LSB_TEXT_MIN = 16
LSB_TEXT_MIN_NO_SPACES = 32
LSB_TEXT_SPACES = 2
LSB_TEXT_DISTINCT = 8
LSB_TEXT_COMMON = 0.6
LSB_TEXT_TOP = 0.3
LSB_TEXT_NON_ASCII = 0.3
LSB_TEXT_RUN = 3
LSB_SIGNATURES = [(re.compile(p, re.DOTALL), name) for p, name in [
    (rb"stegv3", "stegpy data"),
    (rb"PK\x03\x04", "ZIP archive (or a ZIP-based document)"),
    (rb"Rar!\x1a\x07", "RAR archive"),
    (rb"7z\xbc\xaf\x27\x1c", "7z archive"),
    (rb"\x1f\x8b\x08[\x00-\x1f]", "gzip data"),
    (rb"BZh[1-9]1AY&SY", "bzip2 data"),
    (rb"\xfd7zXZ\x00", "xz data"),
    (rb"%PDF-[12]\.[0-9]", "PDF document"),
    (rb"\x89PNG\r\n\x1a\n", "PNG image"),
    (rb"\xff\xd8\xff(\xe0..JFIF\x00|\xe1..Exif\x00|\xdb\x00[\x43\x84\xc5][\x00\x01]|\xee\x00\x0eAdobe|\xe2..ICC_PROFILE|\xfe\x00)", "JPEG image"),
    (rb"GIF8[79]a", "GIF image"),
    (rb"\x7fELF[\x01\x02][\x01\x02]\x01", "ELF executable"),
    (rb"MZ\x90\x00\x03\x00", "Windows executable"),
    (rb"Salted__", "OpenSSL encrypted data"),
    (rb"\x00...ftyp[a-zA-Z0-9 ]{4}", "MP4/MOV video"),
    (rb"RIFF....(WAVE|AVI |WEBP)", "RIFF data (WAV/AVI/WebP)"),
    (rb"ID3[\x02-\x04]\x00", "MP3 audio"),
    (rb"OggS\x00", "Ogg data"),
]]

def _lsb_layouts(channels):
    names = ["R", "G", "B", "RGB", "BGR"] if channels >= 3 else ["gray"]
    if channels == 4:
        names += ["A", "RGBA", "BGRA"]
    for scan in ["rows", "rows-bottom-up", "columns"]:
        for name in names:
            for bits in [1, 2]:
                for order in ["msb", "lsb"]:
                    yield f"b{bits},{name},{scan},{order}"
    if channels >= 3:
        yield "b1,RGB,rows,msb9"

def lsb_stream(I, layout, max_bytes=None):
    """ Bytes formed by the LSBs of the image I (HxW or HxWxC) in a layout of
        _lsb_layouts() """
    bits, name, scan, order = layout.split(",")
    bits = int(bits[1:])
    per_byte = 9 if order == "msb9" else 8
    if I.ndim == 2:
        I = I[:,:,None]
    chans = [0] if name == "gray" else ["RGBA".index(c) for c in name]
    H, W = I.shape[:2]
    n = H*W if max_bytes is None else -(-per_byte*max_bytes // (len(chans)*bits))
    if scan == "columns":
        X = I[:, :min(W, -(-n // H))].transpose(1, 0, 2)
    else:
        X = I[::-1] if scan == "rows-bottom-up" else I
        X = X[:min(H, -(-n // W))]
    V = X.reshape(-1, I.shape[2])[:n][:, chans].astype(np.uint16)
    planes = [(V >> b) & 1 for b in range(bits)]   # bit 0, bit 1
    if order != "lsb":
        planes = planes[::-1]
    B = np.stack(planes, axis=-1).astype(np.uint8).reshape(-1)
    B = B[:len(B)//per_byte*per_byte].reshape(-1, per_byte)
    if order == "msb9":
        last = np.flatnonzero(B[:, 8])
        B = B[:last[0]+1 if len(last) else len(B), :8]
    data = np.packbits(B.reshape(-1), bitorder="little" if order == "lsb" else "big").tobytes()
    return data if max_bytes is None else data[:max_bytes]

def _lsb_text(d, k):
    """ (bytes, characters) of the UTF-8 text that starts at d[k]. A run of
        more than LSB_TEXT_RUN equal letters or digits ends it: it is the
        pattern of a flat area, before or after the message """
    i, chars, run = k, [], 0
    while i < len(d):
        b = d[i]
        if 32 <= b < 127 or b in (9, 10, 13):
            l = 1
        elif 0xC2 <= b <= 0xDF:
            l = 2
        elif 0xE0 <= b <= 0xEF:
            l = 3
        elif 0xF0 <= b <= 0xF4:
            l = 4
        else:
            break
        if i+l > len(d) or any(not 0x80 <= c <= 0xBF for c in d[i+1:i+l]):
            break
        c = d[i:i+l]
        run = run+1 if chars and c == chars[-1] and c.isalnum() else 1
        if run > LSB_TEXT_RUN:
            del chars[-(run-1):]
            return i-k-(run-1), chars
        chars.append(c)
        i += l
    return i-k, chars

def _lsb_is_text(chars):
    """ A message, not a pattern of a flat or synthetic area: long enough
        (shorter if it has words separated by spaces), varied, mostly ASCII
        letters, digits and spaces, and without a character repeated too
        much """
    n = len(chars)
    words = sum(1 for c in chars if c == b" ") >= LSB_TEXT_SPACES
    if n < (LSB_TEXT_MIN if words else LSB_TEXT_MIN_NO_SPACES):
        return False
    if len(set(chars)) < LSB_TEXT_DISTINCT:
        return False
    if sum(1 for c in chars if len(c) > 1) > LSB_TEXT_NON_ASCII*n:
        return False
    common = sum(1 for c in chars if c.isalnum() or c in b" \t\r\n" or len(c) > 1)
    return common >= LSB_TEXT_COMMON*n and max(chars.count(c) for c in set(chars)) <= LSB_TEXT_TOP*n

def _lsb_find(d):
    """ (offset, kind) of a message in the bytes d, or None """
    for k in range(LSB_MAX_OFFSET+1):
        for pattern, name in LSB_SIGNATURES:
            if pattern.match(d, k):
                return k, name
        if _lsb_is_text(_lsb_text(d, k)[1]):
            return k, "text"
    return None

def lsb_messages(I):
    """ Messages hidden sequentially in the LSBs of the image I: a list of
        dicts with the layout, the offset and the kind (a file type or
        "text") """
    found = []
    for layout in _lsb_layouts(1 if I.ndim == 2 else I.shape[2]):
        r = _lsb_find(lsb_stream(I, layout, LSB_SCAN_BYTES))
        if r:
            found.append({"layout": layout, "offset": r[0], "kind": r[1]})
    return found

def lsb_message_data(I, message):
    """ Data of a message found by lsb_messages(): the text, the image or
        everything up to the end of the image for other files """
    d = lsb_stream(I, message["layout"])
    k = message["offset"]
    if message["kind"] != "text":
        for h in range(k, 0, -1):           # binary length before the file
            for byteorder in ["big", "little"]:
                n = int.from_bytes(d[k-h:k], byteorder)
                if 0 < n <= len(d)-k:
                    return d[k:k+n]
        if message["kind"] == "stegpy data":   # magic, length, name, data
            n, name = int.from_bytes(d[k+6:k+10], "big"), d[k+10]
            return d[k:k+11+name+n]
        if d[k:k+4] == b"PK\x03\x04":
            i = d.find(b"PK\x05\x06", k)
            if i >= 0:
                return d[k:i+22+int.from_bytes(d[i+20:i+22], "little")]
        end = _image_end(d[k:])
        return d[k:k+end] if end else d[k:]
    length = _lsb_text(d, k)[0]
    text = d[k:k+length]
    m = re.match(rb"(\d{1,9}):", text)     # "<bytes>:" prefix (Stegano)
    if m and int(m.group(1)) <= len(text)-m.end():
        return text[m.end():m.end()+int(m.group(1))]
    # Binary length before the text; its last bytes may be printable and
    # then the text found starts inside the header
    for j in range(k, k+LSB_MAX_OFFSET+1):
        for h in range(j, j-k, -1):
            for byteorder in ["big", "little"]:
                n = int.from_bytes(d[j-h:j], byteorder)
                if LSB_TEXT_MIN <= n <= k+length-j:
                    return d[j:j+n]
    return text

def lsb_layout_description(layout):
    """ The layout of _lsb_layouts() in words """
    bits, name, scan, order = layout.split(",")
    planes = "bit 0" if bits == "b1" else "bits 1-0"
    chans = "gray" if name == "gray" else ",".join(name)
    scans = {"rows": "rows from the top", "rows-bottom-up": "rows from the bottom",
             "columns": "columns"}
    orders = {"msb": "MSB first", "lsb": "LSB first",
              "msb9": "MSB first, 8 values per byte and the 9th marks the end (stepic)"}
    return f"{planes} of {chans}, {scans[scan]}, {orders[order]}"

def lsb_message_summary(I, message, preview=60):
    """ One line describing a message found by lsb_messages() """
    data = lsb_message_data(I, message)
    where = f"{lsb_layout_description(message['layout'])}; layout {message['layout']}"
    if message["offset"]:
        where += f", after a header of {message['offset']} bytes"
    if message["kind"] != "text":
        return f"{message['kind']} ({len(data)} bytes; {where})"
    text = data.decode("utf-8", "replace")
    shown = text[:preview].replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    more = "..." if len(text) > preview else ""
    return f"text of {len(text)} characters ({where}): \"{shown}{more}\""
# }}}
