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

def spa_image(image, channel=0, mask=None):
    """ With a mask (HxW), only the pairs of pixels of the mask """
    if image.ndim == 3:
        I = image[:,:,channel or 0]
    else:
        I = image

    if mask is None:
        mask = np.ones(I.shape, bool)
    pairs = mask[:-1,:] & mask[1:,:]
    r = I[:-1,:][pairs]
    s = I[1:,:][pairs]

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

    k = np.sum(np.equal(msb[:-1,:], msb[1:,:])[pairs].astype(int))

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

def ws_image(X, mask=None):
    """ Weighted Stego-image payload estimate (2*beta) of one channel, with the
        moderated weights of Ker & Böhme (Revisiting Weighted Stego-Image
        Steganalysis, SPIE 2008). With a mask (HxW), only the pixels whose
        3x3 neighbourhood is in the mask.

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
    if mask is not None:
        keep &= ndimage.minimum_filter(np.asarray(mask, np.uint8), 3)[1:-1, 1:-1] > 0
    if keep.mean() < 0.05:
        return 0.0
    w = w*keep
    w = w/w.sum()
    C = S[1:-1, 1:-1]
    X_hat = 0.25*(-S[:-2, :-2] - S[2:, :-2] - S[2:, 2:] - S[:-2, 2:]
                  + 2*(S[1:-1, :-2] + S[1:-1, 2:] + S[:-2, 1:-1] + S[2:, 1:-1]))
    return float(2*np.sum(w*(C - X_hat)*(C - Sbar[1:-1, 1:-1])))
# }}}

# {{{ ws_sequential()
# A message written sequentially from the first pixel (most simple LSB tools)
# changes the LSBs of a prefix of the image in its scan order and nothing
# after it. WS over the whole image dilutes a short message; here the WS terms
# of each pixel (all its channels) are accumulated in the scan orders of the
# tools (rows from the top, rows from the bottom as stored in BMP files,
# columns), and for every prefix the WS estimate of the prefix is compared
# with that of the rest of the image: a two-sample test with the standard
# error of the sums of the WS terms. A sequential message gives an estimate
# near 1 in the prefix (every LSB carries a random bit) and near 0 after it,
# and the prefix where the statistic peaks is the length of the message.
#
# References:
#  - J. Fridrich, M. Goljan, "On estimation of secret message length in LSB
#    steganography in spatial domain", Proc. SPIE 5306, Security,
#    Steganography, and Watermarking of Multimedia Contents VI, 2004 (WS).
#  - A. D. Ker, R. Böhme, "Revisiting weighted stego-image steganalysis",
#    Proc. SPIE 6819, Security, Forensics, Steganography, and Watermarking of
#    Multimedia Contents X, 2008 (moderated weights, the predictor).
#  - A. D. Ker, "Locating steganographic payload via WS residuals", Proc. 10th
#    ACM Workshop on Multimedia and Security (MM&Sec), 2008 (WS residuals of
#    each pixel to locate the payload).
#  - S. Trivedi, R. Chandramouli, "Secret key estimation in sequential
#    steganography", IEEE Trans. Signal Processing 53(2), 2005 (sequential
#    embedding as a change point).
#
# Thresholds (README-ATTACKS.md): the statistic from WS_SEQ_Z and a prefix
# estimate from WS_SEQ_PREFIX (a random message gives about 1, ASCII text
# about 0.6). Besides, the estimate of the rest must be within WS_SEQ_REST of
# 0 and that of the prefix at most WS_SEQ_PREFIX_MAX: the statistic assumes
# independent WS terms, and the bias of WS in some areas (dark or very noisy
# textures) is not; a message spread at random over the image (estimate of
# the rest well above 0) is not sequential either.
WS_SEQ_Z = 6
WS_SEQ_PREFIX = 0.5
WS_SEQ_PREFIX_MAX = 1.5
WS_SEQ_REST = 0.1
WS_SEQ_ORDERS = {"rows": lambda A: A.reshape(-1),
                 "rows-bottom-up": lambda A: A[::-1].reshape(-1),
                 "columns": lambda A: A.T.reshape(-1)}

def _ws_terms(X, mask=None):
    """ WS term and weight of every pixel of one channel, as in ws_image()
        but with the border pixels predicted by reflection """
    S = np.pad(np.asarray(X, dtype=float), 1, mode="symmetric")
    C = S[1:-1, 1:-1]
    Cbar = C + 1 - 2*np.mod(C, 2)
    m = ndimage.uniform_filter(S, 3)[1:-1, 1:-1]
    m2 = ndimage.uniform_filter(S*S, 3)[1:-1, 1:-1]
    w = 1/(5 + m2 - m*m)
    saturated = (ndimage.maximum_filter(S, 3) >= 254) | (ndimage.minimum_filter(S, 3) <= 1)
    w = w*~saturated[1:-1, 1:-1]
    if mask is not None:
        M = np.pad(np.asarray(mask, np.uint8), 1, mode="symmetric")
        w = w*(ndimage.minimum_filter(M, 3)[1:-1, 1:-1] > 0)
    X_hat = 0.25*(-S[:-2, :-2] - S[2:, :-2] - S[2:, 2:] - S[:-2, 2:]
                  + 2*(S[1:-1, :-2] + S[1:-1, 2:] + S[:-2, 1:-1] + S[2:, 1:-1]))
    return w*(C - X_hat)*(C - Cbar), w

def _ws_prefix_scan(r, w, r2):
    """ Best prefix of a scan order: (statistic, pixels, prefix estimate,
        estimate of the rest) """
    cr, cw, c2 = np.cumsum(r), np.cumsum(w), np.cumsum(r2)
    pw, rw = cw[:-1], cw[-1] - cw[:-1]
    ok = (pw > 0) & (rw > 0)
    pw, rw = np.where(ok, pw, 1), np.where(ok, rw, 1)
    prefix = 2*cr[:-1]/pw
    rest = 2*(cr[-1] - cr[:-1])/rw
    se = 2*np.sqrt(c2[:-1]/pw**2 + (c2[-1] - c2[:-1])/rw**2)
    z = np.where(ok & (prefix >= WS_SEQ_PREFIX), (prefix - rest)/np.maximum(se, 1e-12), 0)
    k = int(np.argmax(z))
    return float(z[k]), k+1, float(prefix[k]), float(rest[k])

def ws_sequential(I, mask=None):
    """ Looks for a message written sequentially in the LSBs from the first
        pixel of a gray (HxW) or color (HxWx3) image (with a mask, only its
        pixels). Returns a dict with the
        statistic ("z"), the scan "order" of its peak, the "pixels" and
        "samples" of the prefix, the WS estimates of the prefix and of the
        rest, and "found" """
    I = np.asarray(I)
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    R = W = R2 = 0
    for X in planes:
        r, w = _ws_terms(X, mask)
        R, W, R2 = R + r, W + w, R2 + r*r
    best = dict(z=0.0, order=None, pixels=0, prefix=0.0, rest=0.0)
    if I.shape[0]*I.shape[1] >= 2:
        for name, order in WS_SEQ_ORDERS.items():
            z, k, prefix, rest = _ws_prefix_scan(order(R), order(W), order(R2))
            if z > best["z"]:
                best = dict(z=z, order=name, pixels=k, prefix=prefix, rest=rest)
    best["samples"] = best["pixels"]*len(planes)
    best["fraction"] = best["pixels"]/(I.shape[0]*I.shape[1])
    best["found"] = bool(best["z"] >= WS_SEQ_Z and best["prefix"] <= WS_SEQ_PREFIX_MAX
                         and abs(best["rest"]) <= WS_SEQ_REST)
    return best

def ws_sequential_message(r):
    """ One line for the result of ws_sequential() """
    if not r["found"]:
        return "No sequential message found"
    where = {"rows": "rows from the top", "rows-bottom-up": "rows from the bottom",
             "columns": "columns from the left"}[r["order"]]
    return (f"Sequential message found: the first {r['pixels']} pixels ({r['fraction']*100:.2f}% of the "
            f"image, {where}), about {r['samples']//8} bytes at 1 bit per sample "
            f"(statistic {r['z']:.1f}, WS {r['prefix']:.2f} in the message and {r['rest']:.2f} after it)")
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

def lsbr_estimates(I, mask=None):
    """ WS payload estimates and AUMP statistics of each channel of a gray
        (HxW) or color (HxWx3) image; with a mask, only its pixels """
    I = np.asarray(I)
    planes = [I] if I.ndim == 2 else [I[:,:,c] for c in range(3)]
    payloads = [ws_image(X, mask) for X in planes]
    aump_stats = [aump_image(X, mask=mask)[0] for X in planes]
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

def aump_image(X, m=16, d=5, mask=None):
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
        by 10-15 % (weights are computed on the stego image). With a mask
        (HxW), the blocks with pixels out of it are skipped too """
    X = np.asarray(X, dtype='float64')
    X = X[:, :X.shape[1]//m*m]
    out = None
    if mask is not None:
        out = ~np.asarray(mask, bool)[:, :X.shape[1]].reshape(-1, m).T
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
    if out is not None:
        keep &= ~np.any(out, axis=0)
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
def difference(I, mask, rows_per_chunk=256, valid=None):
    """ R-S over the overlapping windows of I with top-left corners in
        range(m-x) x range(n-y); with valid (HxW), only the windows inside
        it. Rows are processed in chunks to bound the memory used by the
        window stack. """
    cmask = -mask
    cmask[mask > 0] = 0
    abs_mask = np.abs(mask)
    x, y = abs_mask.shape
    m, n = I.shape

    windows = sliding_window_view(I, (x, y))[:m-x, :n-y]
    inside = None
    if valid is not None:
        inside = sliding_window_view(np.asarray(valid, bool), (x, y))[:m-x, :n-y].all(axis=(-2, -1))
    R = S = 0
    for start in range(0, windows.shape[0], rows_per_chunk):
        w = windows[start:start+rows_per_chunk]
        flipped = ((w + cmask) ^ abs_mask) - cmask
        sign = np.sign(window_smoothness(flipped) - window_smoothness(w))
        if inside is not None:
            sign = sign[inside[start:start+rows_per_chunk]]
        R += np.count_nonzero(sign == 1)
        S += np.count_nonzero(sign == -1)

    N = windows.shape[0] * windows.shape[1] if inside is None else max(int(inside.sum()), 1)
    return float(R)/N - float(S)/N
# }}}

# {{{ rs()
def rs(filename, channel=0):
    return rs_image(np.asarray(imread(filename)), channel)

def rs_image(image, channel=0, mask=None):
    """ With a mask (HxW), only the windows inside it """
    if image.ndim == 3:
        I = image[:,:,channel or 0]
    else:
        I = image
    I = I.astype(int)
    valid = mask

    mask = np.array( [[0, 0, 0], [0, 1, 0], [0, 0, 0]] )
    d0 = difference(I, mask, valid=valid)
    d1 = difference(I^1, mask, valid=valid)

    mask = -mask
    n_d0 = difference(I, mask, valid=valid)
    n_d1 = difference(I^1, mask, valid=valid)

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
def high_pass_filter(input_image, output_image, gain=1):
    """ Magnitude of 8 times each pixel minus its 8 neighbors, per channel,
        times gain """

    I = imread(input_image)
    kernel = np.array([[-1, -1, -1],
                       [-1,  8, -1],
                       [-1, -1, -1]])
    If = _filter_channels(I, kernel)
    # The residual can be negative: save its magnitude
    If = np.clip(np.abs(If)*gain, 0, 255)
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

# Camouflage writes its data after the image with bytes 2 to 21 at zero
# (the test of stegdetect), after two bytes that are not both zero (zero
# padding, as before the second image of an MPO file, is not Camouflage)
def _camouflage_trailer(data):
    return len(data) > 22 and data[:2] != b"\x00\x00" and data[2:22] == bytes(20) and data.count(0) < len(data)

def _appended_kind(data):
    if _camouflage_trailer(data):
        return "data of Camouflage"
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

APPENDED_WHITESPACE_MAX = 2

def _camera_trailer(raw, data):
    """ Description of a trailer that cameras, phones or other tools add, or
        None """
    if data.count(0) == len(data):
        return "zero padding"
    if len(data) <= APPENDED_WHITESPACE_MAX and all(b in b" \t\r\n" for b in data):
        return "a line ending or whitespace, as some tools write"
    if data[-4:] == b"SEFT":
        return "Samsung metadata trailer (SEF)"
    # Huawei: the trailer ends with its own length (32 bits, little endian)
    # and the tag 'ctrace'
    if data[-8:] == b"ctrace\x00\x00" and \
       int.from_bytes(data[-12:-8], "little") + 12 == len(data):
        return "Huawei camera trace trailer (ctrace)"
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
METADATA_LARGE = 1024    # bytes of a comment or text chunk considered large
METADATA_BASE64_RUN = 200 # base64/hex-like characters in a row
METADATA_ZEROS = 0.8     # fraction of zero bytes of a sparse APP segment (cameras)

# APP3 to APP8: debug and tuning data of phone cameras, by its magic bytes
# (Motorola 'MMIMETA', LG 'stat1S', and the fixed sequences of the
# Motorola E3, Wiko Lenny2 and Sony Xperia E5 cameras of FODB)
_KNOWN_APP_PREFIXES = {
    0xE0: (b"JFIF\x00", b"JFXX\x00"),
    0xE1: (b"Exif\x00", b"http://ns.adobe.com/"),
    0xE2: (b"ICC_PROFILE\x00", b"MPF\x00", b"FPXR\x00", b"urn:iso:std:iso:ts:21496"),
    0xE3: (b"\n\nstat1S\n\n",),
    0xE5: (b"\xFB\xFA\xF9\xF8",),
    0xE6: (b"MMIMETA\x00", b"\x02\xF2\xF1\xF0", b"\x03\xF2\xF1\xF0"),
    0xE7: (b"\xF7\xF6\xF5\xF4",),
    0xE8: (b"\xFF\xFE\xFD\xFC",),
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
# Chunks of other programs, known when they have this size: caNv (canvas
# size and position, four 32-bit integers) of GNOME screenshots
_PNG_KNOWN_CHUNK_SIZES = {b"caNv": 16}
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

def _longest_base64_span(data):
    best = run = best_end = 0
    for i, b in enumerate(data):
        if (48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or b in (43, 47, 61)):
            run += 1
            if run > best:
                best, best_end = run, i+1
        else:
            run = 0
    return best_end-best, best_end

def decode_encoded_run(data):
    """ The longest base64/hex string of a field, decoded: hex when it only has
        hex digits and an even length, base64 otherwise. (encoding, text,
        bytes), or None when it does not decode """
    import base64, binascii, re
    start, end = _longest_base64_span(data)
    text = data[start:end].decode("ascii")
    if re.fullmatch(r"[0-9a-fA-F]+", text) and len(text) % 2 == 0:
        return "hex", text, bytes.fromhex(text)
    clean = text.rstrip("=")
    if "=" in clean or len(clean) % 4 == 1:
        return None
    try:
        return "base64", text, base64.b64decode(clean + "="*(-len(clean) % 4))
    except (binascii.Error, ValueError):
        return None

def _embedded_content(data):
    """ ('danger'|'warn', description) of what a text field carries, or None """
    for offset, signature, name in APPENDED_SIGNATURES:
        if data[offset:offset+len(signature)] == signature:
            return ("danger", name)
    run = _longest_base64_run(data)
    if run >= METADATA_BASE64_RUN:
        return ("warn", f"a base64/hex-like string of {run} characters")
    # Text padded with zeros (some encoders write a fixed-size comment) is
    # judged without the padding
    data = data.rstrip(b"\x00")
    head = data[:4096]
    printable = sum(1 for b in head if 32 <= b < 127 or b in (9, 10, 13) or b >= 128)
    if len(data) >= 64 and printable < 0.95*len(head):
        return ("warn", "binary data")
    return None

def _text_findings(where, data):
    content = _embedded_content(data)
    if content:
        return [(content[0], f"{where} contains {content[1]} ({len(data)} bytes)", data)]
    if len(data) > METADATA_LARGE:
        return [("warn", f"Large {where} ({len(data)} bytes)", data)]
    return []

def _jpeg_metadata_findings(raw):
    findings = []
    segments = _jpeg_app_segments(raw)
    comments = [p for m, p in segments if m == 0xFE]
    # Invisible Secrets: the second comment starts with the length of its
    # data (32 bits, little endian), which fills it or the comments that
    # follow it (the test of stegdetect)
    if len(comments) >= 2 and len(comments[1]) >= 4:
        need = int.from_bytes(comments[1][:4], "little") + 4
        for c in comments[1:]:
            need -= len(c)
            if need <= 0:
                break
        if need == 0:
            findings.append(("danger", "Invisible Secrets signature: JPEG comment with "
                                       "the length of its own data", comments[1]))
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
                findings.append(("danger", f"Unknown {name} contains {content[1]} ({len(payload)} bytes)", payload))
            elif len(payload) > METADATA_LARGE and payload.count(0) < METADATA_ZEROS*len(payload):
                findings.append(("warn", f"Unknown {name} ({len(payload)} bytes)", payload))

    # Layout of the Java encoder of James R. Weeks (F5, PixelKnot, Stegosuite):
    # both quantization tables in one DQT and the four Huffman tables in one
    # DHT. libjpeg writes each table in its own segment. It writes JFIF 1.00
    # with its own comment (F5 replaces it by that of gd), and JFIF 1.01
    # with any other comment: PixelKnot (F5Android) writes none, and then
    # the file has only APP0, DQT, SOF0 and DHT.
    jfif_100 = any(m == 0xE0 and p[:7] == b"JFIF\x00\x01\x00" for m, p in segments)
    jfif_101 = any(m == 0xE0 and p[:7] == b"JFIF\x00\x01\x01" for m, p in segments)
    one_dqt = [len(p) for m, p in segments if m == 0xDB] == [130]
    one_dht = [len(p) for m, p in segments if m == 0xC4] == [416]
    comments = [p for m, p in segments if m == 0xFE]
    if one_dqt and one_dht and jfif_100:
        gd_comment = any(p.startswith(_GD_JPEG_COMMENT) for p in comments)
        if gd_comment:
            findings.append(("danger", "F5 signature: gd-jpeg comment written by the Java "
                                       "encoder of F5, not by gd/libjpeg", None))
        else:
            findings.append(("warn", "Encoded with the Java encoder of James R. Weeks, "
                                     "used by F5 and Stegosuite", None))
    elif one_dqt and one_dht and jfif_101 and [m for m, p in segments] == [0xE0, 0xDB, 0xC0, 0xC4]:
        findings.append(("warn", "Encoded with the Java encoder of F5 without a comment, "
                                 "as PixelKnot (F5 for Android) writes it", None))
    return findings

def _drawio_diagram(text):
    """ A whole diagram of draw.io (diagrams.net), which it stores in an
        'mxfile' text chunk, as XML or URL-encoded XML """
    from urllib.parse import unquote_to_bytes
    text = text.strip()
    if text.startswith(b"%3Cmxfile"):
        text = unquote_to_bytes(text).strip()
    return text.startswith(b"<mxfile") and text.endswith(b"</mxfile>")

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
            if key == b"mxfile" and _drawio_diagram(text):
                continue
            name = key.decode("latin-1", "replace")
            findings += _text_findings(f"PNG text chunk '{name}'", text)
        elif ctype not in _PNG_KNOWN_CHUNKS and _PNG_KNOWN_CHUNK_SIZES.get(ctype) != length:
            name = ctype.decode("latin-1", "replace")
            content = _embedded_content(data)
            if content and content[0] == "danger":
                findings.append(("danger", f"Unknown PNG chunk '{name}' contains {content[1]} ({length} bytes)", data))
            else:
                findings.append(("warn", f"Unknown PNG chunk '{name}' ({length} bytes)", data))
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
                    findings.append(("warn", f"Unknown GIF application extension '{name}' ({len(data)} bytes)", data))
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
    fields = metadata_fields(path)
    return None if fields is None else [(level, message) for level, message, _ in fields]

def metadata_fields(path):
    """ Like metadata_findings(), with the content of each suspicious field:
        list of ('danger'|'warn', message, bytes or None) """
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
                f"{info['camera']}. Usually added by the camera or the encoder, not hidden data")
    return (f"Hidden data found after the end of the image: {info['size']} "
            f"bytes at offset {info['offset']}, {info['kind']}")
# }}}



# {{{ lsb_messages()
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
    return _message_data(lsb_stream(I, message["layout"]), message)

def _message_data(d, message):
    """ Data of a message of _lsb_find() found in the bytes d """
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

# {{{ transparency_check()
# Data hidden in the transparent pixels and in the alpha channel.
#
# The color of a fully transparent pixel (alpha 0) is not shown, so it can
# be replaced by a message without any visible change: whole bytes (the
# three color values of each transparent pixel) or only their LSBs. Most
# encoders write a constant color there (black, white or the color of the
# image); some editors keep the original colors, or extend the colors of
# the edges outwards, and then the transparent area has smooth content. In
# the alpha channel, LSB replacement or matching turns the flat areas
# (255 where the image is opaque, 0 where it is transparent) into 254/255
# or 0/1 noise.
#
# Both cases are tested in the flat areas, where a clean image has no
# noise. A pixel is noisy when it is off the median of the 5 values around
# it both along its row and along its column, in a flat area (each window
# spans at most TRANSPARENT_FLAT_RANGE): isolated changes, which a line or
# an edge of the image does not make. Whole bytes give large residuals
# (TRANSPARENT_BIG or more along the row). The windows are 5 consecutive
# pixels of the row or column (all transparent for the colors): the colors
# on both sides of an opaque shape can be different (black outside a letter
# and white inside it), and they must not be compared. Tools write the message from the
# first pixel, so the fractions are computed for every prefix in each scan
# order (rows from the top, rows from the bottom as stored in BMP files,
# columns), with at least TRANSPARENT_MIN pixels, and the highest one is
# kept; the prefix of the noise must be mostly flat
# (TRANSPARENT_FLAT_FRACTION): in a texture the noise is part of the image;
# and have TRANSPARENT_MIN_NOISY noisy pixels or more: a few isolated
# changes of the image (dithering) are not a message, which changes
# hundreds of pixels.
#
# Thresholds (README-ATTACKS.md): no false positives on the OpenMoji and
# Noto Emoji covers, whose highest values are far below the thresholds. The
# alpha channel of some icons has real 254/255 or 252-255 noise, as
# dithering leaves it.
#
# The transparent pixels are also searched for a text or a file at the
# start (as lsb_messages() does), in their bytes and in their LSBs. The
# bytes of a smooth image area can look like text (a dark area gives digits
# and punctuation, a gray one letters): a text in the bytes needs a mean
# difference of TRANSPARENT_TEXT_STEP or more between the bytes of the same
# channel of consecutive pixels; in a text it is usually above 20.
TRANSPARENT_MIN = 256
TRANSPARENT_FLAT_RANGE = 2
TRANSPARENT_FLAT_FRACTION = 0.5
TRANSPARENT_BIG = 16
TRANSPARENT_NOISE = 0.05
TRANSPARENT_RANDOM = 0.2
ALPHA_NOISE = 0.03
TRANSPARENT_TEXT_STEP = 8
TRANSPARENT_TEXT_BACKGROUND = 8    # pixels of the background color that end a text
TRANSPARENT_STRIP = 16
TRANSPARENT_MIN_NOISY = 64
TRANSPARENT_ORDERS = {"rows": lambda A: A.reshape(-1, *A.shape[2:]),
                      "rows-bottom-up": lambda A: A[::-1].reshape(-1, *A.shape[2:]),
                      "columns": lambda A: A.swapaxes(0, 1).reshape(-1, *A.shape[2:])}

def split_alpha(I):
    """ (color channels, alpha channel or None) of an image read as HxW,
        HxWx2 (gray and alpha), HxWx3 or HxWx4 """
    I = np.asarray(I)
    if I.ndim == 3 and I.shape[2] in [2, 4]:
        C = I[:,:,:-1]
        return (C[:,:,0] if C.shape[2] == 1 else C), I[:,:,-1]
    if I.ndim == 3 and I.shape[2] == 1:
        return I[:,:,0], None
    return I, None

def opaque_mask(I):
    """ Pixels that are not fully transparent, or None if the image has no
        transparent pixels. The LSB attacks leave the transparent pixels
        out: their color is usually constant, and when it is not, it is
        analyzed by transparency_check() """
    A = split_alpha(I)[1]
    if A is None or not np.any(A == 0):
        return None
    return A != 0

def _median_residuals(S, line, pos):
    """ For a stream of pixels S (N x C) of lines (rows or columns) at the
        positions pos: windows of 5 consecutive pixels of a line, centered
        on each pixel or shifted at the ends of a run of consecutive pixels.
        Returns whether the pixel has a window (a run of 5 or more), the
        length of its run, and in the window, off the median in some
        channel, flat, and a large residual. The
        large residuals are only taken in centered windows: the first and
        last pixels of a run can keep the color of the edge of the shape
        next to them """
    n = len(S)
    i = np.arange(n)
    brk = np.ones(n, bool)
    brk[1:] = (line[1:] != line[:-1]) | (pos[1:] - pos[:-1] != 1)
    start = np.maximum.accumulate(np.where(brk, i, 0))
    end = np.minimum.accumulate(np.where(np.r_[brk[1:], True], i, n)[::-1])[::-1]
    valid = end - start >= 4
    first = np.clip(i-2, start, np.maximum(end-4, start))
    W = np.stack([S[np.minimum(first+j, n-1)] for j in range(5)])
    e = S - np.median(W, axis=0)
    flat = valid & ((W.max(0) - W.min(0)) <= TRANSPARENT_FLAT_RANGE).all(1)
    centered = (i-2 >= start) & (i+2 <= end)
    return (valid, end-start+1, flat & (e != 0).any(1), flat,
            centered & (np.abs(e) >= TRANSPARENT_BIG).any(1))

def _noise_maps(V, M):
    """ Per pixel of M (HxW) in the values V (HxWxC), with windows of 5
        consecutive pixels of M along the row and along the column:
        valid (window along the row inside M), noisy (off the median along
        the row and along the column, flat in both; only one of them in a
        long strip, TRANSPARENT_STRIP pixels or more, too narrow for a window
        in the other), flat, and a large residual along the row """
    V = np.asarray(V, dtype=int)
    if V.ndim == 2:
        V = V[:,:,None]
    dirs = []
    for X, Mx, back in [(V, M, lambda A: A), (V.swapaxes(0, 1), M.T, lambda A: A.T)]:
        maps = [np.zeros(Mx.shape, int) for _ in range(5)]
        line, pos = np.nonzero(Mx)
        for m, v in zip(maps, _median_residuals(X[Mx], line, pos)):
            m[Mx] = v
        dirs.append([back(m) for m in maps])
    (va_r, run_r, n_r, f_r, big), (va_c, run_c, n_c, f_c, _) = [[m.astype(bool) if k != 1 else m
                                                               for k, m in enumerate(d)] for d in dirs]
    both = va_r & va_c
    only_r = va_r & ~va_c & (run_r >= TRANSPARENT_STRIP)
    only_c = va_c & ~va_r & (run_c >= TRANSPARENT_STRIP)
    flat = (both & f_r & f_c) | (only_r & f_r) | (only_c & f_c)
    noisy = flat & ((both & n_r & n_c) | (only_r & n_r) | (only_c & n_c))
    return va_r, noisy, flat, big

def _prefix_scan(M, valid, noisy, flat, big):
    """ Highest fraction of noisy pixels (over the flat ones) and of large
        residuals (over the valid ones) over the prefixes of each scan order
        of the pixels of M: dicts with the value, the order and the number
        of pixels """
    best = {"noise": dict(value=0.0, order=None, pixels=0),
            "random": dict(value=0.0, order=None, pixels=0)}
    for name, order in TRANSPARENT_ORDERS.items():
        m = order(M)
        if np.count_nonzero(m) < TRANSPARENT_MIN:
            continue
        v, n, f, b = order(valid)[m], order(noisy)[m], order(flat)[m], order(big)[m]
        k = np.arange(1, len(n)+1)
        F, V = np.cumsum(f), np.cumsum(v)
        N = np.cumsum(n)
        ok = (F >= TRANSPARENT_MIN) & (F >= TRANSPARENT_FLAT_FRACTION*k) & (N >= TRANSPARENT_MIN_NOISY)
        for key, r in [("noise", np.where(ok, N/np.maximum(F, 1), 0)),
                       ("random", np.where(V >= TRANSPARENT_MIN, np.cumsum(b)/np.maximum(V, 1), 0))]:
            i = int(np.argmax(r))
            if r[i] > best[key]["value"]:
                best[key] = dict(value=float(r[i]), order=name, pixels=i+1)
    return best

def transparent_layouts(channels=3):
    """ Layouts of the data of the transparent pixels: whole bytes or LSBs,
        channels, pixel order, and bit order for the LSBs """
    for scan in TRANSPARENT_ORDERS:
        for chans in (["RGB", "BGR"] if channels == 3 else ["gray"]):
            yield f"bytes,{chans},{scan}"
            for bits in [1, 2]:
                for order in ["msb", "lsb"]:
                    yield f"b{bits},{chans},{scan},{order}"

def _transparent_text_end(P):
    """ Number of pixels of P (Nx1 or Nx3, in scan order) before the first
        TRANSPARENT_TEXT_BACKGROUND pixels in a row of the background color
        (the most common one): a text written over a constant color ends
        there, also when the bytes of that color are printable characters
        and would continue it """
    P = P.astype(np.int64)
    keys = P[:,0] if P.shape[1] == 1 else (P[:,0] << 16) | (P[:,1] << 8) | P[:,2]
    n = TRANSPARENT_TEXT_BACKGROUND
    if len(keys) < n:
        return len(keys)
    u, cnt = np.unique(keys, return_counts=True)
    bg = np.convolve((keys == u[cnt.argmax()]).astype(np.int64), np.ones(n, np.int64), "valid") == n
    return int(bg.argmax()) if bg.any() else len(keys)

def transparent_stream(I, layout, max_bytes=None, text=False):
    """ Bytes formed by the transparent pixels of I (HxWx4 or HxWx2) in a
        layout of transparent_layouts(). With text, only the pixels before
        the background color (_transparent_text_end) """
    C, A = split_alpha(I)
    if C.ndim == 2:
        C = C[:,:,None]
    parts = layout.split(",")
    scan = parts[2]
    P = TRANSPARENT_ORDERS[scan](C)[TRANSPARENT_ORDERS[scan](A == 0)]
    if text:
        P = P[:_transparent_text_end(P)]
    chans = parts[1]
    if chans != "gray":
        P = P[:, ["RGB".index(c) for c in chans]]
    if parts[0] == "bytes":
        data = P.astype(np.uint8).tobytes()
        return data if max_bytes is None else data[:max_bytes]
    names = "RGB" if chans != "gray" else "gray"
    return lsb_stream(P[:, None, :], f"{parts[0]},{names},rows,{parts[3]}", max_bytes)

def transparent_messages(I):
    """ Texts or files written from the first transparent pixel, as dicts
        like those of lsb_messages() """
    found = []
    C, A = split_alpha(I)
    if A is None or np.count_nonzero(A == 0) == 0:
        return found
    # A text read with the channels in the other order (RGB, BGR) can pass
    # the text rule too: of the two, the longer text is kept
    best = {}
    for layout in transparent_layouts(1 if C.ndim == 2 else 3):
        d = transparent_stream(I, layout, LSB_SCAN_BYTES)
        r = _lsb_find(d)
        if r is None or r[1] == "text":
            d = transparent_stream(I, layout, LSB_SCAN_BYTES, text=True)
            r = _lsb_find(d)
            if r and r[1] != "text":
                r = None
        if r and r[1] == "text" and layout.startswith("bytes,"):
            t = np.frombuffer(d[r[0]:r[0]+_lsb_text(d, r[0])[0]], np.uint8).astype(int)
            step = 1 if ",gray," in layout else 3
            if len(t) <= step or np.abs(t[step:] - t[:-step]).mean() < TRANSPARENT_TEXT_STEP:
                r = None
        if r:
            parts = layout.split(",")
            key = tuple(parts[:1] + parts[2:])
            size = _lsb_text(d, r[0])[0] if r[1] == "text" else len(d)
            if key not in best or size > best[key][0]:
                best[key] = (size, {"layout": layout, "offset": r[0], "kind": r[1]})
    return [m for _, m in best.values()]

def transparent_message_data(I, message):
    """ Data of a message found by transparent_messages() """
    return _message_data(transparent_stream(I, message["layout"], text=message["kind"] == "text"), message)

def transparent_layout_description(layout):
    parts = layout.split(",")
    what = "bytes" if parts[0] == "bytes" else ("bit 0" if parts[0] == "b1" else "bits 1-0")
    scans = {"rows": "rows from the top", "rows-bottom-up": "rows from the bottom",
             "columns": "columns"}
    chans = "gray" if parts[1] == "gray" else ",".join(parts[1])
    s = f"{what} of {chans} of the transparent pixels, {scans[parts[2]]}"
    if len(parts) > 3:
        s += ", MSB first" if parts[3] == "msb" else ", LSB first"
    return s

def transparent_message_summary(I, message, preview=60):
    """ One line describing a message found by transparent_messages() """
    data = transparent_message_data(I, message)
    where = f"{transparent_layout_description(message['layout'])}; layout {message['layout']}"
    if message["offset"]:
        where += f", after a header of {message['offset']} bytes"
    if message["kind"] != "text":
        return f"{message['kind']} ({len(data)} bytes; {where})"
    text = data.decode("utf-8", "replace")
    shown = text[:preview].replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    more = "..." if len(text) > preview else ""
    return f"text of {len(text)} characters ({where}): \"{shown}{more}\""

def transparency_check(I):
    """ Analysis of the transparent pixels and the alpha channel of an image
        read as HxWx2 or HxWx4. Returns None without alpha channel, or a dict
        with the number of "transparent" pixels, their "color" when it is
        constant, the statistics "noise" and "random" of their colors and
        "alpha" of the alpha channel (dicts of _prefix_scan(), each with
        "found"), the "messages" found in them, and "found" """
    C, A = split_alpha(I)
    if A is None:
        return None
    if C.ndim == 2:
        C = C[:,:,None]
    T = A == 0
    n = int(np.count_nonzero(T))
    r = {"transparent": n, "pixels": int(A.size), "color": None}
    colors = C[T]
    if n and np.all(colors == colors[0]):
        r["color"] = tuple(int(v) for v in colors[0])
        stats = {"noise": dict(value=0.0, order=None, pixels=0),
                 "random": dict(value=0.0, order=None, pixels=0)}
    else:
        stats = _prefix_scan(T, *_noise_maps(C, T))
    r["noise"], r["random"] = stats["noise"], stats["random"]
    r["noise"]["found"] = r["noise"]["value"] >= TRANSPARENT_NOISE
    r["random"]["found"] = r["random"]["value"] >= TRANSPARENT_RANDOM
    full = np.ones(A.shape, bool)
    r["alpha"] = _prefix_scan(full, *_noise_maps(A, full))["noise"]
    r["alpha"]["found"] = r["alpha"]["value"] >= ALPHA_NOISE
    r["messages"] = transparent_messages(I)
    r["found"] = bool(r["noise"]["found"] or r["random"]["found"] or r["alpha"]["found"]
                      or r["messages"])
    return r

def transparency_messages(r):
    """ Lines describing the result of transparency_check() """
    scans = {"rows": "rows from the top", "rows-bottom-up": "rows from the bottom",
             "columns": "columns from the left"}
    def where(s, what):
        return f"first {s['pixels']} {what} ({scans[s['order']]}), statistic {s['value']:.3f}"
    lines = []
    if r["transparent"] == 0:
        lines.append("No transparent pixels")
    elif r["color"] is not None:
        lines.append(f"{r['transparent']} transparent pixels, all with the color {r['color']}")
    elif r["transparent"] < TRANSPARENT_MIN:
        lines.append(f"{r['transparent']} transparent pixels with several colors (too few to analyze)")
    if r["random"]["found"]:
        lines.append("Hidden data found: random bytes in the color of the transparent pixels ("
                     + where(r["random"], "transparent pixels") + ")")
    if r["noise"]["found"]:
        lines.append("Hidden data found: LSB noise in the color of the transparent pixels ("
                     + where(r["noise"], "transparent pixels") + ")")
    if (r["transparent"] >= TRANSPARENT_MIN and r["color"] is None
            and not r["random"]["found"] and not r["noise"]["found"]):
        lines.append(f"{r['transparent']} transparent pixels with several colors (some editors "
                     "keep the image there), without noise or random data")
    if r["alpha"]["found"]:
        lines.append("Hidden data found: LSB noise in the flat areas of the alpha channel ("
                     + where(r["alpha"], "pixels") + ")")
    else:
        lines.append("Alpha channel: no LSB noise found")
    return lines
# }}}

# {{{ jpeg_compatibility()
# JPEG compatibility attack. An uncompressed image (PNG, BMP...) made by
# decompressing a JPEG keeps the trace of the quantization: each 8x8 block
# of the luminance is exactly the inverse DCT of integer coefficients times
# the quantization table. Changing even one pixel after the decompression
# (an LSB message, for example) makes the block incompatible with any JPEG
# of that table. The attack finds the grid and the table, recompresses
# each block and checks if the decompressor gives back the same pixels.
#
# - J. Fridrich, M. Goljan and R. Du, "Steganalysis based on JPEG
#   compatibility", Proc. SPIE Multimedia Systems and Applications IV,
#   vol. 4518, pp. 275-280, 2001.
# - Z. Fan and R. L. de Queiroz, "Identification of bitmap compression
#   history: JPEG detection and quantizer estimation", IEEE Transactions on
#   Image Processing, 12(2), pp. 230-235, 2003.
# - J. Kodovský and J. Fridrich, "JPEG-compatibility steganalysis using
#   block-histogram of recompression artifacts", Information Hiding 2012,
#   LNCS 7692, pp. 78-93.
# - Independent JPEG Group, jidctint.c and jidctfst.c: the integer inverse
#   DCTs of libjpeg ("islow", the default of libjpeg and libjpeg-turbo, and
#   "ifast"), reproduced exactly; the float one is approximated.
#
# In color, the luminance computed from the decoded RGB differs from the
# integer luminance of the decoder by at most 0.5 (the decoder rounds R, G
# and B), so rounding it gives back the decoder's luminance. Blocks with
# pixels at 0 or 255 (clipped by the decoder) are not used. The rounding
# of the coefficients can be ambiguous, so the other rounding of the most
# doubtful ones is also tried (see _jpeg_check). A message only in the blue channel
# often does not change the rounded luminance.

JPEG_COMPAT_HISTORY = 0.2       # lattice score to say that the image comes from a JPEG
JPEG_COMPAT_HISTORY_CUSTOM = 0.5  # the same with a non-standard table, estimated per frequency
# Incompatible blocks to report hidden data, by decoder: the integer IDCT is
# reproduced exactly; the float one only approximately and the fast one
# changes the coefficient estimates more (see README-ATTACKS.md)
JPEG_COMPAT_THRESHOLD = {"libjpeg integer IDCT": 10, "libjpeg fast integer IDCT": 50,
                         "float IDCT": 20}
JPEG_COMPAT_MIN_DECIDABLE = 100
JPEG_COMPAT_AMBIGUOUS = 0.35
JPEG_COMPAT_AMBIGUOUS_MAX = 8
JPEG_COMPAT_SEARCH = 8
JPEG_COMPAT_REFINE = 2
JPEG_COMPAT_SEARCH_MAX = 0.5   # fraction of incompatible blocks above which there is no search
JPEG_COMPAT_CUSTOM_MIN = 10    # coefficients not quantized to 0 to estimate a step
JPEG_COMPAT_CUSTOM_FIT = 0.8   # their mean cos(2*pi*D/q)...
JPEG_COMPAT_CUSTOM_MANY = 50   # ...unless there are this many
JPEG_COMPAT_ZERO = 2           # |coefficient| below which a step can be unknown
JPEG_COMPAT_CUSTOM_CLOSE = 0.8 # other steps with this fraction of the best score...
JPEG_COMPAT_CUSTOM_ALTERNATIVES = 2  # ...are also tried, up to this many
_JPEG_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float).reshape(8, 8)
_DCT8 = np.array([[np.sqrt((1 if k == 0 else 2)/8)*np.cos((2*n+1)*k*np.pi/16)
                   for n in range(8)] for k in range(8)])
_AC = np.ones((8, 8), bool)
_AC[0, 0] = False

def ijg_quant_table(quality):
    """ Luminance table of libjpeg for a quality from 1 to 100 """
    s = 5000/quality if quality < 50 else 200-2*quality
    return np.clip(np.floor((_JPEG_STD_LUMA*s+50)/100), 1, 255)

def _blocks8(A, oy=0, ox=0):
    A = A[oy:, ox:]
    h, w = A.shape[0]//8*8, A.shape[1]//8*8
    return A[:h, :w].reshape(h//8, 8, w//8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)

def _dct8(B):
    return np.einsum("ij,njk,lk->nil", _DCT8, B-128, _DCT8)

def _descale(x, n):
    return (x + (1 << (n-1))) >> n

def _idct_islow_1d(v, shift):
    """ One pass of jidctint.c; v: the 8 inputs along the transformed axis """
    z1 = (v[2]+v[6])*4433                                   # FIX(0.541196100)
    t2 = z1 - v[6]*15137                                    # FIX(1.847759065)
    t3 = z1 + v[2]*6270                                     # FIX(0.765366865)
    t0 = (v[0]+v[4]) << 13
    t1 = (v[0]-v[4]) << 13
    t10, t13, t11, t12 = t0+t3, t0-t3, t1+t2, t1-t2
    o0, o1, o2, o3 = v[7], v[5], v[3], v[1]
    z1, z2, z3, z4 = o0+o3, o1+o2, o0+o2, o1+o3
    z5 = (z3+z4)*9633                                       # FIX(1.175875602)
    o0, o1, o2, o3 = o0*2446, o1*16819, o2*25172, o3*12299
    z1, z2 = z1*-7373, z2*-20995
    z3, z4 = z3*-16069 + z5, z4*-3196 + z5
    o0, o1, o2, o3 = o0+z1+z3, o1+z2+z4, o2+z2+z3, o3+z1+z4
    return [_descale(t10+o3, shift), _descale(t11+o2, shift), _descale(t12+o1, shift),
            _descale(t13+o0, shift), _descale(t13-o0, shift), _descale(t12-o1, shift),
            _descale(t11-o2, shift), _descale(t10-o3, shift)]

def _idct_islow(C, Q):
    """ Samples (N,8,8) of the coefficients C (N,8,8) and the table Q, as the
        integer inverse DCT of libjpeg ("islow") """
    X = (C*Q).astype(np.int64)
    W = np.stack(_idct_islow_1d([X[:, k, :] for k in range(8)], 11), axis=1)
    O = np.stack(_idct_islow_1d([W[:, :, k] for k in range(8)], 18), axis=2)
    return np.clip(O+128, 0, 255)

# Scale factors of the AAN algorithm, 14 bits (jddctmgr.c)
_AAN_SCALES = np.array([
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 22725, 31521, 29692, 26722, 22725, 17855, 12299, 6270,
    21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906, 19266, 26722, 25172, 22654, 19266, 15137, 10426, 5315,
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 12873, 17855, 16819, 15137, 12873, 10114, 6967, 3552,
    8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446, 4520, 6270, 5906, 5315, 4520, 3552, 2446, 1247],
    np.int64).reshape(8, 8)

def _idct_ifast_1d(v):
    """ One pass of jidctfst.c (libjpeg 6b; libjpeg-turbo gives the same) """
    mul = lambda x, c: (x*c) >> 8
    t10, t11 = v[0]+v[4], v[0]-v[4]
    t13 = v[2]+v[6]
    t12 = mul(v[2]-v[6], 362) - t13                         # FIX(1.414213562)
    t0, t3, t1, t2 = t10+t13, t10-t13, t11+t12, t11-t12
    z13, z10, z11, z12 = v[5]+v[3], v[5]-v[3], v[1]+v[7], v[1]-v[7]
    t7 = z11+z13
    t11 = mul(z11-z13, 362)
    z5 = mul(z10+z12, 473)                                  # FIX(1.847759065)
    t10 = mul(z12, 277) - z5                                # FIX(1.082392200)
    t12 = mul(z10, -669) + z5                               # FIX(2.613125930)
    t6 = t12-t7
    t5 = t11-t6
    t4 = t10+t5
    return [t0+t7, t1+t6, t2+t5, t3-t4, t3+t4, t2-t5, t1-t6, t0-t7]

def _idct_ifast(C, Q):
    """ Samples as the fast integer inverse DCT of libjpeg ("ifast") """
    q = (np.asarray(Q, np.int64)*_AAN_SCALES + (1 << 11)) >> 12
    X = C.astype(np.int64)*q
    W = np.stack(_idct_ifast_1d([X[:, k, :] for k in range(8)]), axis=1)
    O = np.stack(_idct_ifast_1d([W[:, :, k] for k in range(8)]), axis=2) >> 5
    return np.clip(O+128, 0, 255)

def _idct_float(C, Q):
    O = np.einsum("ji,njk,kl->nil", _DCT8, (C*Q).astype(np.float64), _DCT8)
    return np.clip(np.floor(O+128.5), 0, 255)

_JPEG_DECODERS = {"libjpeg integer IDCT": _idct_islow, "libjpeg fast integer IDCT": _idct_ifast,
                  "float IDCT": _idct_float}

def _jpeg_luminance(I):
    """ Integer luminance of the decoder and mask of the pixels not clipped """
    if I.ndim == 2:
        return I.astype(np.float64), (I > 0) & (I < 255)
    X = I[:, :, :3].astype(np.float64)
    Y = np.round(0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2])
    return Y, np.all((I[:,:,:3] > 0) & (I[:,:,:3] < 255), axis=2)

def _jpeg_grid_candidates(Y, sample=400, n=4):
    """ Offsets of the 8x8 grid with most high frequencies near 0, and (0,0) """
    hf = np.add.outer(np.arange(8), np.arange(8)) >= 8
    scores = []
    for oy in range(8):
        for ox in range(8):
            B = _blocks8(Y, oy, ox)
            B = B[np.linspace(0, len(B)-1, min(sample, len(B))).astype(int)]
            scores.append((np.mean(np.abs(_dct8(B)[:, hf]) < 0.6), oy, ox))
    best = [(oy, ox) for _, oy, ox in sorted(scores, reverse=True)[:n]]
    return best if (0, 0) in best else best+[(0, 0)]

def _lattice_score(D, Q, min_count=100):
    """ Mean of cos(2*pi*D/q) over the AC coefficients not quantized to 0:
        1 when they are multiples of the table, about 0 if they are not """
    Q = np.broadcast_to(Q, D.shape)
    m = (Q >= 2) & (np.abs(D) > Q/2) & _AC
    return float(np.mean(np.cos(2*np.pi*D[m]/Q[m]))) if m.sum() > min_count else 0.0

def _jpeg_table(D, custom):
    """ (table, description, score) estimated from the DCT coefficients: the
        best libjpeg table, or with custom=True a table estimated frequency
        by frequency """
    if not custom:
        scores = [_lattice_score(D, ijg_quant_table(q)) for q in range(30, 101)]
        q = int(np.argmax(scores))+30
        return ijg_quant_table(q), f"libjpeg quality {q}", scores[q-30], {}
    Q = np.ones((8, 8))
    alternatives = {}
    for u in range(8):
        for v in range(8):
            d = D[:, u, v]
            best = (-1.0, np.nan)          # step unknown
            if not np.any(np.abs(d) > JPEG_COMPAT_ZERO):
                best = (1.0, 2*int(np.ceil(np.abs(d).max()))+2)   # all quantized to 0
            scored = []
            for c in range(2, 129):
                m = np.abs(d) > c/2
                n = m.sum()
                if n >= JPEG_COMPAT_CUSTOM_MIN:
                    s = np.mean(np.cos(2*np.pi*d[m]/c))
                    if s >= JPEG_COMPAT_CUSTOM_FIT or n >= JPEG_COMPAT_CUSTOM_MANY:
                        scored.append((s, c))
                        if s >= best[0]:
                            best = (s, c)
            Q[u, v] = best[1]
            # Steps almost as good, decided later by the compatible blocks
            close = sorted((x for x in scored if x[1] != best[1] and x[0] >= JPEG_COMPAT_CUSTOM_CLOSE*best[0]),
                           reverse=True)[:JPEG_COMPAT_CUSTOM_ALTERNATIVES]
            if close and best[0] > 0:
                alternatives[(u, v)] = [c for _, c in close]
    return Q, "non-standard table", _lattice_score(D, np.nan_to_num(Q, nan=1.0)), alternatives

def _jpeg_coefficients(B, D, Q, idct, iterations=JPEG_COMPAT_REFINE):
    """ Quantized coefficients that the decoder would turn into the blocks B
        (DCT D), and whether it does: the rounding of D/Q, corrected with the
        DCT of what the decoder gives back (the fast integer IDCT of libjpeg
        moves the samples more than the rounding) """
    C = np.round(D/Q)
    comp = np.all(idct(C, Q) == B, axis=(1,2))
    for _ in range(iterations):
        bad = ~comp
        if not bad.any():
            break
        C[bad] += np.round(_dct8(B[bad]-idct(C[bad], Q)+128)/Q)
        comp[bad] = np.all(idct(C[bad], Q) == B[bad], axis=(1,2))
    return C, comp

def _jpeg_check(B, Q, idct):
    """ (compatible, decidable) per block. In an incompatible block the
        JPEG_COMPAT_SEARCH coefficients farthest from their rounding are also
        tried with the other rounding (in smooth blocks the rounding of the
        pixels moves the low frequencies more than half a step). A block is
        not decidable with more than JPEG_COMPAT_AMBIGUOUS_MAX coefficients
        near the middle of two steps, or with a coefficient that is not 0
        where the step is unknown (NaN in Q). With more than
        JPEG_COMPAT_SEARCH_MAX of the blocks incompatible (in covers, at most
        14% before the search) the search is skipped and the count is an
        upper bound """
    D = _dct8(B)
    unknown = np.isnan(Q)
    Q = np.where(unknown, 2*np.abs(D).max()+2, Q)   # steps not estimated: quantized to 0
    R = D/Q
    C, comp = _jpeg_coefficients(B, D, Q, idct)
    frac = (R-C).reshape(len(B), 64)
    decid = comp | ((np.abs(frac) > JPEG_COMPAT_AMBIGUOUS).sum(axis=1) <= JPEG_COMPAT_AMBIGUOUS_MAX)
    decid &= ~np.any(unknown & (np.abs(D) > JPEG_COMPAT_ZERO), axis=(1,2))
    k = JPEG_COMPAT_SEARCH
    combos = (np.arange(1, 2**k)[:, None] >> np.arange(k)) & 1
    if np.mean(~comp) > JPEG_COMPAT_SEARCH_MAX:
        return comp, decid      # clearly modified: the search would not change the verdict
    for i in np.flatnonzero(~comp & decid):
        idx = np.argsort(-np.abs(frac[i]))[:k]
        Cs = np.repeat(C[i].reshape(1, 64), len(combos), axis=0)
        Cs[:, idx] += combos*np.sign(frac[i, idx])
        if np.any(np.all(idct(Cs.reshape(-1, 8, 8), Q) == B[i], axis=(1,2))):
            comp[i] = True
    return comp, decid

def jpeg_compatibility(I, synthetic=True):
    """ JPEG compatibility attack on an uncompressed image (HxW or HxWxC).
        Returns a dict: 'verdict' ("stego", "cover", "no-jpeg" if the image
        does not come from a JPEG, "quality-too-high", "too-few-blocks" or,
        with synthetic, "synthetic" for a synthetic image, see
        is_synthetic()), 'table' (description of the quantization table),
        'score' (lattice score), 'grid' (offset), 'decoder', 'blocks'
        (decidable blocks) and 'incompatible' (incompatible blocks) """
    r = {"verdict": "no-jpeg", "table": None, "score": 0.0, "grid": (0, 0),
         "decoder": None, "blocks": 0, "incompatible": 0}
    if synthetic and is_synthetic(I):
        r["verdict"] = "synthetic"
        return r
    Y, ok = _jpeg_luminance(I)
    best = None
    for oy, ox in _jpeg_grid_candidates(Y):
        Bo = _blocks8(Y, oy, ox)
        Bo = Bo[_blocks8(ok.astype(float), oy, ox).min(axis=(1,2)) > 0]
        if len(Bo) < JPEG_COMPAT_MIN_DECIDABLE:
            continue
        D = _dct8(Bo[np.linspace(0, len(Bo)-1, min(1000, len(Bo))).astype(int)])
        t = _jpeg_table(D, custom=False)
        if best is None or t[2] > best[1][2]:
            best = ((oy, ox), t, Bo, D)
    if best is None:
        r["verdict"] = "too-few-blocks"
        return r
    r["grid"], ijg, B, D = best
    # The libjpeg table or one estimated per frequency (cameras, other
    # encoders), and the decoder: those that make more blocks compatible
    S = B[np.linspace(0, len(B)-1, min(300, len(B))).astype(int)]
    fits = []
    DS = _dct8(S)
    count = lambda Q, idct: _jpeg_coefficients(S, DS, np.where(np.isnan(Q), 1e6, Q), idct)[1].sum()
    for Q, name, score, alternatives in [ijg, _jpeg_table(_dct8(B), custom=True)]:
        if score < (JPEG_COMPAT_HISTORY if name.startswith("libjpeg") else JPEG_COMPAT_HISTORY_CUSTOM):
            continue
        for dec, idct in _JPEG_DECODERS.items():
            fits.append((count(Q, idct), score, Q, name, dec, alternatives))
    if not fits:
        r["score"] = ijg[2]
        return r
    # The most compatible blocks; on a tie, the libjpeg table
    n, r["score"], Q, r["table"], r["decoder"], alternatives = max(
        fits, key=lambda f: (f[0], f[3].startswith("libjpeg"), f[1]))
    idct = _JPEG_DECODERS[r["decoder"]]
    for (u, v), steps in sorted(alternatives.items()):
        for c in steps:
            Qc = Q.copy()
            Qc[u, v] = c
            nc = count(Qc, idct)
            if nc > n:
                Q, n = Qc, nc
    if np.nanmin(Q) < 2:
        r["verdict"] = "quality-too-high"
        return r
    comp, decid = _jpeg_check(B, Q, _JPEG_DECODERS[r["decoder"]])
    r["blocks"], r["incompatible"] = int(decid.sum()), int((~comp & decid).sum())
    if r["blocks"] < JPEG_COMPAT_MIN_DECIDABLE:
        r["verdict"] = "too-few-blocks"
    elif r["incompatible"] >= JPEG_COMPAT_THRESHOLD[r["decoder"]]:
        r["verdict"] = "stego"
    else:
        r["verdict"] = "cover"
    return r
# }}}

# {{{ QIM
# Detection of robust embedding with quantization index modulation (QIM) and
# similar schemes (see stegosim.py). QIM moves the coefficients that carry
# a bit (8x8 DCT or wavelet) to the lattice (delta/2)*Z, so their values
# modulo T = delta/2 concentrate: the mean of exp(2*pi*i*x/T) has a modulus
# R close to 1. The lattice only exists in the grid where the image was
# embedded, so the same R measured in a grid shifted by half a block is the
# reference of the image without the lattice. A crop of the stego moves that
# grid: the offset of the 8x8 grid (0 to 7 pixels in each direction) is the
# one with the largest difference, in a sample of the blocks, and the DCT
# uses it when its lattice is stronger than the one of the grid of the
# image. The wavelet does the same with its grid (4 pixels at level 2, 8 at
# level 3). The traces of a JPEG (DC and chroma) are looked for in the grid
# of the image and in the one of the DCT, and the JPEG compatibility attack
# uses the one where they are strongest. The score is the largest
# difference, over coefficient positions and periods T, times the square
# root of the number of coefficients (the noise of R is about 1/sqrt(N)).
# The dithered variants (dither modulation, DC-QIM, STDM) leave no lattice,
# but their noise also lowers R in the shifted grid, so they raise the score
# less, mostly through coefficients near 0 (with a long period, values near
# 0 look like a lattice). A lattice of plain QIM is told apart because it
# also holds away from 0: the same dR, only with the coefficients of
# |x| >= 0.75*T, which QIM moves to +-T, +-2T... and the dithered variants
# do not, as a z (dR times the square root of their number). In the wavelet
# it is also measured in HL and LH together, which doubles the coefficients
# of a message spread over both, and
# this lattice away from 0 is required for the verdict: photographs of some
# cameras have a structure aligned with the grid of the wavelet that raises
# the score without any lattice.
# An image decompressed from a JPEG has a lattice in the 8x8 DCT too. It is
# told apart by two lattices the QIM simulators do not make: the one of the
# DC coefficient (not used to embed) and, in a color image, the ones of the
# chroma Cb and Cr (the simulators only change the luminance), in the 8x8
# grid or, for 4:2:0, in the 16x16 one. The DC alone is not enough: above
# quality 95 its step is 1, which the rounding to pixels erases, while the
# steps of the high frequencies of the luminance still leave a lattice. A
# JPEG gets no verdict and the JPEG compatibility attack, which detects any
# change after the decompression, is the one to use. If that attack finds
# no JPEG in the luminance (QIM changed it too much), the image has traces
# of a JPEG that its luminance no longer fits, and with a lattice in the 8x8
# DCT the verdict is stego. In the wavelet the quantization of the JPEG
# itself leaves a lattice with delta 6-9 in the grid of 4 pixels, so there
# delta must be 10 or more. A
# grayscale JPEG of quality above 95 is not recognized.

# T = delta/2. Steps below 6 are not searched: they do not survive even a
# mild change of the image, and small periods give false positives with
# images that have a structure of 2 or 4 pixels (resized, demosaicked).
QIM_PERIODS = np.arange(3.0, 32.01, 0.25)
QIM_MAX_COEFFICIENTS = 16384                # per position (sampled above)
QIM_THRESHOLD = 6.0                         # score of the verdict
QIM_WAVELET_PERIODS = QIM_PERIODS[::2]      # the wavelet is searched with steps of 1
QIM_LATTICE_THRESHOLD = 5.0                 # z of the lattice away from 0 (plain QIM)
QIM_WAVELET_THRESHOLD = 7.0                 # the same, verdict in the wavelet
QIM_DC_PERIODS = np.arange(1.0, 16.01, 0.25)  # steps of the DC of a JPEG
QIM_JPEG_DC = 6.0                           # z of the DC lattice: comes from a JPEG
QIM_JPEG_CHROMA = 8.0                       # z of the chroma lattice: comes from a JPEG
QIM_JPEG_WAVELET_DELTA = 10.0               # wavelet of a JPEG: its own lattice has delta 6-9
QIM_LATTICE_FAR = 0.75                      # "away from 0": |x| >= this times T
QIM_LATTICE_MIN = 50                        # coefficients needed away from 0
QIM_JPEG_PERIODS = range(2, 9)              # T = delta/2 in quantization steps
QIM_JPEG_THRESHOLD = 6.0                    # z of the comb of the histogram
QIM_GRID_SAMPLE = 256                       # blocks used to find the grid of a crop
QIM_GRID_PERIODS = np.arange(3.0, 32.01, 1.0)
QIM_GRID_WAVELET_SAMPLE = 4096              # coefficients used to find the grid of the wavelet

def _qim_luminance(I):
    """ Luminance as float (ITU-R BT.601); the simulators change it and add
        the change to R, G and B """
    if I.ndim == 2:
        return I.astype(np.float64)
    if I.shape[2] < 3:
        return I[:, :, 0].astype(np.float64)
    X = I[:, :, :3].astype(np.float64)
    return 0.299*X[:,:,0] + 0.587*X[:,:,1] + 0.114*X[:,:,2]

def _qim_sample(X):
    """ At most QIM_MAX_COEFFICIENTS rows, evenly spread """
    if X.shape[0] <= QIM_MAX_COEFFICIENTS:
        return X
    return X[np.linspace(0, X.shape[0]-1, QIM_MAX_COEFFICIENTS).astype(int)]

def _qim_lattice(X, periods=QIM_PERIODS):
    """ X (N, positions): R of exp(2*pi*i*x/T) for each position and period,
        array (positions, periods) """
    X = X.astype(np.float32)
    R = np.empty((X.shape[1], len(periods)), np.float32)
    for k in range(0, len(periods), 16):
        T = np.asarray(periods[k:k+16], dtype=np.float32)
        ang = (2*np.pi)*X[:, :, None]/T[None, None, :]
        R[:, k:k+16] = np.hypot(np.cos(ang).mean(axis=0), np.sin(ang).mean(axis=0))
    return R

def _qim_far_z(a, s, T):
    """ z of the lattice with period T of the coefficients away from 0:
        dR (aligned minus shifted) times the square root of their number,
        for each position """
    out = np.zeros(a.shape[1])
    for i in range(a.shape[1]):
        R, n = [], []
        for X in (a[:, i], s[:, i]):
            X = X[np.abs(X) >= QIM_LATTICE_FAR*T]
            if X.size < QIM_LATTICE_MIN:
                R = None
                break
            R.append(abs(np.exp(2j*np.pi*X/T).mean()))
            n.append(X.size)
        if R:
            out[i] = (R[0] - R[1])*np.sqrt(min(n))
    return out

def _qim_wavelet_bands(Z, level):
    """ HL, LH and HH of the Haar wavelet of Z at level, (N, 3) """
    h, w = Z.shape[0] >> level << level, Z.shape[1] >> level << level
    LL = Z[:h, :w]
    for _ in range(level):
        LL, HL, LH, HH = stegosim.haar2(LL)
    return np.stack([HL.reshape(-1), LH.reshape(-1), HH.reshape(-1)], axis=1)

def _qim_grid_offset(Y, level=None):
    """ Offset (dy, dx) of the grid with the strongest lattice, from a
        sample of the coefficients: the lattice of that grid minus the one
        of each grid shifted by half a block (down, right or both), the
        smallest of the three. The grid is the 8x8 one of the DCT or, with
        level, the one of the Haar wavelet at that level (2**level pixels).
        A crop of the stego moves the grid of the embedding; without a crop
        it is (0, 0) """
    if level is None:
        period, sample = 8, QIM_GRID_SAMPLE
        coefficients = lambda Z: stegosim.block_dct(Z).reshape(-1, 64)[:, 1:]
    else:
        period, sample = 2**level, QIM_GRID_WAVELET_SAMPLE
        coefficients = lambda Z: _qim_wavelet_bands(Z, level)
    if min(Y.shape) < 4*period:
        return (0, 0)
    R = {}
    for dy in range(period):
        for dx in range(period):
            X = coefficients(Y[dy:, dx:])
            X = X[np.linspace(0, X.shape[0]-1, min(sample, X.shape[0])).astype(int)]
            R[(dy, dx)] = _qim_lattice(X, QIM_GRID_PERIODS)
    h = period//2
    half = ((h, 0), (0, h), (h, h))
    d = {o: float(np.min([R[o] - R[((o[0]+y) % period, (o[1]+x) % period)] for y, x in half], axis=0).max())
         for o in R}
    return max(d, key=d.get)

def _qim_wavelet_domain(Y, level, offset=(0, 0)):
    """ Name, names of the positions and the coefficients (N, 3) of the Haar
        wavelet at level in the grid at offset and in the one shifted by
        half its period """
    D = Y[offset[0]:, offset[1]:]
    shift = 2**(level-1)
    return (f"dwt{level}", [f"Haar level {level} {b}" for b in ("HL", "LH", "HH")],
            _qim_wavelet_bands(D, level), _qim_wavelet_bands(D[shift:, shift:], level))

def _qim_domains(Y, offset=(0, 0)):
    """ For each domain: name, names of its positions and the coefficients
        (N, positions) in the grid of the embedding and in the shifted one,
        all of them at offset """
    D = Y[offset[0]:, offset[1]:]
    a, s = stegosim.block_dct(D).reshape(-1, 64)[:, 1:], \
           stegosim.block_dct(D[4:, 4:]).reshape(-1, 64)[:, 1:]
    names = [f"DCT ({u},{v})" for u in range(8) for v in range(8)][1:]
    # Levels 2 and 3 only: level 1, shifted by one pixel, changes the phase of
    # the 2x2 color filter of the camera, which gives false positives
    return [("dct", names, a, s)] + [_qim_wavelet_domain(Y, level, offset) for level in (2, 3)]

def _qim_dc_z(Y):
    """ z of the lattice of the DC coefficient of the 8x8 blocks (aligned
        minus shifted grid). A JPEG quantizes the DC with its own step; the
        QIM simulators do not change it """
    a = _qim_sample(stegosim.block_dct(Y).reshape(-1, 64)[:, :1])
    s = _qim_sample(stegosim.block_dct(Y[4:, 4:]).reshape(-1, 64)[:, :1])
    d = (_qim_lattice(a, QIM_DC_PERIODS) - _qim_lattice(s, QIM_DC_PERIODS))[0]
    return float(d.max()*np.sqrt(min(a.shape[0], s.shape[0])))

def _qim_chroma_z(I):
    """ z of the lattice of Cb and Cr in the 8x8 DCT (aligned minus shifted
        grid), at full resolution and at half resolution (4:2:0). 0 for a
        grayscale image """
    if I.ndim < 3 or I.shape[2] < 3:
        return 0.0
    X = I[:, :, :3].astype(np.float64)
    cb = -0.168736*X[:,:,0] - 0.331264*X[:,:,1] + 0.5*X[:,:,2]
    cr = 0.5*X[:,:,0] - 0.418688*X[:,:,1] - 0.081312*X[:,:,2]
    z = 0.0
    for C in (cb, cr):
        h, w = C.shape[0]//2*2, C.shape[1]//2*2
        for D in (C, C[:h, :w].reshape(h//2, 2, w//2, 2).mean(axis=(1, 3))):
            if min(D.shape) < 16:
                continue
            a = _qim_sample(stegosim.block_dct(D).reshape(-1, 64))
            s = _qim_sample(stegosim.block_dct(D[4:, 4:]).reshape(-1, 64))
            d = _qim_lattice(a, QIM_DC_PERIODS) - _qim_lattice(s, QIM_DC_PERIODS)
            z = max(z, float(d.max()*np.sqrt(min(a.shape[0], s.shape[0]))))
    return z

def qim_check(I, synthetic=True):
    """ QIM attack on an uncompressed image (HxW or HxWxC). Returns a dict:
        'verdict' ("stego", "cover" or "jpeg" if the image comes from a JPEG),
        'scores' (score of each domain: "dct", "dwt2", "dwt3"), 'score' and
        'threshold' of the domain that exceeds its threshold the most,
        its 'domain', 'position' and 'delta' (2T), 'lattice' (True if it is
        a lattice of plain QIM, with the positions that share it in
        'positions'), 'offset' (dy, dx of the grid of that domain: the
        grid of the image or, if its lattice is stronger, the one found by
        _qim_grid_offset(), as in a crop), 'dc' and 'chroma' (z of the lattice of the DC coefficient and
        of the chroma) and 'jpeg' (result of jpeg_compatibility() for an
        image that comes from a JPEG). With synthetic, a synthetic image
        (is_synthetic()) gets the verdict "synthetic", without the rest """
    if synthetic and is_synthetic(I):
        return {"verdict": "synthetic", "score": 0.0}
    Y = _qim_luminance(I)

    def dct(offset):
        names, a, s = _qim_domains(Y, offset)[0][1:]
        a, s = _qim_sample(a), _qim_sample(s)
        dR = _qim_lattice(a) - _qim_lattice(s)
        p, t = np.unravel_index(np.argmax(dR), dR.shape)
        T = QIM_PERIODS[t]
        return float(dR[p, t]*np.sqrt(min(a.shape[0], s.shape[0]))), T, p, _qim_far_z(a, s, T), names

    def dwt(level, offset):
        names, a, s = _qim_wavelet_domain(Y, level, offset)[1:]
        a, s = _qim_sample(a), _qim_sample(s)
        # the lattice away from 0, at its best period, in each subband and
        # in HL and LH together (a message spread over both)
        def far(T):
            pair = _qim_far_z(a[:, :2].reshape(-1, 1), s[:, :2].reshape(-1, 1), T)
            return np.concatenate([_qim_far_z(a, s, T), pair])
        Z = np.stack([far(T) for T in QIM_WAVELET_PERIODS], axis=1)
        p, t = np.unravel_index(np.argmax(Z), Z.shape)
        return float(Z[p, t]), QIM_WAVELET_PERIODS[t], p, Z[:, t], names + [names[0] + "+LH"]

    # each domain in the grid of the image, or in the one found if its
    # lattice is stronger there (a crop)
    def grid(measure, level=None):
        offset, M = (0, 0), measure((0, 0))
        found = _qim_grid_offset(Y, level)
        if found != (0, 0):
            Mf = measure(found)
            if Mf[0] > M[0]:
                offset, M = found, Mf
        return offset, M

    domains = [("dct",) + grid(dct)] + \
              [(f"dwt{level}",) + grid(lambda o, level=level: dwt(level, o), level) for level in (2, 3)]
    dct_offset = domains[0][1]
    best, scores = None, {}
    for domain, offset, (score, T, p, z, names) in domains:
        scores[domain] = score
        threshold = QIM_THRESHOLD if domain == "dct" else QIM_WAVELET_THRESHOLD
        if best is None or score/threshold > best["score"]/best["threshold"]:
            peak = z > QIM_LATTICE_THRESHOLD
            best = {"score": score, "threshold": threshold, "domain": domain,
                    "position": names[p], "delta": float(2*T),
                    "lattice": bool(peak[p]),
                    "positions": [names[i] for i in np.flatnonzero(peak)],
                    "offset": offset}
    best["scores"] = scores
    # traces of a JPEG (DC and chroma) in the grid of the image and in the
    # one used by the DCT: the strongest one is the grid of the JPEG
    grids = [(0, 0)] if dct_offset == (0, 0) else [(0, 0), dct_offset]
    traces = [(_qim_dc_z(Y[o[0]:, o[1]:]), _qim_chroma_z(I[o[0]:, o[1]:]), o) for o in grids]
    dc, chroma, grid = max(traces, key=lambda t: max(t[0]/QIM_JPEG_DC, t[1]/QIM_JPEG_CHROMA))
    best["dc"], best["chroma"] = dc, chroma
    best["verdict"] = "stego" if best["score"] > best["threshold"] else "cover"
    best["jpeg"] = None
    if best["verdict"] == "stego" and (best["dc"] > QIM_JPEG_DC or best["chroma"] > QIM_JPEG_CHROMA):
        best["verdict"], best["jpeg"] = "jpeg", jpeg_compatibility(I[grid[0]:, grid[1]:], synthetic=False)
        # traces of a JPEG, but a luminance that fits no JPEG and a lattice in
        # its 8x8 DCT: it was changed after the decompression
        if best["jpeg"]["verdict"] == "no-jpeg" and \
           (best["domain"] == "dct" or best["delta"] >= QIM_JPEG_WAVELET_DELTA):
            best["verdict"] = "stego"
    return best

def qim_check_jpeg(path):
    """ QIM attack on the quantized luminance coefficients of a JPEG file: a
        lattice (delta/2)*Z in the coefficients of a frequency fills the
        histogram at the multiples of T = delta/2 and empties their
        neighbours. Returns a dict: 'verdict', 'score' (z of that comb at the
        best frequency and T), 'position', 'delta' (2T, in quantization
        steps) and 'positions' (frequencies with the same comb) """
    from aletheialib import octave_interface
    return qim_check_coefficients(np.asarray(octave_interface._jpeg_luma_many([path])[0]))

def qim_check_coefficients(C):
    """ qim_check_jpeg() on the luminance coefficients C, as read by
        jpeg_read (8x8 blocks in place) """
    B = stegosim.jpeg_blocks(C).reshape(-1, 64).astype(np.int64)
    names = [f"DCT ({u},{v})" for u in range(8) for v in range(8)]
    best = {"score": 0.0, "position": None, "delta": None, "positions": []}
    for T in QIM_JPEG_PERIODS:
        zs = np.zeros(64)
        for f in range(1, 64):
            c = B[:, f]
            c = c[c != 0]
            if c.size == 0:
                continue
            m = int(np.abs(c).max()) + 2
            h = np.bincount(c + m, minlength=2*m+1).astype(np.float64)
            k = np.array([k for k in range(-m+1, m) if k != 0 and k % T == 0])
            if k.size == 0:
                continue
            num, den = h[k+m].sum(), ((h[k-1+m] + h[k+1+m])/2).sum()
            zs[f] = (num-den)/np.sqrt(num+den+1)
        f = int(np.argmax(zs))
        if zs[f] > best["score"]:
            best = {"score": float(zs[f]), "position": names[f], "delta": 2*T,
                    "positions": [names[i] for i in np.flatnonzero(zs > QIM_JPEG_THRESHOLD)]}
    best["verdict"] = "stego" if best["score"] > QIM_JPEG_THRESHOLD else "cover"
    return best
# }}}


# {{{ synthetic_check()
# ±1 embedding (LSB matching and similar) in synthetic images: graphics,
# icons, drawings, diagrams and screenshots. They have flat areas of exactly
# one color, which a ±1 change breaks with isolated pixels that no rendering
# makes. First a gate that decides whether the image is synthetic with
# measures that a ±1 change barely moves (so a cover and its stego get the
# same decision), then the ±1 changes in the flat areas.
SYNTHETIC_MIN_PIXELS = 128*128   # opaque pixels
SYNTHETIC_MIN_EDGES = 50         # strong steps: without them there is no content
SYNTHETIC_COVERAGE = 0.9         # pixels in the 16 main ±1 color cubes (4 in gray)
SYNTHETIC_SHARP = 0.1            # strong steps with flat pixels at both sides
SYNTHETIC_SPAN = 40              # with the coverage: two main colors this far apart
SYNTHETIC_SPAN_MASS = 0.01       # main colors: cubes with 1% of the pixels or more
SYNTHETIC_SINGLE = 0.99          # one color: pixels in the main ±1 color cube
SYNTHETIC_FLAT = 0.6             # many flat colors: pixels in flat 5x5 windows
SYNTHETIC_FLAT_SHARP = 0.03      # with SYNTHETIC_FLAT: sharp steps, antialiased edges
SYNTHETIC_MIN_FLAT = 2000        # flat (or saturated) pixels of a channel
SYNTHETIC_THRESHOLDS = {"isolated": 0.012, "extrema": 0.025, "saturated": 0.03}

def _synthetic_planes(I):
    """ (pixels HxWxC int16, opaque mask) of an image read as HxW, HxWx2,
        HxWx3 or HxWx4. A color image with R=G=B is taken as gray. Only the
        fully opaque pixels are analyzed: the color of the partially
        transparent ones (antialiased borders) is not that of the drawing """
    C, A = split_alpha(I)
    C = np.asarray(C)
    if C.ndim == 2:
        C = C[:,:,None]
    C = C[:,:,:3]
    if C.shape[2] == 3 and np.array_equal(C[:,:,0], C[:,:,1]) and np.array_equal(C[:,:,1], C[:,:,2]):
        C = C[:,:,:1]
    mask = np.ones(C.shape[:2], bool) if A is None else (A == 255)
    return C.astype(np.int16), mask

def _synthetic_coverage(X, mask, k):
    """ Fraction of the opaque pixels in the k cubes of colors at distance
        ±1 (intervals of 3 levels in gray) that cover most of them, chosen
        one after the other (greedy), and the span: the largest difference
        (in some channel) between the centers of two of those cubes with
        SYNTHETIC_SPAN_MASS of the pixels or more. A dark or a smooth
        photograph (night, sky) can have its colors in a few cubes, but
        all of them close together """
    P = X[mask].astype(np.int64)
    if P.shape[1] == 1:
        keys = P[:,0]
        off = np.arange(-1, 2, dtype=np.int64)
    else:
        keys = (P[:,0] << 16) | (P[:,1] << 8) | P[:,2]
        o = np.arange(-1, 2)
        off = (o[:,None,None]*65536 + o[None,:,None]*256 + o[None,None,:]).ravel().astype(np.int64)
    u, cnt = np.unique(keys, return_counts=True)
    def look(q):
        i = np.minimum(np.searchsorted(u, q), len(u)-1)
        return i, u[i] == q
    rem = cnt.astype(np.int64)
    score = np.zeros(len(u), np.int64)
    for d in off:
        i, ok = look(u+d)
        score[ok] += rem[i[ok]]
    covered = 0
    main = []
    for _ in range(k):
        j = int(score.argmax())
        i, ok = look(u[j]+off)
        R = i[ok]
        R = R[rem[R] > 0]
        m = int(rem[R].sum())
        covered += m
        if m >= SYNTHETIC_SPAN_MASS*len(keys):
            c = int(u[j])
            main.append((c,) if P.shape[1] == 1 else (c >> 16, (c >> 8) & 255, c & 255))
        for r in R:
            i2, ok2 = look(u[r]+off)
            score[i2[ok2]] -= rem[r]
        rem[R] = 0
    span = max((max(abs(a-b) for a, b in zip(p, q)) for p in main for q in main), default=0)
    return covered / len(keys), span

def _synthetic_edges(X, mask):
    """ Strong steps (≥40 in some channel) between two opaque pixels, in
        rows and columns, and the fraction of them that are sharp: the
        pixels at both sides of the step are flat (difference ≤2) """
    strong = sharp = 0
    for A, M in ((X, mask), (X.transpose(1, 0, 2), mask.T)):
        d = np.abs(np.diff(A, axis=1)).max(axis=2)
        m4 = M[:,:-3] & M[:,1:-2] & M[:,2:-1] & M[:,3:]
        s = (d[:,1:-1] >= 40) & m4
        side = (d[:,:-2] <= 2) & (d[:,2:] <= 2)
        strong += int(s.sum())
        sharp += int((s & side).sum())
    return strong, sharp / max(strong, 1)

def _synthetic_pm1(x, valid):
    """ ±1 changes in the flat areas of a channel x. Flat: 5x5 windows of
        opaque pixels with a range ≤4.
        - isolated: pixels at ±1 from a 3x3 ring of exactly one value.
        - extrema: strict local extrema with a 3x3 range ≥2 (a +1 next to a
          -1), which rounding and dithering do not make.
        - saturated: in 5x5 windows with 254 and 255 (or 0 and 1), where
          LSB matching can only go to 254 (or 1), the pixels at 254 (or 1)
          with at most one 4-neighbour at the same value (scattered, not an
          area of that color). """
    ring = np.ones((3, 3), bool); ring[1, 1] = False
    mn5, mx5 = ndimage.minimum_filter(x, 5), ndimage.maximum_filter(x, 5)
    flat = valid & ((mx5-mn5) <= 4)
    nmax = ndimage.maximum_filter(x, footprint=ring, mode="nearest")
    nmin = ndimage.minimum_filter(x, footprint=ring, mode="nearest")
    r3 = np.maximum(nmax, x) - np.minimum(nmin, x)
    isolated = int((flat & (nmax == nmin) & (np.abs(x-nmax) == 1)).sum())
    extrema = int((flat & ((x > nmax) | (x < nmin)) & (r3 >= 2)).sum())
    win = valid & (((mn5 == 254) & (mx5 == 255)) | ((mn5 == 0) & (mx5 == 1)))
    u = (((x == 254) & (mn5 == 254)) | ((x == 1) & (mx5 == 1))).astype(np.int8)
    same = np.zeros_like(u)
    same[1:,:] += u[:-1,:]; same[:-1,:] += u[1:,:]
    same[:,1:] += u[:,:-1]; same[:,:-1] += u[:,1:]
    nflat, nsat = int(flat.sum()), int(win.sum())
    scattered = int((win & (u > 0) & (same <= 1)).sum())
    ok = nflat >= SYNTHETIC_MIN_FLAT
    oks = nsat >= SYNTHETIC_MIN_FLAT
    return {"flat": nflat, "saturated_pixels": nsat,
            "isolated": isolated/nflat if ok else None,
            "extrema": extrema/nflat if ok else None,
            "saturated": scattered/nsat if oks else None}

def _synthetic_flat(X, mask):
    """ Fraction of the opaque pixels (with a 5x5 window of opaque pixels)
        whose 5x5 window has a range ≤4 in every channel: flat areas, which
        a ±1 change keeps flat """
    valid = ndimage.minimum_filter(mask.astype(np.uint8), 5, mode="constant") > 0
    if not valid.any():
        return 0.0
    flat = valid.copy()
    for c in range(X.shape[2]):
        x = X[:,:,c]
        flat &= (ndimage.maximum_filter(x, 5) - ndimage.minimum_filter(x, 5)) <= 4
    return float(flat.sum() / valid.sum())

def _synthetic_alpha_edges(A):
    """ Strong steps (≥40) of the alpha channel, in rows and columns """
    if A is None:
        return 0
    A = np.asarray(A).astype(np.int16)
    return int((np.abs(np.diff(A, axis=0)) >= 40).sum() + (np.abs(np.diff(A, axis=1)) >= 40).sum())

def _synthetic_gate(X, mask, A=None):
    """ Whether the image is synthetic: a dict with 'pixels', 'edges',
        'sharp', 'coverage' and 'verdict' ("too-small", "not-synthetic", or
        None if it is synthetic). A is the alpha channel, or None: a drawing
        of a single color with its shape only in the alpha channel (a
        silhouette, a black emoji) has no steps in the color, but its
        opaque pixels are all of one color, which no photograph is """
    gray = X.shape[2] == 1
    r = {"channels": "gray" if gray else "RGB"[:X.shape[2]], "pixels": int(mask.sum()), "verdict": None}
    if r["pixels"] < SYNTHETIC_MIN_PIXELS:
        r["verdict"] = "too-small"
        return r
    r["edges"], r["sharp"] = _synthetic_edges(X, mask)
    r["coverage"], r["span"] = _synthetic_coverage(X, mask, 4 if gray else 16)
    flat_colors = r["coverage"] >= SYNTHETIC_COVERAGE and r["span"] >= SYNTHETIC_SPAN
    if r["edges"] >= SYNTHETIC_MIN_EDGES and (flat_colors or r["sharp"] >= SYNTHETIC_SHARP):
        return r
    # Many flat colors with antialiased edges (more colors than the cubes
    # of the coverage, steps spread over 2 or 3 pixels)
    if r["edges"] >= SYNTHETIC_MIN_EDGES and r["sharp"] >= SYNTHETIC_FLAT_SHARP \
            and r["span"] >= SYNTHETIC_SPAN:
        r["flat"] = _synthetic_flat(X, mask)
        if r["flat"] >= SYNTHETIC_FLAT:
            return r
    if A is not None and _synthetic_alpha_edges(A) >= SYNTHETIC_MIN_EDGES \
            and _synthetic_coverage(X, mask, 1)[0] >= SYNTHETIC_SINGLE:
        r["single_color"] = True
        return r
    r["verdict"] = "not-synthetic"
    return r

def is_synthetic(I):
    """ True if synthetic_check() takes the image (HxW, HxWx2, HxWx3 or
        HxWx4, 8 bits) as synthetic: flat colors with sharp edges. The
        attacks built for photographs (qim_check, jpeg_compatibility) give
        no verdict on them: the same edge between the same two colors
        repeats many times at the same position of a block, so their
        coefficients take a few values repeated hundreds of times, not the
        continuous values the statistics of those attacks assume """
    if np.asarray(split_alpha(I)[0]).dtype != np.uint8:
        return False
    return _synthetic_gate(*_synthetic_planes(I), split_alpha(I)[1])["verdict"] is None

def synthetic_check(I):
    """ ±1 embedding (LSB matching, and adaptive schemes such as HILL or
        S-UNIWARD at high payloads) in a synthetic image, read as HxW,
        HxWx2, HxWx3 or HxWx4 with 8 bits. Verdicts:
        - "not-8-bit", "too-small": not analyzed.
        - "not-synthetic": no verdict (photographs and other natural images).
        - "few-flat": synthetic, but too few flat areas.
        - "stego" or "cover".
        Each channel is measured apart (embedding in a single channel), and
        the measure most above its threshold is reported. """
    C, _ = split_alpha(I)
    if np.asarray(C).dtype != np.uint8:
        return {"verdict": "not-8-bit"}
    X, mask = _synthetic_planes(I)
    gray = X.shape[2] == 1
    r = _synthetic_gate(X, mask, split_alpha(I)[1])
    if r["verdict"] is not None:
        return r
    valid = ndimage.minimum_filter(mask.astype(np.uint8), 5, mode="constant") > 0
    best = None
    measured = False
    for c in range(X.shape[2]):
        m = _synthetic_pm1(X[:,:,c], valid)
        for name, t in SYNTHETIC_THRESHOLDS.items():
            if m[name] is None:
                continue
            measured = True
            if best is None or m[name]/t > best["value"]/best["threshold"]:
                best = {"measure": name, "channel": r["channels"] if gray else "RGB"[c],
                        "value": m[name], "threshold": t}
    if not measured:
        r["verdict"] = "few-flat"
        return r
    r.update(best)
    r["verdict"] = "stego" if best["value"] >= best["threshold"] else "cover"
    return r

def synthetic_check_message(r):
    """ One line describing the result of synthetic_check() """
    v = r["verdict"]
    if v == "not-8-bit":
        return "Not checked: only images with 8 bits per channel"
    if v == "too-small":
        return f"No verdict: too few fully opaque pixels ({r['pixels']}, at least {SYNTHETIC_MIN_PIXELS})"
    if v == "not-synthetic":
        return "No verdict: not a synthetic image (no flat colors with sharp edges)"
    if v == "few-flat":
        return "No verdict: synthetic image, but with too few flat areas"
    what = {"isolated": "isolated pixels at ±1 in flat areas",
            "extrema": "local extrema at ±1 in flat areas",
            "saturated": "scattered pixels at 254 (or 1) in areas at 255 (or 0)"}[r["measure"]]
    ch = "" if r["channel"] == "gray" else f", channel {r['channel']}"
    stat = f"{100*r['value']:.2f}% {what}{ch}; threshold {100*r['threshold']:.1f}%"
    if v == "stego":
        return f"Hidden data found: synthetic image with ±1 changes in its flat areas, as LSB matching and other ±1 embedding leave ({stat})"
    return f"No hidden data found: synthetic image ({stat})"
# }}}
