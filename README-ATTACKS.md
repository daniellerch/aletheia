# Attacks: measured performance

This page reports how well the attacks of Aletheia that do not use trained
models work: the structural attacks on LSB replacement, the calibration
attack on F5, the double JPEG compression detector, the checks for data
after the end of the image and in the metadata, the search for messages
written sequentially in the LSBs, the JPEG compatibility attack, the
detection of robust steganography (QIM), the search of data in the
transparent pixels and in the alpha channel, the detection of LSB
matching in synthetic images and the signatures of steganography tools.
The trained models are
documented in [README-MODELS](README-MODELS.md).

All the numbers were measured in December 2026 with the code of this
repository and the default thresholds of each command, unless stated
otherwise. They are a reference, not a guarantee: the results depend on the
images, and on images different from the ones used here they can be better
or worse.

Contents:

1. [Image sets](#image-sets)
2. [Structural attacks on LSB replacement](#structural-attacks-on-lsb-replacement)
3. [Calibration attack on F5](#calibration-attack-on-f5)
4. [Double JPEG compression](#double-jpeg-compression)
5. [Data after the end of the image and metadata](#data-after-the-end-of-the-image-and-metadata)
6. [Messages written sequentially in the LSBs](#messages-written-sequentially-in-the-lsbs)
7. [Sequential messages located by WS](#sequential-messages-located-by-ws)
8. [JPEG compatibility](#jpeg-compatibility)
9. [Robust steganography (QIM)](#robust-steganography-qim)
10. [Transparent pixels and alpha channel](#transparent-pixels-and-alpha-channel)
11. [LSB matching in synthetic images](#lsb-matching-in-synthetic-images)
12. [Signatures of steganography tools](#signatures-of-steganography-tools)
13. [Not measured](#not-measured)
14. [Reproducing the measurements](#reproducing-the-measurements)
15. [References](#references)


## Image sets

Sets for the structural attacks on LSB replacement, 1000 images each, all
512x512 and never compressed as JPEG unless stated otherwise:

| Set | Type | Description |
|-----|------|-------------|
| BOSSbase | Grayscale | Random sample (seed 0) of BOSSbase 1.01 [[1](#references)] |
| BOWS2 | Grayscale | Images 1 to 1000 of the BOWS2 originals [[9](#references)] |
| ALASKA2 TIFF | Grayscale | Images of ALASKA v2 [[3](#references)], TIFF 512 grayscale version |
| DIV2K | Color | 1000 random non-overlapping crops of the train and validation images of DIV2K [[2](#references)] |
| ALASKA2 JPEG | Color | Images of ALASKA v2, JPEG 512 color version (several qualities), decoded to PNG |
| CLIC mobile | Color | 1000 random non-overlapping crops of the mobile train and validation images of CLIC 2020 [[10](#references)] |
| CLIC professional | Color | The same with the professional images of CLIC 2020 |

The two ALASKA2 sets use different images. Other sets:

| Set | Images | Description |
|-----|--------|-------------|
| DIV2K-200 | 200 | Two 512x512 crops (center and top-left) of each of the 100 validation images of DIV2K, color (F5 and files) |
| ALASKA2 | 500 | Cover images of ALASKA2 from the test part of the split used to train the models of Aletheia (not used for training). JPEG with a single compression, quality 75 (168), 90 (170) and 95 (162) |

**Payload.** In LSB replacement and LSB matching, the payload is the
fraction of pixel values (of each channel) that carry a message bit, chosen
at random. In F5 it is the number of message bits per nonzero AC DCT
coefficient, as in `f5-sim`. F5 is the original Java implementation of
Westfeld.

**Metrics.** *FP* (false positives): percentage of covers reported as
stego. In the tables of the structural attacks, *Covers* is the percentage
of covers reported as cover (100 minus FP) and the other columns the
percentage of images with a message reported as stego (detection).


## Structural attacks on LSB replacement

Commands `spa`, `rs`, `ws` and `aump`. The `auto` command shows the payload
estimated by WS when the verdict finds hidden data.

WS is the weighted stego-image attack with moderated weights [[7, 8](#references)],
implemented in Python. It leaves out the pixels whose 3x3 neighbourhood
contains a value of the pairs 0-1 or 254-255: in saturated areas the
prediction of the pixel is biased and WS overestimates the payload. The
pairs, not only 0 and 255, are used so that LSB replacement does not change
which pixels are left out. If less than 5% of the pixels remain, the
estimate is 0. AUMP [[11](#references)] skips the blocks with saturated
pixels.

**Verdict** (`ws`, `spa`, `rs`, `ws-score`, `auto`): the payload estimates of
the attack (WS in `auto`), confirmed by the AUMP statistic:

- Grayscale: hidden data if the estimate is at least 0.035 and the AUMP
  statistic at least 1.5, or if the estimate is at least 0.08.
- Color: hidden data if the estimates of the three channels are at least
  0.02, or one of them is at least 0.30, and the AUMP statistic of some
  channel is at least 0.
- No verdict if any estimate is -0.10 or lower: the image does not fit the
  model of the attack.

With an explicit threshold (`ws <image> <threshold>`) the image is reported
as stego if any channel reaches it. `aump` uses a threshold of 3 on any
channel.

### Detection

Each set has the covers and, for each condition, the same images with a
message. The first four rows of each set report an image as stego if any
channel reaches the threshold of the attack (in grayscale there is a single
channel); the last one is the verdict above. "-": condition not measured on
that set.

| Set (images) | Attack | Threshold | Covers | LSBR 0.05 | LSBR 0.10 | LSBR 0.20 | LSBR 0.40 | Sequential 0.10 | Blue 0.10 | Blue 0.40 | LSBM 0.40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BOSSbase, grayscale (1000) | SPA | 0.05 | 93.7% | 58.8% | 99.1% | 100% | 100% | 95.3% | - | - | 11.1% |
| | RS | 0.05 | 96.8% | 43.1% | 99.1% | 100% | 100% | 95.9% | - | - | 8.1% |
| | WS | 0.05 | 98.5% | 65.6% | 99.6% | 100% | 100% | 94.2% | - | - | 1.2% |
| | AUMP | 3 | 97.7% | 85.7% | 96.8% | 99.6% | 100% | 90.9% | - | - | 1.0% |
| | **Verdict** | grayscale rule | **98.7%** | 92.8% | 99.7% | 100% | 100% | 94.1% | - | - | 1.3% |
| BOWS2, grayscale (1000) | SPA | 0.05 | 95.6% | 52.1% | 94.3% | 99.2% | 100% | 92.9% | - | - | 9.1% |
| | RS | 0.05 | 98.2% | 44.0% | 95.0% | 99.2% | 99.9% | 94.9% | - | - | 8.1% |
| | WS | 0.05 | 98.1% | 48.7% | 98.3% | 100% | 100% | 92.1% | - | - | 1.6% |
| | AUMP | 3 | 97.5% | 75.6% | 89.9% | 96.2% | 99.6% | 85.2% | - | - | 0.8% |
| | **Verdict** | grayscale rule | **98.7%** | 82.5% | 97.7% | 100% | 100% | 91.6% | - | - | 1.1% |
| ALASKA2 TIFF, grayscale (1000) | SPA | 0.05 | 92.1% | 52.5% | 94.3% | 99.2% | 100% | 89.4% | - | - | 7.0% |
| | RS | 0.05 | 96.8% | 41.0% | 96.8% | 99.4% | 100% | 92.6% | - | - | 3.4% |
| | WS | 0.05 | 97.8% | 54.3% | 96.0% | 99.0% | 99.9% | 92.0% | - | - | 1.7% |
| | AUMP | 3 | 98.2% | 61.6% | 81.9% | 95.0% | 98.9% | 77.7% | - | - | 0.8% |
| | **Verdict** | grayscale rule | **98.5%** | 75.6% | 94.6% | 99.2% | 99.9% | 90.7% | - | - | 1.4% |
| DIV2K, color (1000) | SPA | 0.05 | 61.1% | 94.8% | 99.9% | 100% | 100% | 98.1% | 99.6% | 100% | 42.5% |
| | RS | 0.05 | 67.3% | 88.1% | 100% | 100% | 100% | 97.8% | 99.0% | 100% | 35.5% |
| | WS | 0.05 | 93.0% | 87.6% | 100% | 100% | 100% | 96.1% | 99.3% | 100% | 6.3% |
| | AUMP | 3 | 94.3% | 79.2% | 92.8% | 98.8% | 99.9% | 86.1% | 84.4% | 98.5% | 3.2% |
| | **Verdict** | color rule | **98.6%** | 92.8% | 99.2% | 99.9% | 100% | 94.0% | 3.2% | 99.4% | 1.3% |
| ALASKA2 JPEG, color (1000) | SPA | 0.05 | 65.3% | 94.1% | 99.9% | 100% | 100% | 97.6% | 98.7% | 100% | 34.7% |
| | RS | 0.05 | 73.0% | 81.9% | 99.8% | 100% | 100% | 98.2% | 99.4% | 100% | 26.9% |
| | WS | 0.05 | 93.6% | 88.9% | 99.9% | 100% | 100% | 98.2% | 97.6% | 99.9% | 6.4% |
| | AUMP | 3 | 98.9% | 71.8% | 86.5% | 94.9% | 98.4% | 83.7% | 78.9% | 95.7% | 0.6% |
| | **Verdict** | color rule | **98.6%** | 86.7% | 95.3% | 98.7% | 99.6% | 93.9% | 3.2% | 96.8% | 1.0% |
| CLIC mobile, color (1000) | SPA | 0.05 | 58.3% | 96.9% | 100% | 100% | 100% | 98.9% | 99.4% | 100% | 45.1% |
| | RS | 0.05 | 67.8% | 92.4% | 100% | 100% | 100% | 99.2% | 99.8% | 100% | 37.7% |
| | WS | 0.05 | 94.9% | 87.6% | 99.8% | 99.8% | 99.8% | 96.8% | 99.2% | 99.7% | 6.5% |
| | AUMP | 3 | 97.4% | 82.5% | 93.4% | 98.3% | 99.6% | 88.5% | 87.4% | 98.2% | 1.5% |
| | **Verdict** | color rule | **99.3%** | 94.3% | 99.2% | 99.6% | 99.8% | 95.3% | 2.8% | 99.3% | 0.9% |
| CLIC professional, color (1000) | SPA | 0.05 | 67.9% | 90.9% | 99.9% | 100% | 100% | 97.5% | 98.8% | 100% | 34.0% |
| | RS | 0.05 | 73.5% | 81.4% | 99.9% | 100% | 100% | 97.8% | 99.1% | 100% | 29.2% |
| | WS | 0.05 | 91.3% | 86.8% | 100% | 100% | 100% | 95.3% | 99.2% | 100% | 8.6% |
| | AUMP | 3 | 93.5% | 77.0% | 93.3% | 98.7% | 99.7% | 87.1% | 85.8% | 98.4% | 3.7% |
| | **Verdict** | color rule | **99.0%** | 89.4% | 98.6% | 99.6% | 100% | 93.5% | 2.8% | 99.1% | 0.6% |

*Sequential*: the message in the first samples of the image, in raster
order (R, G, B of each pixel), as tools that hide it from the beginning.
*Blue*: the message only in the blue channel. The verdict rule gives no
verdict on 0.1-1.8% of the covers (counted above as covers).

**On color images a threshold on any channel gives many false positives**,
up to 42% with SPA and RS and 9% with WS. Natural color photographs, which
have been processed (demosaicing, resizing, compression), differ from
BOSSbase much more than the payload of a small message, and the bias of one
channel is enough for a false positive. The verdict asks for the three
channels to agree unless one of them is clearly high, and for AUMP to
confirm: AUMP rejects most of the false positives of WS, so the thresholds
of WS can be lower than with WS alone. In grayscale, WS alone from 0.08
detects the large messages that AUMP sees less clearly.

**How the rule was chosen.** For each attack (SPA, RS, WS, AUMP) and for
combinations (WS and AUMP, WS or AUMP, votes of 2 or 3 of the four
attacks), the thresholds that detect most of LSBR 0.05, LSBR 0.10 and
sequential 0.10 (and blue 0.40 in color) with at most 1.5% of false
positives on each set were searched. In color, no threshold of SPA, RS or
of the votes reaches 1.5% on all the sets; WS confirmed by AUMP detects
more than any single attack (LSBR 0.05: 91% on average, WS alone 77%, AUMP
alone 76%). Choosing the thresholds without one of the sets and measuring
them on it gives the same rule in 3 of the 4 color sets and in 2 of the 3
grayscale sets, and close results in the others (at most 2.1% of false
positives), so the rule is not tuned to these images. A small message in a
single channel (blue 0.10) is not detected: it is indistinguishable from
the bias of a cover channel. LSB matching is not detected, as expected:
these attacks are specific to LSB replacement.

### Payload estimation

Median estimated payload / mean absolute error, average of the channels,
on BOSSbase:

| Attack | LSBR 0.05 | LSBR 0.10 | LSBR 0.20 | LSBR 0.40 |
|--------|-----------|-----------|-----------|-----------|
| SPA    | 0.053 / 0.017 | 0.102 / 0.016 | 0.203 / 0.015 | 0.402 / 0.013 |
| RS     | 0.048 / 0.013 | 0.095 / 0.014 | 0.191 / 0.017 | 0.387 / 0.019 |
| WS     | 0.054 / 0.012 | 0.106 / 0.014 | 0.207 / 0.021 | 0.404 / 0.028 |
| AUMP   | 0.048 / 0.012 | 0.097 / 0.015 | 0.192 / 0.022 | 0.378 / 0.038 |

On the color sets WS is the most accurate: mean absolute error 0.008-0.013
with LSBR 0.05, against 0.037-0.058 of SPA and 0.028-0.100 of RS. AUMP
underestimates large payloads (median 0.34 for 0.40).


## Calibration attack on F5

Command `calibration` [[6](#references)], threshold 0.10 of beta (estimated
fraction of nonzero AC luminance coefficients modified by F5). The attack estimates and
compensates a previous JPEG compression: among the candidate first
qualities 50-100, it takes the one whose reference best explains the
histograms of the image, if it explains them clearly better than a single
compression (error below 0.8 times) and it is not within 2 of the quality of
the image.

300 ALASKA2 covers (qualities 75, 90 and 95):

| Images | Reported as F5 |
|--------|----------------|
| Covers, single compression | 4.0% |
| Covers recompressed with quality 80, no message | 6.0% |
| F5 keeping the quality of the cover (as `f5-sim`), payload 0.10 / 0.20 / 0.40 | 27.7% / 73.3% / 95.3% |
| F5 on the decoded cover, with its default quality 80, payload 0.10 / 0.20 / 0.40 | 20.7% / 68.7% / 97.3% |

DIV2K-200 (never compressed as JPEG), compressed by F5 with its
default quality 80:

| Images | Reported as F5 |
|--------|----------------|
| Covers compressed with quality 80, no message | 11.5% |
| F5, payload 0.10 / 0.20 / 0.40 | 28.5% / 68.3% / 93.0% |

On these images the false positives are higher than on ALASKA2, and the
calibration finds a double compression that does not exist in about a third
of them (without the correction: FP 15.0%, detection 39.5% / 80.9% /
99.5%).

Without the double compression correction, the covers recompressed with
quality 80 are reported as F5 in 40.3% of the cases; with it, in 6.0%. The
correction is always applied, not only when the double compression detector
(below) is positive: that detector does not see recompression to a lower
quality (95 to 80, 90 to 80), which the calibration does compensate.

### The F5 signature

The F5 tool of Westfeld writes the comment of the gd library with its own
Java encoder, whose file structure differs from that of gd (libjpeg).
`metadata-check` (and `auto`) report it: it was found in **all the 1800 F5
images** of this section (both ways of using F5, all payloads) and in **none
of the 1400 covers** (single compression and recompressed). It is the most
reliable way of detecting the F5 tool, but it does not detect nsF5 or
another implementation of F5, and a user can remove it by rewriting the
file with another encoder.

### Limitations

When F5 recompresses with the same quality as the cover, the calibration
can find a double compression that does not exist and underestimate beta,
so some of these images are missed.


## Double JPEG compression

Command `double-compression`, threshold 0.09. With a single compression,
the histogram of |coefficient| of each low-frequency DCT mode decreases
smoothly; a second compression with a different quantization step leaves
bumps and gaps in it [[4, 5](#references)]. The statistic is the sum of the increases of
that histogram (|coefficient| 1 to 15) divided by its total, the largest
over 8 low-frequency modes. When it detects a double compression, the first
quality is estimated with the references of the calibration attack.

500 ALASKA2 covers, single compression, and the same covers compressed again
with Pillow:

| First quality | Single compression (FP) | Again with 75 | 80 | 90 | 95 |
|---------------|-------------------------|---------------|----|----|----|
| 75 | 0.0% | 0.0% (same quality) | 98.2% | 100% | 100% |
| 90 | 0.0% | 6.5% | 33.5% | 0.0% (same quality) | 100% |
| 95 | 4.3% | 0.0% | 0.0% | 24.7% | 4.3% (same quality) |

The detector is reliable when the second compression has a similar or
higher quality than the first (75 to 80, as F5 does by default, or 75 to
90). It does not detect recompression with the same quality, nor with a
lower quality, which leave no bumps in the histograms. With a first quality
of 95 the statistic of single compressed images is higher (4.3% false
positives): a threshold depending on the quality would be better.

First quality estimated within 2 of the real one, on a third of the
detected images: 75 to 80, 100%; 75 to 95, 77%; 90 to 95, 76%; 95 to 90,
62%; 90 to 80, 61%; 75 to 90, 38% (median estimate 78).


## Data after the end of the image and metadata

Commands `eof-check` and `metadata-check` (also run by `auto`).

| Images | Checked | Data after the end | Camera data after the end | Metadata: hidden data indications | Metadata: suspicious |
|--------|---------|--------------------|---------------------------|-----------------------------------|----------------------|
| ALASKA2 (JPEG) | 500 | 0% | 0% | 0% | 0% |
| DIV2K-200 (PNG) | 200 | 0% | 0% | 0% | 0% |
| OpenMoji 17.0.0 [[20](#references)] (PNG) | 8990 | 0% | 0% | 0% | 0% |
| Noto Emoji v2.051 [[23](#references)] (PNG) | 3731 | 0% | 0% | 0% | 0% |
| FODB [[24](#references)] (JPEG of 27 phones, originals and shared in 5 social networks) | 23105 | 0% | 3.8% | 0% | 0% |
| Test images of Pillow 13.0.0 [[25](#references)] (JPEG, PNG, GIF) | 502 | 0.2% (1) | 0.2% (1) | 0% | 0.4% (2) |

Both commands are exact by construction for the cases they look for (a ZIP
after the image, or in a comment, is always found), so only their false
positives are measured. FODB has the photographs of the cameras of 27
phones, with their metadata, and the same photographs shared in Facebook,
Instagram, Telegram, Twitter and WhatsApp. The test images of Pillow include
damaged files on purpose: the data after the end is a JPEG with a broken
multi-picture header, and the suspicious images are a PNG with three text
chunks of 2 MB (made to test decompression limits) and a PNG with an unknown
chunk.

Some data that cameras and other programs write is recognized, so that it
is not reported:

- After the image: the additional images of a multi-picture file (MPF,
  gain maps), motion photos declared in the XMP metadata, the Samsung
  trailer (SEF), the Huawei trailer that ends with its own length and the
  tag `ctrace`, zero padding, and one or two bytes of whitespace or a line
  ending.
- In the metadata: the debug and tuning data that some phone cameras write
  in APP3 to APP8, by its magic bytes (Motorola `MMIMETA`, LG `stat1S`, and
  the fixed byte sequences of other cameras), APP segments with at least 80%
  of zero bytes (Samsung), the diagrams of draw.io (a whole diagram in an
  `mxfile` text chunk), the `caNv` chunk of 16 bytes of GNOME screenshots
  (canvas size and position) and the zeros that pad a text comment (as the
  Xing encoder writes it).

Without the camera data, 33% of the FODB originals (those of 9 of the 27
phones) gave a suspicious APP segment, and the Huawei P20 lite originals
gave data after the end. The versions shared in social networks gave
nothing.


## Messages written sequentially in the LSBs

Command `lsb-check` (also run by `auto`); `lsb-extract` saves the message.
Simple LSB tools write the message from the first pixel, often after a
header with its length. `lsb-check` reads the LSBs in each usual layout
(bit 0 or bits 1-0; channels R, G, B, RGB, BGR, and A, RGBA, BGRA with
alpha; rows from the top, rows from the bottom as stored in BMP files, or
columns; MSB or LSB first in the byte; and the format of stepic) and looks
for a file signature or a text at the start or after a header of up to 8
bytes. A text needs 16 characters with at least two spaces, or 32 without
them (base64, hex, keys), at least 8 different characters, at least 60% of
letters, digits and spaces, at most 30% of non-ASCII characters and no
character above 30%; a run of more than 3 equal letters or digits (the
pattern of a flat area) ends it. Finding a message is a proof, not a
suspicion, and it detects short messages that the structural attacks do
not see. It does not detect messages in pseudorandom positions (OpenStego,
OpenPuff, Steghide, the simulations of the previous sections) or encrypted
without a recognizable header.

| Images | Checked | With a message |
|--------|---------|----------------|
| The seven LSB sets: covers | 7000 | 0% |
| The seven LSB sets: LSBR 0.40 | 7000 | 0% |
| The seven LSB sets: sequential LSBR 0.10 (random message) | 7000 | 0% |
| Noto Emoji v2.051 [[23](#references)] (PNG) | 3731 | 0% |
| Test images of Pillow 13.0.0 [[25](#references)] (PNG, BMP, TIFF, PGM, PPM) | 438 | 0.2% (1) |

The test images of Pillow include unusual and damaged files on purpose. Its
only false positive is a synthetic texture made to test the DXT5 decoder.
OpenMoji is not in the table: its PNG images use a palette, which
`lsb-check` does not analyze.

Detection: 15 covers of each LSB set (105) and eight kinds of message, each
written in a random layout, with no header, a 4-byte big-endian length or a
3-byte little-endian length.

| Message | Detected | Recovered exactly | Recovered, with extra characters at the end |
|---------|----------|-------------------|---------------------------------------------|
| English text (59 characters) | 105/105 | 87/105 | 18/105 |
| Spanish text (63 characters) | 105/105 | 91/105 | 14/105 |
| 16 characters (`Attack at dawn!!`) | 105/105 | 88/105 | 17/105 |
| Credentials (41 characters) | 105/105 | 84/105 | 21/105 |
| Base64 (40 characters) | 105/105 | 83/105 | 22/105 |
| Hex (40 characters) | 105/105 | 87/105 | 18/105 |
| JSON (57 characters) | 105/105 | 94/105 | 11/105 |
| ZIP file | 105/105 | 105/105 | 0/105 |

Without a length, the text found goes on while the LSBs of the cover that
follow it look like text, usually a few characters. Real tools: the
messages (text, and a ZIP file with stego-lsb) of Stegano 3.0.0
(`lsb.hide`), stepic 0.5.0, stegpy 0.2.0 (2 bits, the default) and
stego-lsb 1.7.4 (1 and 2 bits, RGB and RGBA) are found and extracted
exactly.


## Sequential messages located by WS

Run by `ws` (and `ws-score`) together with the verdict of the whole image,
and by `auto`. A message written from the first pixel changes the LSBs of a
prefix of the image and nothing after it, and WS over the whole image
dilutes it: a message in 1% of the samples gives an estimate of about 0.01.
The WS terms of each pixel [[7, 8](#references)] (all its channels, the border predicted by
reflection) are accumulated in the scan orders of the tools (rows from the
top, rows from the bottom as stored in BMP files, columns), as the WS
residuals that locate the payload in [[16](#references)], and for every prefix the WS
estimate of the prefix is compared with that of the rest: a two-sample
statistic with the standard error of the sums of the WS terms. The prefix
where it peaks is the length of the message, a change point as in the
analysis of sequential embedding of [[17](#references)]. A message is reported when the
statistic reaches 6, the estimate of the prefix is between 0.5 and 1.5 (a
random message gives about 1, ASCII text about 0.6) and that of the rest is
within 0.1 of 0 (the statistic assumes independent WS terms, which the bias
of WS in dark or very noisy areas is not, and a message spread at random
over the image is not sequential). Unlike `lsb-check`, it does not need the
message to be text or a known file: it finds encrypted messages, but it
does not recover them.

False positives: all the covers of the seven LSB sets, and LSB replacement
of 0.40 at random positions (an image with hidden data, but not a
sequential message).

| Set | Covers | Found | LSBR 0.40 at random | Found |
|-----|--------|-------|---------------------|-------|
| BOSSbase | 1000 | 1 | 1000 | 15 |
| BOWS2 | 1000 | 0 | 1000 | 2 |
| ALASKA2 grayscale | 1000 | 0 | 1000 | 15 |
| DIV2K | 1000 | 0 | 1000 | 2 |
| ALASKA2 decompressed JPEG | 1000 | 0 | 1000 | 11 |
| CLIC mobile | 1000 | 0 | 1000 | 4 |
| CLIC professional | 1000 | 0 | 1000 | 12 |

The false positive of BOSSbase is an image with a smooth sky at the top,
where WS has a bias of about 0.57 that ends at the horizon.

Detection: 300 covers of each set with a random message written from the
first pixel in raster order (R, G, B of each pixel), as a fraction of the
samples. WS by prefixes / verdict of the whole image (WS confirmed by AUMP,
see above) / either of the two.

| Message | BOSSbase | BOWS2 | ALASKA2 gray | DIV2K | ALASKA2 JPEG | CLIC mobile | CLIC pro |
|---------|----------|-------|--------------|-------|--------------|-------------|----------|
| 0.001 | 16 / 1 / 17% | 15 / 1 / 16% | 10 / 1 / 11% | 25 / 1 / 26% | 26 / 1 / 28% | 36 / 0 / 36% | 30 / 1 / 31% |
| 0.002 | 36 / 1 / 37% | 39 / 1 / 40% | 19 / 1 / 20% | 37 / 1 / 38% | 39 / 1 / 41% | 51 / 0 / 51% | 41 / 1 / 42% |
| 0.005 | 84 / 1 / 84% | 80 / 2 / 80% | 51 / 1 / 52% | 81 / 2 / 82% | 74 / 1 / 75% | 92 / 0 / 92% | 81 / 1 / 82% |
| 0.01 | 92 / 4 / 92% | 87 / 5 / 87% | 67 / 2 / 68% | 90 / 4 / 91% | 81 / 2 / 82% | 96 / 3 / 96% | 91 / 5 / 92% |
| 0.02 | 95 / 19 / 95% | 91 / 22 / 92% | 78 / 7 / 80% | 96 / 23 / 96% | 88 / 16 / 89% | 97 / 17 / 97% | 97 / 19 / 98% |
| 0.05 | 98 / 85 / 98% | 96 / 82 / 96% | 90 / 65 / 93% | 98 / 77 / 98% | 93 / 80 / 95% | 98 / 88 / 98% | 98 / 79 / 100% |

A message of 0.005 is about 490 bytes in a 512x512 color image, and 160 in
a grayscale one. Estimated length divided by the true one (detected
messages, rows from the top): median 0.98 at 0.001 and 0.002 (10-90%:
0.43-1.06), and 1.00 from 0.005 (0.96-1.06 at 0.005, 0.99-1.01 at 0.05).
Missed messages lie in areas where WS has no signal (saturated or flat) or
in very noisy textures. It is not designed for a message in a single
channel of a color image (the three channels are added) or written in more
than one bit per sample.


## JPEG compatibility

Command `jpeg-compatibility` (also run by `auto`). Many PNG or BMP images
are decompressed JPEG. Each 8x8 block of their luminance is then exactly
what the decoder gives for some integer coefficients times the quantization
table, and a pixel changed after the decompression makes its block
incompatible with any JPEG [[12](#references)]. The attack finds the 8x8 grid (the image
can be cropped) and the table (a libjpeg table of quality 30 to 100, or one
estimated frequency by frequency, as cameras use [[13](#references)]), recompresses each
block and checks whether the decoder gives back exactly the same pixels. The
integer inverse DCTs of libjpeg (`islow`, the default of libjpeg and
libjpeg-turbo, and `ifast`) are reproduced exactly and the float one
approximately; the one that explains more blocks is used. In color, the
luminance computed from the decoded RGB differs from the integer luminance
of the decoder by at most 0.5, so rounding it gives it back. Blocks with
clipped pixels (0 or 255) are not used, and when the rounding of a
coefficient is doubtful the other rounding is also tried. Unlike the
classifier on block histograms of [[14](#references)], there is no training: a block is
compatible or not.

The verdict is "hidden data" from 10 incompatible blocks (20 with the float
inverse DCT and 50 with the fast integer one, which are not reproduced
exactly). It detects any change of the pixels after the decompression, also
LSB matching, HILL or S-UNIWARD and very short messages, but also an edit
of the image: the result says that the pixels were modified, not by what.
With qualities of 93 or more the table has steps of 1 and the rounding of
the coefficients is ambiguous, so there is no verdict; for qualities 99 and
100 the reverse JPEG compatibility attack [[15](#references)] would be needed (not
implemented).

ALASKA2 JPEG decompressed with libjpeg-turbo (the `alaskajpg` LSB set), % of
images reported as stego:

| Quality | Images | Verdict given | Covers | LSBR 0.05 | LSBR 0.10 | LSBM 0.40 | Sequential 0.10 | Blue 0.10 | Blue 0.40 |
|---------|--------|---------------|--------|-----------|-----------|-----------|-----------------|-----------|-----------|
| 85 or less | 390 | 99.5% | 0.0% | 99.5% | 99.5% | 99.5% | 99.2% | 97.2% | 98.2% |
| 86-92 | 197 | 97.0% | 0.0% | 97.0% | 97.0% | 97.0% | 96.4% | 96.4% | 97.0% |
| 93-100 | 413 | 0.0% | - | - | - | - | - | - | - |

Most covers have no incompatible block (the maximum was 5). The images
without a verdict among the 85 or less have their blocks clipped. Blue only
changes the rounded luminance in part of the pixels.

Other sets (covers / LSBR 0.05):

| Images | From a JPEG | Stego | Decoder found |
|--------|-------------|-------|---------------|
| 200 `alaskajpg` cropped by 1-7 rows and columns | 82.5% | 0.0% / 58.5% | integer, grid found in all |
| 200 ALASKA2 JPEG decompressed with the float inverse DCT | 82.5% | 0.0% / 58.5% | float (at most 14 incompatible blocks in covers) |
| 200 ALASKA2 JPEG decompressed with the fast integer inverse DCT | 81.0% | 0.0% / 58.5% | fast integer (at most 39) |
| 200 BOSSbase JPEG with a non-standard table (libjpeg quality 85 times a random factor 0.7-1.3 per frequency) | 100% | 0.0% / 100% | integer (at most 4) |
| The 6000 covers of the other LSB sets (never JPEG) | 0.08% | 0.08% | - |

The 58.5% are all the images with a verdict (the rest are of quality 93 or
more, whose JPEG history cannot be seen). The five images of the other sets
reported as coming from a JPEG are crops of two photographs of DIV2K and
CLIC professional that were saved as JPEG of quality 71 and edited
afterwards: the attack is right that the pixels were modified.

Synthetic images (graphics, icons, drawings, screenshots: see
[LSB matching in synthetic images](#lsb-matching-in-synthetic-images)) get
no verdict: their blocks of flat colors with straight edges look quantized
by some table, and without this test the attack takes 9.0% of 300 synthetic covers (150 of
OpenMoji and 150 of Noto Emoji, see that section) as JPEG modified
afterwards. A synthetic image that does come from a JPEG gets no
verdict either.


## Robust steganography (QIM)

Command `qim-check`. Robust steganography and watermarking hide the message
with quantization index modulation (QIM) [[18](#references)]: each bit moves a transform
coefficient to one of two interleaved lattices, delta*Z for 0 and
delta*Z + delta/2 for 1, so the message survives changes smaller than
delta/4. The variants measured are those of the simulators of Aletheia:

| Simulator | Domain | Scheme | Default delta |
|-----------|--------|--------|---------------|
| `qim-dct-sim` | 8x8 DCT of the luminance, 15 coefficients with 3 <= u+v <= 5 | Plain QIM | 16 |
| `qim-dct-dither-sim` | The same | Dither modulation [[18](#references)]: a secret dither shifts the lattices of each coefficient | 16 |
| `dc-qim-dct-sim` | The same | Distortion-compensated QIM [[18](#references)], scalar Costa scheme [[19](#references)]: dither and only a fraction alpha = 0.7 of the move | 16 |
| `stdm-dct-sim` | The same | Spread-transform dither modulation [[18](#references)]: one bit per block, on the projection of its 15 coefficients on a secret direction | 40 |
| `qim-dwt-sim` | Haar wavelet of the luminance, level 2, HL and LH | Plain QIM | 16 |
| `qim-jpeg-sim`, `qim-jpeg-dither-sim`, `dc-qim-jpeg-sim`, `stdm-jpeg-sim` | Quantized luminance coefficients of a JPEG, the same 15 frequencies | The same four schemes | 4 quantization steps (8 for DC-QIM and STDM) |

The payload is the fraction of the coefficients of the band that carry a
bit (STDM: the fraction of the blocks). In color images the change of the
luminance is added to R, G and B, so the chroma does not change.

**Uncompressed images.** Plain QIM leaves the values of a coefficient
concentrated on the multiples of T = delta/2: the mean of
exp(2*pi*i*x/T) has a modulus R close to 1. The lattice only exists in the
grid of the embedding, so the same R measured in a grid shifted by half a
block is the reference of the image without the lattice. The score is the
largest difference, over the 64 DCT positions and the periods T from 3 to 32
(delta from 6 to 64), times the square root of the number of coefficients,
and the verdict is "hidden data" above 6. The dithered variants leave no
lattice, but their noise also lowers R in the shifted grid, so they raise
the score less. The same measure is made in the Haar wavelet (levels 2 and
3, grid of 4 and 8 pixels), in each subband and in HL and LH together (a
message spread over both doubles its coefficients), where the verdict
requires the lattice to hold away from 0 (coefficients with
|x| >= 0.75*T), with a threshold of 7: the photographs of some cameras have
a structure aligned with the grid of the wavelet near 0. The same test away
from 0 tells a lattice of plain QIM
(which moves the coefficients to +-T, +-2T...) from the dithered variants,
which are reported as "changes aligned with the grid". A stego cropped
after the embedding no longer has its grid at pixel (0, 0), so the grid of
each domain is searched: the same difference is measured, in a sample of
the coefficients (256 blocks of the DCT, 4096 coefficients of the wavelet),
at every possible origin (64 in the DCT and in level 3 of the wavelet, 16 in
level 2), against the grids shifted by half a block horizontally,
vertically and in both directions (the smallest of the three), and each
domain is measured at the origin found when it gives a higher score than
the origin (0, 0). Level 1 of the wavelet and steps below 6 are not searched (structures of 2 and 4 pixels of
demosaicking and resizing).

**Images that come from a JPEG.** A decompressed JPEG also has a lattice in
the 8x8 DCT, the one of its quantization. It is recognized by two lattices
that the simulators do not make: the one of the DC coefficient and, in
color, the ones of the chroma Cb and Cr (8x8 grid, or 16x16 for 4:2:0). The
DC alone is not enough: above quality 95 its step is 1, which the rounding
to pixels erases. Both lattices are searched in the grid of the origin and
in the one found, and the grid with the
stronger traces is used. These images are passed to the [JPEG
compatibility](#jpeg-compatibility) attack, which detects any change of the
pixels after the decompression. When that attack finds no JPEG at all in
the luminance (the QIM changes were too large) and there is a lattice in
the 8x8 DCT, the verdict is "hidden data": the image has traces of a JPEG
that its luminance no longer fits. In the wavelet this needs a delta of 10
or more: the quantization of the JPEG itself leaves a lattice with delta 6
to 9 in its grid of 4 pixels, so QIM in the wavelet with a smaller delta is
not detected in these images.

**JPEG files.** QIM on the quantized coefficients leaves a comb in their
histogram: the multiples of T are full and their neighbours empty. The
score is the z of the counts at the multiples of T against the mean of
their neighbours, at the best frequency and T (2 to 8 quantization steps),
with a threshold of 6. The dithered variants spread the values over all
the integers and are not detected.

Uncompressed sets of the [LSB attacks](#image-sets), 1000 images each, % of
images reported as stego by `qim-check` (or, for an image that comes from a
JPEG, by the JPEG compatibility attack); *Covers* is the percentage of
covers not reported as stego. Default delta:

| Set | Covers | QIM 0.10 | QIM 0.40 | DM 0.10 | DM 0.40 | DC-QIM 0.10 | DC-QIM 0.40 | STDM 0.10 | STDM 0.40 | QIM DWT 0.10 | QIM DWT 0.40 |
|-----|--------|----------|----------|---------|---------|-------------|-------------|-----------|-----------|--------------|--------------|
| BOSSbase | 100.0% | 98.7% | 99.8% | 72.3% | 91.8% | 51.8% | 85.3% | 22.5% | 79.7% | 99.8% | 100.0% |
| BOWS2 | 98.8% | 97.2% | 100.0% | 65.5% | 87.4% | 39.0% | 80.7% | 6.9% | 74.3% | 99.8% | 100.0% |
| ALASKA2 TIFF | 99.1% | 89.7% | 99.9% | 42.8% | 68.7% | 29.2% | 56.1% | 13.3% | 49.9% | 98.9% | 100.0% |
| DIV2K | 99.4% | 95.1% | 99.8% | 44.7% | 78.7% | 28.4% | 63.5% | 10.4% | 55.4% | 96.7% | 100.0% |
| ALASKA2 JPEG | 99.9% | 71.4% | 73.5% | 64.0% | 69.8% | 61.6% | 67.7% | 59.2% | 66.1% | 72.9% | 75.0% |
| CLIC mobile | 99.6% | 94.9% | 99.6% | 49.2% | 85.9% | 27.6% | 73.0% | 7.7% | 64.1% | 90.1% | 99.0% |
| CLIC professional | 99.3% | 94.0% | 98.9% | 49.0% | 74.9% | 33.5% | 62.8% | 12.0% | 55.4% | 92.4% | 99.3% |

DM is dither modulation (`qim-dct-dither-sim`). Other values of delta,
payload 0.40:

| Set | QIM delta 8 | QIM delta 24 | DM delta 8 | DM delta 24 |
|-----|-------------|--------------|------------|-------------|
| BOSSbase | 99.9% | 99.7% | 72.1% | 95.9% |
| BOWS2 | 100.0% | 100.0% | 63.6% | 91.9% |
| ALASKA2 TIFF | 99.9% | 99.9% | 42.5% | 79.3% |
| DIV2K | 99.8% | 99.6% | 44.8% | 89.0% |
| ALASKA2 JPEG | 73.0% | 73.6% | 64.7% | 72.4% |
| CLIC mobile | 99.5% | 98.9% | 51.2% | 91.3% |
| CLIC professional | 99.2% | 99.1% | 47.9% | 88.5% |

Of the images reported as stego by `qim-check` itself, those identified as
a lattice of plain QIM: 41.1% with QIM 0.10, 99.2% with QIM 0.40, 99.8% and
100% with QIM in the wavelet, and 0.0-0.3% with the dithered variants (the
right answer: they are reported as changes aligned with the grid).

The ALASKA2 JPEG set is decompressed JPEG of several qualities: 83.3% of the
covers are recognized as coming from a JPEG (the rest, mostly of quality
100, have no lattice and are reported as cover), and the detection is that
of the JPEG compatibility attack, which has no verdict above quality 92. In
CLIC mobile, photographs of phones that were JPEG, the luminance of the
covers has no lattice in the DCT and the stegos are detected by `qim-check`
or by the luminance that fits no JPEG (5.7% of the covers have the lattice
of the JPEG in the wavelet and are recognized as JPEG without a verdict).
The false positives of the other sets are covers
with a structure aligned with an 8x8 grid (the maximum score of the covers
of BOSSbase was 4.7 and the 99th percentile of the other uncompressed sets
4.4-6.9, while each of them has a few covers with scores of 16 to 49).

**Cropped stegos.** The covers and the stegos with payload 0.40 and the
default delta were also cropped after the embedding, removing from 0 to 7
rows at the top and from 0 to 7 columns at the left (at random, never 0
and 0), % reported as stego (covers: % not reported as stego):

| Set | Covers | QIM 0.40 | DM 0.40 | DC-QIM 0.40 | STDM 0.40 | QIM DWT 0.40 |
|-----|--------|----------|---------|-------------|-----------|--------------|
| BOSSbase | 99.9% | 99.8% | 86.4% | 75.7% | 66.4% | 100.0% |
| BOWS2 | 98.8% | 100.0% | 80.5% | 67.6% | 52.4% | 100.0% |
| ALASKA2 TIFF | 99.1% | 99.9% | 61.6% | 46.3% | 39.1% | 100.0% |
| DIV2K | 99.4% | 99.8% | 70.3% | 53.0% | 42.9% | 100.0% |
| ALASKA2 JPEG | 99.9% | 73.8% | 69.2% | 66.4% | 64.4% | 76.1% |
| CLIC mobile | 99.1% | 99.5% | 78.5% | 59.6% | 49.1% | 98.4% |
| CLIC professional | 99.2% | 99.0% | 67.9% | 54.7% | 44.7% | 99.3% |

Plain QIM is detected as without the crop, and the grid found is that of
the embedding in all the stegos detected in the DCT. The dithered variants
lose 5-15 points, and the grid found is the right one in only 48-63% of
the stegos detected in the DCT: their changes are weaker, and the
difference sometimes points to another grid (still a sign of hidden data,
at the wrong origin). QIM in the wavelet is detected as without the crop
(98-100%, outside ALASKA2 JPEG), and the grid of 4 pixels found is that of
the embedding in 96.6% of the stegos detected in the wavelet. The cropped
covers have at most 0.5 points more false positives than the uncropped ones
(CLIC mobile, whose covers can have the lattice of a JPEG in the wavelet).

JPEG files: 1000 images of ALASKA2 JPEG (the original files of the ALASKA2
JPEG set), % reported as stego:

| Quality | Images | Covers | QIM 0.10 | QIM 0.40 | QIM delta 8, 0.40 | DM, DC-QIM and STDM (0.10 and 0.40) |
|---------|--------|--------|----------|----------|-------------------|-------------------------------------|
| 85 or less | 390 | 0.0% | 49.5% | 100.0% | 100.0% | 0.0% |
| 86-95 | 277 | 0.0% | 51.6% | 100.0% | 100.0% | 0.0% |
| 96-100 | 333 | 0.3% | 73.6% | 100.0% | 100.0% | 0.3% |

The only false positive is a cover of quality 99 (z 9.5; the 99th
percentile of the covers was 3.2), which is also the only "detection" of
the dithered variants. These need a trained model: the dither makes the
coefficients look like those of a cover, and the calibration by cropping
and recompressing, which would give the reference histogram, is itself
changed by the large QIM steps.

**Stegos saved as JPEG.** Robust steganography is used so that the
message survives a JPEG compression, so the stegos of the uncompressed sets
(all of them except ALASKA2 JPEG, which is decoded JPEG already) were also
saved as JPEG with qualities 95, 90 and 75 (Pillow, 4:2:0), and `qim-check`
was run on the JPEG file, as for any JPEG. The covers were saved the same
way. Default delta, % reported as stego (covers: % reported as cover) and,
in parentheses, % of the stegos whose message survives the compression
(less than 10% of its bits read wrong):

| Set | Quality | Covers | QIM 0.10 | QIM 0.40 | DM 0.40 | DC-QIM 0.40 | STDM 0.40 | QIM DWT 0.40 |
|-----|---------|--------|----------|----------|---------|-------------|-----------|--------------|
| BOSSbase | 95 | 99.4% | 99.5% (100%) | 100.0% (100%) | 0.3% (100%) | 0.1% (100%) | 0.4% (100%) | 22.6% (99%) |
| BOSSbase | 90 | 98.1% | 20.9% (100%) | 99.9% (100%) | 1.8% (100%) | 1.3% (100%) | 1.9% (100%) | 27.3% (99%) |
| BOSSbase | 75 | 100.0% | 0.0% (0%) | 0.1% (0%) | 0.0% (0%) | 0.0% (0%) | 0.0% (99%) | 0.0% (0%) |
| BOWS2 | 95 | 99.9% | 99.9% (100%) | 100.0% (100%) | 0.0% (100%) | 0.0% (100%) | 0.1% (100%) | 11.8% (99%) |
| BOWS2 | 90 | 98.5% | 19.0% (100%) | 100.0% (100%) | 1.5% (100%) | 1.6% (100%) | 1.5% (100%) | 18.3% (98%) |
| BOWS2 | 75 | 100.0% | 0.0% (0%) | 0.3% (0%) | 0.0% (0%) | 0.0% (0%) | 0.0% (99%) | 0.1% (0%) |
| ALASKA2 TIFF | 95 | 99.8% | 99.1% (100%) | 100.0% (100%) | 0.2% (100%) | 0.0% (100%) | 0.1% (100%) | 7.9% (100%) |
| ALASKA2 TIFF | 90 | 99.7% | 20.7% (100%) | 100.0% (100%) | 0.2% (100%) | 0.2% (100%) | 0.2% (100%) | 7.9% (100%) |
| ALASKA2 TIFF | 75 | 99.9% | 0.1% (0%) | 0.8% (0%) | 0.1% (0%) | 0.1% (0%) | 0.1% (100%) | 0.1% (0%) |
| DIV2K | 95 | 99.8% | 95.5% (99%) | 100.0% (99%) | 0.1% (100%) | 0.1% (99%) | 0.2% (100%) | 9.8% (99%) |
| DIV2K | 90 | 99.7% | 16.6% (99%) | 99.9% (99%) | 0.3% (100%) | 0.3% (99%) | 0.3% (100%) | 10.5% (98%) |
| DIV2K | 75 | 100.0% | 0.0% (2%) | 0.3% (2%) | 0.0% (0%) | 0.0% (0%) | 0.0% (99%) | 0.0% (0%) |
| CLIC mobile | 95 | 100.0% | 93.7% (99%) | 100.0% (99%) | 0.1% (100%) | 0.0% (99%) | 0.0% (100%) | 4.2% (99%) |
| CLIC mobile | 90 | 99.8% | 14.9% (99%) | 99.6% (99%) | 0.2% (100%) | 0.2% (98%) | 0.2% (100%) | 3.6% (98%) |
| CLIC mobile | 75 | 100.0% | 0.0% (1%) | 0.2% (1%) | 0.0% (0%) | 0.0% (0%) | 0.0% (98%) | 0.0% (0%) |
| CLIC professional | 95 | 99.4% | 95.0% (99%) | 100.0% (99%) | 0.3% (100%) | 0.2% (99%) | 0.5% (100%) | 13.8% (99%) |
| CLIC professional | 90 | 99.9% | 22.7% (99%) | 99.9% (99%) | 0.1% (100%) | 0.1% (98%) | 0.1% (100%) | 13.2% (98%) |
| CLIC professional | 75 | 100.0% | 0.0% (3%) | 0.1% (2%) | 0.0% (0%) | 0.0% (0%) | 0.0% (98%) | 0.0% (0%) |

With quality 95 and 90 the message of all the variants survives, so the
stegos that are not detected are real misses. With quality 75 and the
default delta only the message of STDM (delta 40) survives (98-100% of the
stegos, not detected); that of the other variants does not (0-3%), so
there is nothing left to detect: they would need a larger delta.

Plain QIM in the DCT survives the compression with quality 95 and 90 as a
comb in the quantized coefficients (at 90, only with payload 0.40). With
quality 75 the lattice is lost: it has a spacing of delta/2 = 8 in DCT
units and the quantization steps of these frequencies are 7 to 12, so the
quantized values of a stego look like those of a cover. The dithered
variants are not detected, as in the JPEG files above, and QIM in
the wavelet only partly with quality 95 and 90. The false positives are at
most 1.9% (BOSSbase, quality 90); the highest score of a cover was 22.7
(99th percentile: 3.6 with quality 95, 4.9 with 90 and 3.0 with 75).

Synthetic images get no verdict (the same test as `synthetic-check`;
see [LSB matching in synthetic images](#lsb-matching-in-synthetic-images)).
The score assumes coefficients with continuous values, as in a photograph,
where the difference between the grid of the embedding and the shifted one
is noise of about 1/sqrt(N). In a synthetic image the same edge between the
same two colors falls at the same position of many blocks, so the
coefficients take a few values repeated hundreds of times, and the aligned
and the shifted grid see
different sets of them. Icons are also drawn on a grid of 4 or 8 pixels,
the grids of the 8x8 DCT and of the Haar wavelet. Without this test,
`qim-check` would report hidden data in 9.7% of 300 synthetic covers (150 of
OpenMoji and 150 of Noto Emoji, see
[LSB matching in synthetic images](#lsb-matching-in-synthetic-images)) and
take 5.0% more as JPEG.


## Transparent pixels and alpha channel

Command `transparency-check` (also run by `auto`); `transparency-extract`
saves the data. The color of a fully transparent pixel (alpha 0) is not
shown, so a message can replace it without any visible change: whole bytes
(the three values of each transparent pixel) or only their LSBs. In the
alpha channel, LSB replacement or matching turns the flat areas (255 where
the image is opaque, 0 where it is transparent) into 254/255 or 0/1 noise.
Most encoders write a constant color in the transparent pixels; some
editors keep the image there (GIMP can save the color of the transparent
pixels), or extend the colors of the edges outwards.

`transparency-check` looks for:

- **Random bytes** in the colors of the transparent pixels: large residuals
  (16 or more) to the median of the 5 transparent pixels around each one
  along the row. Threshold: 20% of the pixels.
- **LSB noise** in the colors of the transparent pixels and in the alpha
  channel: pixels off the median of the 5 around them both along the row
  and along the column, in flat areas (each window spans at most 2 levels;
  along one direction only in strips too narrow for the other). A line or
  an edge does not give it, isolated changes do. Thresholds: 5% of the
  flat transparent pixels, 3% of the flat pixels of the alpha channel, and
  at least 64 noisy pixels.
- **A text or a file** at the start of the bytes or of the LSBs of the
  transparent pixels, as `lsb-check` does (in the bytes, a text must not
  be as smooth as pixel values: a dark area gives digits and punctuation).
  A text ends where 8 pixels in a row have the background color (the most
  common color of the transparent pixels), also when the bytes of that
  color are printable characters that would continue it.

Tools write the message from the first pixel, so the fractions are computed
for every prefix in the three scan orders (rows from the top, rows from the
bottom as in BMP files, columns), with at least 256 pixels, and the highest
one is kept: a short message is not diluted by the rest of the image.
Messages written sequentially in the LSBs of the alpha channel are also
found by `lsb-check` (layouts with A).

The structural attacks to LSB replacement (`spa`, `rs`, `ws`, `aump`, the
LSBR column of `auto` and the WS search by prefixes) leave the transparent
pixels out: their color is usually constant, which biases the estimates,
and when it is not, it is analyzed by `transparency-check`.

Images: the emoji sets of
[LSB matching in synthetic images](#lsb-matching-in-synthetic-images),
OpenMoji 17.0.0 [[20](#references)] in color (4248 images) and black (2050) and Noto
Emoji v2.051 [[23](#references)] (3709), all with an alpha channel and fully transparent
pixels, each image once (same pixels, counted once). In 99.5% of them the
transparent pixels have a constant color; in the others (52 Noto Emoji)
they keep the colors of the edges. The thresholds were set before these
sets were measured and were not changed for them. Messages, made in memory with
fixed seeds:

| Images | Message |
|--------|---------|
| T-bytes-all, T-bytes-256B | random bytes (an encrypted message) in the colors of all the transparent pixels, or of the first ones (256 bytes), rows from the top |
| T-text | a 113-character text in the bytes of the first transparent pixels |
| T-lsbr-all, T-lsbr-256B, T-lsbm-all | random bits in the LSB of R, G, B of all the transparent pixels, or of the first ones (256 bytes); LSB replacement or matching |
| A-lsbr-010, A-lsbr-040, A-lsbm-040, A-lsbr-256B | LSB replacement or matching in the alpha channel, at random positions (payload 0.10 and 0.40) or from the first pixel (256 bytes) |
| RGB-lsbr-040 | LSB replacement 0.40 in R, G, B of all the pixels, as an LSB tool that ignores the alpha channel |

Detected, by set:

| Images | OpenMoji color | OpenMoji black | Noto Emoji |
|--------|----------------|----------------|------------|
| Covers (false positives) | 0% | 0% | 0% |
| T-bytes-all, T-bytes-256B | 100% | 100% | 100% |
| T-text | 100% | 100% | 100% |
| T-lsbr-all, T-lsbr-256B, T-lsbm-all | 100% | 100% | 100% |
| A-lsbr-010, A-lsbr-040, A-lsbm-040, A-lsbr-256B | 100% | 100% | 100% |
| RGB-lsbr-040 | 100% | 100% | 100% |

Each message is found by the test made for it (random bytes, LSB noise in
the transparent pixels or in the alpha channel, text); RGB-lsbr-040 by the
LSB noise in the transparent pixels. Highest statistics of the covers:
random bytes 0.000 (threshold 0.2), LSB noise in the transparent pixels
0.000 (threshold 0.05), alpha 0.002 (threshold 0.03).

Leaving the transparent pixels out of the LSB replacement verdict (WS and
AUMP):

| Images | Set | Hidden data found, all pixels | Hidden data found, without transparent pixels |
|--------|-----|-------------------------------|-----------------------------------------------|
| Covers | OpenMoji color | 0% | 0.1% |
| Covers | OpenMoji black, Noto Emoji | 0% | 0% |
| LSBR 0.40 in R, G, B | OpenMoji color | 100% | 91.5% |
| LSBR 0.40 in R, G, B | OpenMoji black | 100% | 0% |
| LSBR 0.40 in R, G, B | Noto Emoji | 99.9% | 99.9% |

The transparent pixels of these sets have a constant color, which LSB
replacement turns into noise that WS sees at once. Without them, the black
OpenMoji keep only opaque pixels at 0 (and 1 after the change), a
saturated area that WS leaves out. In all of them the message is found by
the LSB noise in the transparent pixels, and in the black and color
OpenMoji also by `synthetic-check`.

The examples of `sample_images/transparency` show each case.


## LSB matching in synthetic images

Command `synthetic-check` (also run by `auto`, which on a synthetic image
does not use the models of LSB matching, HILL and S-UNIWARD, trained with
photographs, and shows '-' in their columns). LSB matching changes pixels
by ±1 at random, which in a photograph hides in the noise of the camera.
Synthetic images (graphics, icons, drawings, diagrams, screenshots) have
areas of exactly one color instead, and a ±1 change leaves there isolated
pixels that no rendering makes. The attack has two steps.

**Gate: is the image synthetic?** It must give the same decision for a
cover and its stego (even LSB matching 1.00), so it only uses measures that
a ±1 change barely moves. Only the fully opaque pixels are used, at least
128x128 of them.

- Strong steps: 50 or more differences of 40 or more (in some channel)
  between two neighbors, in rows and columns. Without them there is no
  content.
- Flat colors: 90% of the pixels in the 16 cubes of colors at distance ±1
  (4 intervals of 3 levels in gray) that cover most of them, chosen one
  after the other, and two of those cubes with 1% of the pixels or more
  at least 40 levels apart. A dark or a smooth photograph (night, sky) has
  its colors in a few cubes too, but close together.
- Or sharp steps: 10% of the strong steps have flat pixels (difference 2
  or less) at both sides.
- Or many flat colors: 60% of the pixels (with a 5x5 window of opaque
  pixels) in flat 5x5 windows (range of 4 or less in every channel), two
  of the main cubes at least 40 levels apart and 3% of the strong steps
  sharp. Drawings with more colors than the 16 cubes and antialiased edges
  (the step spread over 2 or 3 pixels), as most Noto Emoji. A ±1 change
  keeps a flat window flat.
- Or a single color: 99% of the opaque pixels in the main cube of colors
  at distance ±1, and 50 or more strong steps in the alpha channel. A
  drawing of one color with its shape only in the alpha channel (a
  silhouette, a black emoji) has no steps in the color; no photograph has
  all its pixels of one color, and without an alpha channel there is no
  shape.

Exact flat areas and the structure of the noise are not used here, because
LSB matching changes them.

**±1 changes**, in each channel, in the flat areas (5x5 windows of opaque
pixels with a range of 4 or less):

- Isolated: pixels at ±1 from a 3x3 ring of exactly one value. Threshold
  1.2% of the flat pixels. The strongest measure with low payloads.
- Extrema: strict local extrema with a 3x3 range of 2 or more (a +1 next
  to a -1), which rounding and dithering do not make. Threshold 2.5%.
- Saturated: in an area at 255, LSB matching can only go to 254 (and at 0,
  only to 1), so isolated pixels and extrema do not appear there. In 5x5
  windows with both 254 and 255 (or 0 and 1), the pixels at 254 (or 1)
  with at most one 4-neighbor at the same value (scattered, not an area of
  that color). Threshold 3%.

The channel and measure most above its threshold give the result, so a
message in a single channel is found too. Palette images are converted to
RGB (or RGBA): the colors are analyzed, not the indices. JPEG files are not
analyzed. `qim-check` and `jpeg-compatibility` give no verdict on the
images that pass the gate (see their sections).

Images: two public emoji sets, OpenMoji 17.0.0 [[20](#references)] (the 618x618 PNG
releases in color, 4237 images, and black, 2019) and Noto Emoji v2.051 [[23](#references)]
(the 512x512 PNG of `png/512`, 3704 images with at least 128x128 opaque
pixels); and as photographs, the covers of the seven LSB sets (6999). Each
image is used once (same pixels, counted once). The thresholds were set
before these sets were measured and were not changed for them, except
those of the many flat colors, chosen with these Noto Emoji and
photographs. Those were then checked with images not used to choose them:
of 4951 other photographs (1100 TIFF color images of ALASKA2
[[3](#references)], not in the LSB sets, and the 3851 originals of FODB
[[24](#references)]) only one was taken as synthetic, and not by the many
flat colors, and the OpenMoji did not change. Stegos made in memory with
fixed seeds: LSB matching in all the channels (payload
as in the other sections), LSB matching 0.10 in the blue channel only, and,
on 150 images of each emoji set chosen at random, HILL [[21](#references)] and S-UNIWARD
[[22](#references)] simulated in each channel with the optimal change probabilities
(payload in bits per value of each channel; the transparent pixels are not
changed).

Images taken as synthetic:

| Set | Covers | LSB matching 1.00 |
|-----|--------|-------------------|
| OpenMoji color | 99.8% | 99.7% |
| OpenMoji black | 100% | 100% |
| Noto Emoji | 95.2% | 93.1% |
| Photographs (seven LSB sets) | 0% | 0% |

Hidden data found, of the images taken as synthetic:

| Images | OpenMoji color | OpenMoji black | Noto Emoji |
|--------|----------------|----------------|------------|
| Covers (false positives) | 0% | 0% | 0% |
| LSB matching 0.05 | 100% | 100% | 99.5% |
| LSB matching 0.10 to 1.00 | 100% | 100% | 100% |
| LSB matching 0.10, blue channel only | 100% | 100% | 100% |

Adaptive embedding, 150 images of each set:

| Payload | 0.05 | 0.10 | 0.20 | 0.40 |
|---------|------|------|------|------|
| HILL, OpenMoji color | 36.0% | 78.7% | 94.7% | 98.0% |
| HILL, Noto Emoji | 6.0% | 8.7% | 16.0% | 63.8% |
| S-UNIWARD, OpenMoji color | 78.7% | 98.7% | 100% | 100% |
| S-UNIWARD, Noto Emoji | 7.3% | 13.3% | 37.3% | 95.3% |

HILL and S-UNIWARD put the changes at the edges, but their costs spread to
the flat areas next to them (HILL averages the cost over 15x15 pixels), and
there the isolated pixels still show; with low payloads few changes reach
them. Detection is lower in Noto Emoji: their edges are antialiased over 2
or 3 pixels and their drawings have more colors, shading and gradients than
OpenMoji, drawn with flat colors and black outlines, so more changes stay in
the transitions and fewer reach the flat areas. The 150 images are chosen
among those taken as synthetic.

The Noto Emoji that are not taken as synthetic (4.8%) have gradients,
shading or soft shadows over most of the drawing. With LSB matching some
more fail the gate (95.2% to 93.1% at payload 1.00): they get no verdict,
never a wrong one; at payload 0.05, 0.5% of those taken as synthetic are
not found. The black OpenMoji have all the opaque pixels at (0, 0, 0) and the
drawing only in the alpha channel: they are taken as synthetic by the
single color. Gradients, 3D icons with shading, textures, screenshots with
photographs or a lot of antialiased text, and images without strong edges
are not taken as synthetic either; lines of one pixel between areas of many
different colors are not seen as sharp steps. The saturated measure can
give false positives with scattered 254 in white areas (dithering or
rendering noise): none in these sets.

The examples of `sample_images/synthetic` show each case.


## Signatures of steganography tools

Some tools write data in a known place and with a known format. When that
data is there, it proves that the tool was used (it is not a statistical
estimate), and sometimes it gives the message itself.

- **OpenStego** [[29](#references)] (`openstego-check`, also run by `auto`;
  `openstego-extract`). Its default algorithm, RandomLSB, writes a header
  that starts with `OPENSTEGO` in the LSBs of positions chosen by
  `java.util.Random`, seeded by the password. Without a password the seed is
  a constant, so the header and the message (which is then not encrypted)
  are read directly. With a password, a candidate is tested by reading 9
  bytes: `brute-force-openstego` does it without running OpenStego, and
  decrypts the message (AES-128 or AES-256) when the password is found.
- **Steghide** [[27](#references)] (`steghide-check`). Its header (a 24-bit
  magic number, the version, the encryption and the size) is written at
  positions given by a 32-bit seed derived from the passphrase. All the
  2^32 seeds are tried, as stegseek [[28](#references)] does: the header
  gives the size and the encryption without the passphrase, and a message
  that is not encrypted is extracted. JPEG and BMP images. The search of
  the seeds is written in C and compiled on first use; without a C
  compiler, Aletheia uses a much slower Python version.
- **SilentEye** [[30](#references)] (`silenteye-check`, also run by `auto`;
  `silenteye-extract`). It writes the length of the message at a fixed
  position (by default at 95% of the width and the height) and the message
  at positions that only depend on that length, without a key. Every
  configuration of the program is tried (position of the header,
  distribution, 1 to 6 bits, colors), and the result needs the format of
  SilentEye: a message compressed by Qt (also an encrypted one, which
  SilentEye compresses after the encryption) or a text with its format
  digit.
- **PixelKnot** [[31](#references)] (`metadata-check`). It uses F5
  [[32](#references)] with the Java encoder of F5, which writes the
  quantization and Huffman tables in one segment each, but writes no
  comment and JFIF 1.01. It is reported as suspicious: the encoder can come
  from another program.
- **Invisible Secrets** (`metadata-check`): the second JPEG comment starts
  with the length of its own data [[26](#references)].
- **Camouflage** (`eof-check`): data after the end of the image with the
  bytes 2 to 21 at zero [[26](#references)].

Stegos, a few of each tool, made with the tool when it runs on Linux:
OpenStego 0.8.6 on 3 covers of the LSB sets (without a password, with a
binary message, without compression, a message of 140 KB that needs 2 bits
per channel, and with a password: without encryption, AES-128 and AES-256);
Steghide 0.5.1 on 3 ALASKA2 JPEG covers and a BMP of a DIV2K cover (AES-128,
without encryption, without compression and checksum); and the Java encoder
of F5 without a comment, as PixelKnot uses it, on 3 ALASKA2 JPEG covers.
SilentEye 0.4 needs Qt and has no command line: its 4 stegos (the default
configuration, a file with the header at the top, a text without
compression in 1 bit of the blue channel, and an encrypted message) are made
by a transcription of its embedding. Invisible Secrets and Camouflage are
Windows programs: their 2 files each are built with the format above.

| Tool | Images | Found without the password | Found with the password |
|------|--------|---------------------------|-------------------------|
| OpenStego, without a password | 4 | 4 | — |
| OpenStego, with a password | 3 | 0 | 3 |
| Steghide (with a passphrase) | 5 | 2 of 2 tried (`steghide-check`) | 5 |
| PixelKnot (F5 encoder without a comment) | 3 | 3 | — |
| SilentEye | 4 | 4 | — |
| Invisible Secrets, Camouflage | 4 | 4 | — |
| Covers | 6 | 0 | 0 |

The messages extracted (OpenStego, also with the password and encrypted;
Steghide without encryption; SilentEye) are the ones embedded. Without the
passphrase, `steghide-check` was run on the two stegos encrypted with
AES-128 (JPEG and BMP): it found the seed of the passphrase and the header
(size and encryption) in both, and no other seed of the 2^32 gave a valid
header. On an ALASKA2 cover it found nothing.

False positives on covers of the public sets:

| Checks | Images | Found |
|--------|--------|-------|
| `metadata-check` and `eof-check` (PixelKnot, Invisible Secrets, Camouflage): FODB [[24](#references)] | 23106 | 0 |
| The same: ALASKA2 JPEG | 300 | 0 |
| The same: test images of Pillow 13.0.0 [[25](#references)] (JPEG, PNG, GIF) | 514 | 0 |
| `openstego-check` and `silenteye-check`: covers of the seven LSB sets | 7000 | 0 |

The rules leave out cases that look alike: Camouflage needs data before the
20 zero bytes (an MPO file pads its images with zeros), PixelKnot a file
with only the segments of the Java encoder (some cameras write their tables
in the same way, with Exif and other segments), and a text of SilentEye at
least 4 different characters, none above 40% (the bits of a smooth area can
give a character repeated).

The signatures of OpenStego with a password and of Steghide prove the tool,
but the message needs the password when it is encrypted. Messages hidden by
these tools in other ways (OpenStego with another algorithm, Steghide in
WAV or AU files, SilentEye in JPEG or WAV) are not looked for.


## Not measured

- `triples`: it runs in Octave and is much slower; it does not leave the
  transparent pixels out.
- Alpha channels with gradients (shadows, soft edges over large areas): the
  LSB noise is only looked for in the flat areas; WS on the alpha channel
  has not been tried, for lack of images to measure it.
- `bit-planes`: a visual tool, without a verdict.
- `brute-force-*`: they find the password if it is in the list.


## Reproducing the measurements

The scripts are in [testing/attacks](testing/attacks), and `run.sh` runs
all of them:

- `prepare.py` builds the image sets, `experiments.py` runs the attacks and
  `analyze.py` prints the tables of the structural attacks, F5, double
  compression, and the data after the end and in the metadata
  (`python3 experiments.py files` measures only the last ones).
- `lsb_messages.py`: messages written sequentially in the LSBs
  (`python3 lsb_messages.py public` measures only the false positives on
  FODB and Pillow).
- `ws_sequential.py`: sequential messages located by WS.
- `jpeg_compatibility.py`: JPEG compatibility (the float and fast integer
  decoders need jpeglib).
- `qim.py`: robust steganography. `python3 qim.py` measures the
  uncompressed images and the crops, `python3 qim.py recompressed` the
  stegos saved as JPEG, `python3 qim.py survival` whether their message
  survives, and `python3 qim.py table` prints the tables. The JPEG files
  need Octave.
- `transparency.py`: transparent pixels and alpha channel.
- `tools.py`: signatures of steganography tools. `python3 tools.py` makes
  the stegos and checks them (OpenStego needs `OPENSTEGO_JAR`, the
  `openstego.jar` of its release, and Steghide the `steghide` program),
  `python3 tools.py steghide-search` tries all the seeds of Steghide,
  `python3 tools.py false-positives` measures the covers of the public sets,
  and `python3 tools.py table` prints the tables.
- `synthetic.py`: LSB matching in synthetic images. `python3 synthetic.py`
  measures the emoji sets and the photographs, `python3 synthetic.py
  photo-attacks` runs `qim-check` and `jpeg-compatibility` on synthetic
  images, `python3 synthetic.py validate` checks the gate on the images not
  used to choose it, and `python3 synthetic.py table` prints the tables.

They need:

- BOSSbase 1.01, the first part of the BOWS2 originals
  (`bows2-1g.tar.gz`), `DIV2K_valid_HR.zip` and `DIV2K_train_HR.zip` (or
  its extracted directory), and the CLIC 2020 mobile and professional zips
  (train and valid). The ALASKA v2 images are downloaded by `prepare.py`.
- The external code of Aletheia (`./aletheia.py download-external`), Java,
  and the `v0.3` tag of the repository (`git fetch --tags`), from which the
  ALASKA2 JPEG covers are taken.
- For the synthetic images and the transparency: OpenMoji (`OPENMOJI_DIR`,
  the 618x618 color and black PNG releases in the subdirectories `color`
  and `black`) and Noto Emoji (`NOTO_DIR`, the repository at tag `v2.051`,
  of which only `png/512` is read).
- For the data after the end, the metadata and the false positives of
  `lsb-check`: the Forchheim Image Database (`FODB_DIR`) and the `13.0.0`
  tag of Pillow (`PILLOW_DIR`, of which only `Tests/images` is read).
- For the validation of the synthetic gate: FODB.

```bash
BOSSBASE_DIR=/path/BOSSbase_1.01 BOWS2_TGZ=/path/bows2-1g.tar.gz \
DIV2K_ZIP=/path/DIV2K_valid_HR.zip DIV2K_TRAIN_ZIP=/path/DIV2K_train_HR.zip \
CLIC_DIR=/path/CLIC ALASKA_DIR=/path/ALASKA_v2 \
OPENMOJI_DIR=/path/openmoji NOTO_DIR=/path/noto-emoji \
FODB_DIR=/path/FODB PILLOW_DIR=/path/Pillow testing/attacks/run.sh
```

The same variables can go in `testing/attacks/local.env`, which `run.sh`
reads if it exists.

The results are written to `/tmp/aletheia-attacks-eval` (`ATTACKS_EVAL_DIR`).
The number of processes is set with `WORKERS`. The image selections and
the random embeddings use fixed seeds, but F5 depends on the machine, so
those numbers can change slightly.


## References

1. P. Bas, T. Filler and T. Pevný. "Break Our Steganographic System": The
   Ins and Outs of Organizing BOSS. Information Hiding (IH), LNCS 6958,
   2011. Images: [BOSSbase 1.01](https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip).

2. E. Agustsson and R. Timofte. NTIRE 2017 Challenge on Single Image
   Super-Resolution: Dataset and Study. IEEE Conference on Computer Vision
   and Pattern Recognition Workshops (CVPRW), 2017. Images:
   [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).

3. R. Cogranne, Q. Giboulot and P. Bas. ALASKA#2: Challenging Academic
   Research on Steganalysis with Realistic Images. IEEE International
   Workshop on Information Forensics and Security (WIFS), 2020. Images:
   [ALASKA2 Image Steganalysis](https://www.kaggle.com/c/alaska2-image-steganalysis)
   (Kaggle) and [ALASKA v2](https://alaska.utt.fr/).

4. J. Lukáš and J. Fridrich. Estimation of Primary Quantization Matrix in
   Double Compressed JPEG Images. Digital Forensic Research Workshop
   (DFRWS), 2003.

5. A. C. Popescu and H. Farid. Statistical Tools for Digital Forensics.
   Information Hiding (IH), LNCS 3200, 2004.

6. J. Fridrich, M. Goljan and D. Hogea. Steganalysis of JPEG Images:
   Breaking the F5 Algorithm. Information Hiding (IH), LNCS 2578, 2002.

7. J. Fridrich and M. Goljan. On Estimation of Secret Message Length in
   LSB Steganography in Spatial Domain. Security, Steganography, and
   Watermarking of Multimedia Contents VI, Proc. SPIE 5306, 2004.

8. A. D. Ker and R. Böhme. Revisiting Weighted Stego-Image Steganalysis.
   Security, Forensics, Steganography, and Watermarking of Multimedia
   Contents X, Proc. SPIE 6819, 2008.

9. P. Bas and T. Furon. BOWS-2 (Break Our Watermarking System, 2nd
   edition), 2007-2008. Images: originals in PGM, distributed by
   [A. Westfeld](http://dud.inf.tu-dresden.de/~westfeld/rsp/).

10. G. Toderici, L. Theis, N. Johnston, E. Agustsson, F. Mentzer, J. Ballé,
    W. Shi and R. Timofte. Workshop and Challenge on Learned Image
    Compression (CLIC 2020). CVPR Workshops, 2020. Images:
    [CLIC](https://www.compression.cc/).

11. L. Fillatre. Adaptive Steganalysis of Least Significant Bit Replacement
    in Grayscale Natural Images. IEEE Transactions on Signal Processing,
    60(2), 2012.

12. J. Fridrich, M. Goljan and R. Du. Steganalysis Based on JPEG
    Compatibility. Multimedia Systems and Applications IV, Proc. SPIE 4518,
    2001.

13. Z. Fan and R. L. de Queiroz. Identification of Bitmap Compression
    History: JPEG Detection and Quantizer Estimation. IEEE Transactions on
    Image Processing, 12(2), 2003.

14. J. Kodovský and J. Fridrich. JPEG-Compatibility Steganalysis Using
    Block-Histogram of Recompression Artifacts. Information Hiding (IH),
    LNCS 7692, 2012.

15. J. Butora and J. Fridrich. Reverse JPEG Compatibility Attack. IEEE
    Transactions on Information Forensics and Security, 15, 2020.

16. A. D. Ker. Locating Steganographic Payload via WS Residuals. 10th ACM
    Workshop on Multimedia and Security (MM&Sec), 2008.

17. S. Trivedi and R. Chandramouli. Secret Key Estimation in Sequential
    Steganography. IEEE Transactions on Signal Processing 53(2), 2005.

18. B. Chen and G. W. Wornell. Quantization Index Modulation: A Class of
    Provably Good Methods for Digital Watermarking and Information
    Embedding. IEEE Transactions on Information Theory, 47(4), 2001.

19. J. J. Eggers, R. Bäuml, R. Tzschoppe and B. Girod. Scalar Costa Scheme
    for Information Embedding. IEEE Transactions on Signal Processing,
    51(4), 2003.

20. OpenMoji: the open-source emoji and icon project. HfG Schwäbisch
    Gmünd, CC BY-SA 4.0. Images:
    [OpenMoji 17.0.0](https://github.com/hfg-gmuend/openmoji/releases/tag/17.0.0).

21. B. Li, M. Wang, J. Huang and X. Li. A New Cost Function for Spatial
    Image Steganography. IEEE International Conference on Image Processing
    (ICIP), 2014.

22. V. Holub, J. Fridrich and T. Denemark. Universal Distortion Function
    for Steganography in an Arbitrary Domain. EURASIP Journal on
    Information Security, 2014(1).

23. Noto Emoji. Google, Apache License 2.0. Images:
    [Noto Emoji v2.051](https://github.com/googlefonts/noto-emoji/releases/tag/v2.051).

24. B. Hadwiger and C. Riess. The Forchheim Image Database for Camera
    Identification in the Wild. Multimedia Forensics in the Wild
    (MMForWild), ICPR Workshops, 2021.

25. Pillow, the Python imaging library. Test images of the repository:
    [Pillow 13.0.0](https://github.com/python-pillow/Pillow/tree/13.0.0/Tests/images).

26. N. Provos and P. Honeyman. Detecting Steganographic Content on the
    Internet. Network and Distributed System Security Symposium (NDSS),
    2002. Software: [stegdetect](https://github.com/abeluck/stegdetect).

27. S. Hetzl and P. Mutzel. A Graph-Theoretic Approach to Steganography.
    Communications and Multimedia Security (CMS), LNCS 3677, 2005.
    Software: [Steghide 0.5.1](https://steghide.sourceforge.net/).

28. R. de Jager. Stegseek. Software:
    [stegseek](https://github.com/RickdeJager/stegseek).

29. S. Vaidya. OpenStego. Software:
    [OpenStego 0.8.6](https://github.com/syvaidya/openstego/releases/tag/openstego-0.8.6).

30. A. Chorein. SilentEye. Software:
    [SilentEye](https://github.com/achorein/silenteye).

31. Guardian Project. PixelKnot and F5Android. Software:
    [PixelKnot](https://github.com/guardianproject/PixelKnot).

32. A. Westfeld. F5 - A Steganographic Algorithm: High Capacity Despite
    Better Steganalysis. Information Hiding (IH), LNCS 2137, 2001.
