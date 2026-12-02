# Attacks: measured performance

This page reports how well the attacks of Aletheia that do not use trained
models work: the structural attacks to LSB replacement, the calibration
attack to F5, the double JPEG compression detector, the checks for data
after the end of the image and in the metadata, the search of messages
written sequentially in the LSBs and the JPEG compatibility attack. The trained models are
documented in [aletheia-models](aletheia-models/README.md).

All the numbers were measured between 2026-12-01 and 2026-12-02 with the code of this
repository, with the default thresholds of each command, unless stated
otherwise. They are a reference, not a guarantee: the results depend on the
images, and on images different from the ones used here they can be better
or worse.

Contents:

1. [Image sets](#image-sets)
2. [Structural attacks to LSB replacement](#structural-attacks-to-lsb-replacement)
3. [Calibration attack to F5](#calibration-attack-to-f5)
4. [Double JPEG compression](#double-jpeg-compression)
5. [Data after the end of the image and metadata](#data-after-the-end-of-the-image-and-metadata)
6. [Messages written sequentially in the LSBs](#messages-written-sequentially-in-the-lsbs)
7. [Sequential messages located by WS](#sequential-messages-located-by-ws)
8. [JPEG compatibility](#jpeg-compatibility)
9. [Not measured](#not-measured)
10. [Reproducing the measurements](#reproducing-the-measurements)
11. [References](#references)


## Image sets

Sets for the structural attacks to LSB replacement, 1000 images each, all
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


## Structural attacks to LSB replacement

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
*Blue*: the message only in the blue channel. The verdict gives no verdict
on 0.1-1.8% of the covers (counted above as covers).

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


## Calibration attack to F5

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
quality 80 are reported as F5 in 40.3% of the cases; with it, in 6.0%. A
variant that applies the correction only when the double compression
detector (below) is positive was also measured and is worse: 12.3% on those
covers, since the detector does not see recompression to a lower quality
(95 to 80, 90 to 80), which the calibration does compensate.

### The F5 signature

The F5 tool of Westfeld writes the comment of the gd library with its own
Java encoder, whose file structure differs from that of gd (libjpeg).
`metadata-check` (and `auto`) report it: it was found in **all the 1800 F5
images** of this section (both ways of using F5, all payloads) and in **none
of the 1400 covers** (single compression and recompressed). It is the most
reliable way of detecting the F5 tool, but it does not detect nsF5 or
another implementation of F5, and a user can remove it by rewriting the
file with another encoder.

### Known problems

When F5 recompresses with the same quality as the cover, the calibration
can find a double compression that does not exist and lower beta (see
TODO, item 25).


## Double JPEG compression

Command `double-compression`, threshold 0.09. With a single compression,
the histogram of |coefficient| of each low-frequency DCT mode decreases
smoothly; a second compression with a different quantization step leaves
bumps and gaps in it [[4, 5](#references)]. The statistic is the sum of the increases of that histogram
(|coefficient| 1 to 15) divided by its total, the largest over 8
low-frequency modes. When it detects a double compression, the first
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

| Images | Checked | Data after the end | Metadata: hidden data indications | Metadata: suspicious |
|--------|---------|--------------------|-----------------------------------|----------------------|
| ALASKA2 (JPEG) | 500 | 0 | 0 | 0 |
| DIV2K-200 (PNG) | 200 | 0 | 0 | 0 |
| Images of an Ubuntu system, `/usr/share` (JPEG, PNG, GIF) | 17192 | 0 | 0 | 9 |

The positives on the system images are not hidden data: four PNG diagrams of draw.io,
which store the diagram in an `mxfile` text chunk, four PNG files with an
unknown `caNv` chunk and a texture of GIMP with a binary JPEG comment.
Both commands are exact by construction for the cases they look for (a
ZIP after the image, or in a comment, is always found), so only their false
positives are measured. They have not been measured with photographs of
mobile phones, which add data after the image (MPF, gain maps, motion
photos) that `eof-check` reports as added by the camera.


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
| The seven LSB sets: covers | 7000 | 0 |
| The seven LSB sets: LSBR 0.40 | 7000 | 0 |
| The seven LSB sets: sequential LSBR 0.10 (random message) | 7000 | 0 |
| Uncompressed images of an Ubuntu system, `/usr/share` (PNG, BMP, TIFF, PGM, PPM) | 9572 | 0 |

In another 6527 uncompressed images of software repositories the only false
positive was a synthetic texture used to test the DXT5 decoder of Pillow.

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
The WS terms of each pixel [7, 8] (all its channels, the border predicted by
reflection) are accumulated in the scan orders of the tools (rows from the
top, rows from the bottom as stored in BMP files, columns), as the WS
residuals that locate the payload in [16], and for every prefix the WS
estimate of the prefix is compared with that of the rest: a two-sample
statistic with the standard error of the sums of the WS terms. The prefix
where it peaks is the length of the message, a change point as in the
analysis of sequential embedding of [17]. A message is reported when the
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
than one bit per sample. About 0.3 s per 512x512 image.


## JPEG compatibility

Command `jpeg-compatibility` (also run by `auto`). Many PNG or BMP images
are decompressed JPEG. Each 8x8 block of their luminance is then exactly
what the decoder gives for some integer coefficients times the quantization
table, and a pixel changed after the decompression makes its block
incompatible with any JPEG [12]. The attack finds the 8x8 grid (the image
can be cropped) and the table (a libjpeg table of quality 30 to 100, or one
estimated frequency by frequency, as cameras use [13]), recompresses each
block and checks whether the decoder gives back exactly the same pixels. The
integer inverse DCTs of libjpeg (`islow`, the default of libjpeg and
libjpeg-turbo, and `ifast`) are reproduced exactly and the float one
approximately; the one that explains more blocks is used. In color, the
luminance computed from the decoded RGB differs from the integer luminance
of the decoder by at most 0.5, so rounding it gives it back. Blocks with
clipped pixels (0 or 255) are not used, and when the rounding of a
coefficient is doubtful the other rounding is also tried. Unlike the
classifier on block histograms of [14], there is no training: a block is
compatible or not.

The verdict is "hidden data" from 10 incompatible blocks (20 with the float
inverse DCT and 50 with the fast integer one, which are not reproduced
exactly). It detects any change of the pixels after the decompression, also
LSB matching, HILL or S-UNIWARD and very short messages, but also an edit
of the image: the result says that the pixels were modified, not by what.
With qualities of 93 or more the table has steps of 1 and the rounding of
the coefficients is ambiguous, so there is no verdict; for qualities 99 and
100 the reverse JPEG compatibility attack [15] would be needed (not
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
more, or 100, whose JPEG history cannot be seen). The five images of the
other sets that come from a JPEG are two photographs of DIV2K and CLIC
professional (crops 0507 and ugur-gurcuoglu-98840) that were saved as JPEG
of quality 71 and edited afterwards: the attack is right that the pixels
were modified. About 1-2 s per image of 512x512.


## Not measured

- `triples`: implemented in Octave, slower; not included.
- `bit-planes`: a visual tool, without a verdict.
- `brute-force-*`: they find the password if it is in the list.


## Reproducing the measurements

The scripts are in [testing/attacks](testing/attacks): `prepare.py` builds
the image sets, `experiments.py` runs the attacks, `analyze.py` prints the
tables of this page, `lsb_messages.py` those of the messages in the LSBs,
`ws_sequential.py` those of the sequential messages located by WS and
`jpeg_compatibility.py` those of the JPEG compatibility attack (the other decoders need jpeglib). They need BOSSbase 1.01, the first part of the BOWS2
originals (`bows2-1g.tar.gz`), `DIV2K_valid_HR.zip` and
`DIV2K_train_HR.zip`, the CLIC 2020 mobile and professional zips (train and
valid), the external code of Aletheia (`./aletheia.py download-external`),
Java and the `v0.3` tag of the repository (`git fetch --tags`), from which
the ALASKA2 JPEG covers are taken. The ALASKA v2 images are downloaded by
`prepare.py`:

```bash
BOSSBASE_DIR=/path/BOSSbase_1.01 BOWS2_TGZ=/path/bows2-1g.tar.gz \
DIV2K_ZIP=/path/DIV2K_valid_HR.zip DIV2K_TRAIN_ZIP=/path/DIV2K_train_HR.zip \
CLIC_DIR=/path/CLIC ALASKA_DIR=/path/ALASKA_v2 \
SYSTEM_IMAGES=/usr/share testing/attacks/run.sh
```

The results are written to `/tmp/aletheia-attacks-eval` (`ATTACKS_EVAL_DIR`).
With 14 workers (`WORKERS`) it takes about a day. The image selections and
the random embeddings use fixed seeds, but F5 and the system images depend
on the machine, so those numbers can change slightly.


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
