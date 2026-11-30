# Attacks: measured performance

This page reports how well the attacks of Aletheia that do not use trained
models work: the structural attacks to LSB replacement, the calibration
attack to F5, the double JPEG compression detector and the checks for data
after the end of the image and in the metadata. The trained models are
documented in [aletheia-models](aletheia-models/README.md).

All the numbers were measured on 2026-11-30 with the code of this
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
6. [Not measured](#not-measured)
7. [Reproducing the measurements](#reproducing-the-measurements)
8. [References](#references)


## Image sets

| Set | Images | Description |
|-----|--------|-------------|
| BOSSbase | 1000 | Random sample (seed 0) of BOSSbase 1.01 [[1](#references)], 512x512 grayscale, never compressed |
| DIV2K | 200 | Two 512x512 crops (center and top-left) of each of the 100 validation images of DIV2K [[2](#references)], color |
| ALASKA2 | 500 | Cover images of ALASKA2 [[3](#references)] from the test part of the split used to train the models of Aletheia (not used for training). JPEG with a single compression, quality 75 (168), 90 (170) and 95 (162) |

**Payload.** In LSB replacement and LSB matching, the payload is the
fraction of pixel values (of each channel) that carry a message bit, chosen
at random. In F5 it is the number of message bits per nonzero AC DCT
coefficient, as in `f5-sim`. F5 is the original Java implementation of
Westfeld.

**Metrics.** *FP* is the percentage of covers reported as stego (false
positives). *Detection* is the percentage of stego images reported as stego.
*AUC* is the area under the ROC curve, which does not depend on the
threshold (0.5 is a random guess, 1 a perfect detector). For color images,
an image is reported as stego if any channel is, as the commands do.


## Structural attacks to LSB replacement

Commands `spa`, `rs`, `ws` and `aump`. The thresholds are 0.05 of estimated
payload for SPA, RS and WS and 3 of statistic for AUMP. The `auto` command
shows the payload estimated by WS.

### Grayscale images (BOSSbase, 1000 covers)

| Attack | FP | LSBR 0.05 | LSBR 0.10 | LSBR 0.20 | LSBR 0.40 | LSBM 0.40 |
|--------|----|-----------|-----------|-----------|-----------|-----------|
| SPA    | 6.3% | 58.0% (AUC 0.932) | 98.9% (0.979) | 100% (0.999) | 100% (1.000) | 9.7% (0.538) |
| RS     | 3.2% | 42.2% (0.952) | 99.1% (0.986) | 100% (0.999) | 100% (1.000) | 7.6% (0.528) |
| WS     | 1.8% | 65.4% (0.978) | 99.3% (0.995) | 100% (1.000) | 100% (1.000) | 6.2% (0.552) |
| AUMP   | 2.3% | 85.2% (0.966) | 97.3% (0.991) | 99.5% (0.998) | 100% (1.000) | 1.2% (0.507) |

The four attacks detect LSB replacement from a payload of 0.10 with
almost no errors. LSB matching is not detected (AUC close to 0.5), as
expected: these attacks are specific to LSB replacement.

Threshold that gives 5% of false positives on these covers, and detection
with it: SPA 0.056 (LSBR 0.05: 40%), RS 0.041 (76%), WS 0.025 (98%), AUMP
1.86 (92%). WS and AUMP are the best attacks for small payloads.

### Color images (DIV2K, 200 covers)

| Attack | FP | LSBR 0.10 | LSBR 0.40 |
|--------|----|-----------|-----------|
| SPA    | **31.0%** | 100% (AUC 0.843) | 100% (0.979) |
| RS     | **28.0%** | 100% (0.868) | 100% (0.978) |
| WS     | **17.0%** | 100% (0.943) | 100% (0.995) |
| AUMP   | 6.0% | 93.5% (0.964) | 99.5% (0.994) |

**On these images the default thresholds of SPA, RS and WS give many false
positives.** The thresholds that give 5% of false positives are much higher
(SPA 0.291, RS 0.245, WS 0.139, AUMP 3.27), and with them only AUMP still
detects a payload of 0.10 (SPA 8%, RS 8%, WS 27%, AUMP 92%). Natural color
photographs, which have been processed (demosaicing, resizing), differ from
BOSSbase much more than the payload of a small message. AUMP is the most
robust of the four.

### Payload estimation

Median estimated payload / mean absolute error, average of the channels:

| Attack | LSBR 0.05 | LSBR 0.10 | LSBR 0.20 | LSBR 0.40 |
|--------|-----------|-----------|-----------|-----------|
| SPA    | 0.053 / 0.017 | 0.102 / 0.016 | 0.202 / 0.015 | 0.402 / 0.014 |
| RS     | 0.048 / 0.013 | 0.095 / 0.014 | 0.191 / 0.017 | 0.388 / 0.020 |
| WS     | 0.054 / 0.012 | 0.106 / 0.016 | 0.208 / 0.023 | 0.408 / 0.031 |
| AUMP   | 0.048 / 0.012 | 0.096 / 0.015 | 0.192 / 0.022 | 0.379 / 0.038 |

(BOSSbase. On DIV2K the errors are about twice as large, and AUMP
underestimates the payload 0.40 by about 14%: median 0.345.)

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

200 DIV2K crops (never compressed as JPEG), compressed by F5 with its
default quality 80:

| Images | Reported as F5 |
|--------|----------------|
| Covers compressed with quality 80, no message | 11.5% |
| F5, payload 0.10 / 0.20 / 0.40 | 28.4% / 68.0% / 93.0% |

On these images the false positives are higher than on ALASKA2, and the
calibration finds a double compression that does not exist in about a third
of them (without the correction: FP 15.0%, detection 39.3% / 80.5% /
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
| DIV2K (PNG) | 200 | 0 | 0 | 0 |
| Images of an Ubuntu system (JPEG, PNG, GIF) | 46717 | 1 | 0 | 9 |

The positives on the system images are not hidden data: a single `\r`
byte after a PNG (reported as hidden text), four PNG diagrams of draw.io,
which store the diagram in an `mxfile` text chunk, four PNG files with an
unknown `caNv` chunk and a texture of GIMP with a binary JPEG comment.
Both commands are exact by construction for the cases they look for (a
ZIP after the image, or in a comment, is always found), so only their false
positives are measured. They have not been measured with photographs of
mobile phones, which add data after the image (MPF, gain maps, motion
photos) that `eof-check` reports as added by the camera.


## Not measured

- `triples`: implemented in Octave, slower; not included.
- `bit-planes`: a visual tool, without a verdict.
- `brute-force-*`: they find the password if it is in the list.


## Reproducing the measurements

The scripts are in [testing/attacks](testing/attacks): `prepare.py` builds
the image sets, `experiments.py` runs the attacks and `analyze.py` prints the
tables of this page. They need BOSSbase 1.01, `DIV2K_valid_HR.zip`, the
external code of Aletheia (`./aletheia.py download-external`), Java and the
`v0.3` tag of the repository (`git fetch --tags`), from which the ALASKA2
images are taken:

```bash
BOSSBASE_DIR=/path/BOSSbase_1.01 DIV2K_ZIP=/path/DIV2K_valid_HR.zip \
SYSTEM_IMAGES=/usr/share testing/attacks/run.sh
```

The results are written to `/tmp/aletheia-attacks-eval` (`ATTACKS_EVAL_DIR`).
With 10 workers (`WORKERS`) it takes several hours. The random embeddings
use fixed seeds, but F5 and the system images depend on the machine, so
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
   (Kaggle).

4. J. Lukáš and J. Fridrich. Estimation of Primary Quantization Matrix in
   Double Compressed JPEG Images. Digital Forensic Research Workshop
   (DFRWS), 2003.

5. A. C. Popescu and H. Farid. Statistical Tools for Digital Forensics.
   Information Hiding (IH), LNCS 3200, 2004.

6. J. Fridrich, M. Goljan and D. Hogea. Steganalysis of JPEG Images:
   Breaking the F5 Algorithm. Information Hiding (IH), LNCS 2578, 2002.
