# Sample-image fixtures

This directory is a compact, deterministic test corpus.  It is intended to
exercise Aletheia commands, not to estimate detection performance.  All cover
images are 512x512 RGB images selected from the previously shipped ALASKA2
test material; their source identifiers are recorded in `manifest.json`.

| Directory | Contents | Commands covered |
| --- | --- | --- |
| `auto/spatial` | 6 covers, their LSBR counterparts and 6 LSBM, HILL and S-UNIWARD stegos | `auto`, structural attacks and bitmap tools |
| `auto/jpeg` | 6 covers and 8 Steghide, nsF5, J-UNIWARD and F5 stegos | `auto`, `calibration`, JPEG tools |
| `input/spatial-color` | 16 PNG RGB covers | all spatial embedding simulators; SRM/SRMQ1/SCRMQ1 |
| `input/jpeg-color` | 16 JPEG RGB covers | all JPEG embedding simulators; GFR/DCTR |
| `input/spatial-gray` | 8 grayscale PNG covers (the first 8 of `spatial-color`) | `e4s-predict` and other grayscale models |
| `input/special` | grayscale, RGBA, EXIF, palette, appended-data, metadata, bit-plane and high-pass fixtures | format-specific tools (`rm-alpha`, `print-metadata`, `eof-check`, `eof-extract`, `metadata-check`, `metadata-extract`, `bit-planes`, `lsb-check`, `lsb-extract`, `jpeg-compatibility`, `double-compression`, `hpf`) |
| `pairs/spatial` | 16 matching PNG cover/LSBR-stego files | `print-diffs`, `split-sets`, ML smoke runs |
| `pairs/jpeg` | 16 matching JPEG cover/coefficient-change files | `print-dct-diffs`, `split-sets`, ML smoke runs |
| `pairs/dci` | 16 matching JPEG cover/stego/double-stego files | `split-sets-dci`, DCI workflows |
| `bruteforce` | F5, Steghide, OutGuess and OpenStego stegos plus a known wordlist | all `brute-force-*` commands |
| `qim/spatial` | 6 never-compressed PNG covers and 10 stegos of the robust QIM simulators for bitmaps | QIM simulators, `qim-check` |
| `qim/crop` | the 16 images of `qim/spatial` cropped by a few pixels at the top and at the left | `qim-check` with the grid of the embedding shifted |
| `qim/jpeg` | 6 JPEG covers and 8 stegos of the robust QIM simulators for JPEG | JPEG QIM simulators, `qim-check` |
| `synthetic` | 5 synthetic covers (diagram, chart, screenshot, icon, grayscale schematic) and 8 stegos with ±1 changes | `synthetic-check` |
| `transparency` | 2 RGBA covers with a transparent background and 6 stegos with data in the transparent pixels or in the alpha channel | `transparency-check`, `transparency-extract`, LSB attacks without the transparent pixels |
| `tools` | one stego of each tool whose signature is detected: OpenStego, Steghide, SilentEye, PixelKnot, Invisible Secrets and Camouflage | `openstego-check`, `openstego-extract`, `steghide-check`, `silenteye-check`, `silenteye-extract`, `metadata-check`, `eof-check` |

## What each image is

All the photographs come from 16 ALASKA2 images, always 512x512 RGB and named by their
ALASKA2 identifier (`00084`, `00124`, ...; the list is in `manifest.json`). The JPEG
version of each one is the original ALASKA2 file; the PNG version has exactly the same
pixels, decompressed from that JPEG, so every PNG cover is a decompressed JPEG (the
`jpeg-compatibility` attack can tell).

JPEG quality of each cover:

| Quality | Images |
| --- | --- |
| 75 | 00124, 00312, 00940, 01317, 01530, 01953 |
| 90 | 00084, 00604, 00759, 01682, 02260 |
| 95 | 00420, 00833, 01194, 01294, 01307 |

### `auto/spatial`

Six covers, each with a stego made from it at payload 0.40. Run `auto` on the directory
to see each column detect its own method.

| File | What it is |
| --- | --- |
| `NNNNN_cover.png` | the cover (00084, 00124, 00312, 00420, 00604, 00759) |
| `NNNNN_lsbr.png` | LSB replacement, payload 0.40 (the same file as `pairs/spatial/stego-lsbr/NNNNN.png`) |
| `00084_lsbm.png`, `00124_lsbm.png` | LSB matching (`lsbm-sim`) |
| `00312_hill.png`, `00420_hill.png` | HILL (`hill-color-sim`) |
| `00604_uniw.png`, `00759_uniw.png` | S-UNIWARD (`s-uniward-color-sim`) |

### `auto/jpeg`

The same six covers as JPEG, with stegos at payload 0.40.

| File | What it is |
| --- | --- |
| `NNNNN_cover.jpg` | the cover |
| `00084_steghide.jpg`, `00124_steghide.jpg` | Steghide (`steghide-color-sim`) |
| `00312_nsf5.jpg`, `00420_nsf5.jpg` | nsF5 (`nsf5-color-sim`) |
| `00604_juniw.jpg`, `00759_juniw.jpg` | J-UNIWARD (`j-uniward-color-sim`) |
| `00124_f5.jpg`, `00312_f5.jpg` | F5 of Westfeld (`f5-sim`), from the quality 75 covers |

The stegos are random embeddings: making them again gives different files.

### `qim/spatial`

Robust embedding, as in watermarking: six covers that were never compressed
(ALASKA2, TIFF version, saved as PNG) and two stegos of each QIM simulator
for bitmaps, at payload 0.40 and with the default step (16; 40 in STDM). All
of them change only the luminance and keep the message after a JPEG
recompression of quality 90 (STDM even of quality 75). The covers are not
the ones of `auto`: those are decompressed JPEG, whose 8x8 grid hides the
lattice of QIM (`qim-check` then gives no verdict and refers to
`jpeg-compatibility`).

| File | What it is |
| --- | --- |
| `NNNNN_cover.png` | the cover (ALASKA2 07900, 22203, 36088, 49744, 64185, 76230) |
| `07900_qim-dct.png`, `22203_qim-dct.png` | QIM in the mid-frequency 8x8 DCT coefficients, without dither (`qim-dct-sim`) |
| `36088_qim-dct-dither.png`, `49744_qim-dct-dither.png` | dither modulation: QIM with a secret dither per coefficient (`qim-dct-dither-sim`) |
| `64185_dc-qim-dct.png`, `76230_dc-qim-dct.png` | distortion-compensated QIM, alpha 0.7, with a secret dither (`dc-qim-dct-sim`) |
| `07900_stdm-dct.png`, `36088_stdm-dct.png` | spread transform dither modulation, one bit per block (`stdm-dct-sim`) |
| `49744_qim-dwt.png`, `76230_qim-dwt.png` | QIM in the HL and LH subbands of level 2 of the Haar wavelet (`qim-dwt-sim`) |

In flat areas, the change shows at high zoom as a fine texture of 8x8 blocks.

### `qim/crop`

The covers and stegos of `qim/spatial` cropped after the embedding: the
first rows and columns are removed (`_crop-DY-DX` in the name: DY rows at the
top, DX columns at the left), so the 8x8 grid of the DCT and the grid of the
wavelet no longer start at pixel (0, 0). `qim-check` searches the grid of
each domain, and gives the same verdicts as with `qim/spatial`. The images
were not recompressed: the pixels are the same as in `qim/spatial`.

| File | What it is |
| --- | --- |
| `NNNNN_cover_crop-DY-DX.png` | a cover of `qim/spatial`, cropped |
| `NNNNN_<simulator>_crop-DY-DX.png` | the stego of `qim/spatial` with the same name, cropped |

### `qim/jpeg`

The same six covers as JPEG and two stegos of each QIM simulator for JPEG,
at payload 0.40 and with the default step in steps of the quantization table
(4; 8 in DC-QIM and STDM). They change the quantized luminance coefficients
and keep the quantization tables, so the message survives a recompression
with the same or a higher quality.

| File | What it is |
| --- | --- |
| `NNNNN_cover.jpg` | the cover (the same as `input/jpeg-color`; quality 75: 00124, 00312; 90: 00084, 00604, 00759; 95: 00420) |
| `00124_qim-jpeg.jpg`, `00084_qim-jpeg.jpg` | QIM without dither: the coefficients that carry a bit end in 4Z or 4Z+2 (`qim-jpeg-sim`) |
| `00312_qim-jpeg-dither.jpg`, `00604_qim-jpeg-dither.jpg` | dither modulation with a secret integer dither (`qim-jpeg-dither-sim`) |
| `00759_dc-qim-jpeg.jpg`, `00420_dc-qim-jpeg.jpg` | distortion-compensated QIM, alpha 0.7 (`dc-qim-jpeg-sim`) |
| `00124_stdm-jpeg.jpg`, `00420_stdm-jpeg.jpg` | spread transform dither modulation, one bit per block (`stdm-jpeg-sim`) |

With quality 75 the steps are large and the change is visible: textures turn
into a mesh of DCT patterns. With quality 90 or 95 it is hardly visible.

All the QIM stegos are random embeddings (a new key and message each time).

### `transparency`

Two covers of `qim/spatial` (never compressed) cut out as a circle of radius
230 with an anti-aliased edge: outside it, fully transparent pixels (alpha 0).
In `07900_cover.png` the transparent pixels are black, as most encoders write
them; in `22203_cover.png` they keep the photograph, as some editors do (GIMP
can save the color of the transparent pixels). Made with a fixed seed.

| File | What it is | Expected result |
| --- | --- | --- |
| `07900_cover.png`, `22203_cover.png` | the covers | `transparency-check`: nothing found (constant color; several colors without noise) |
| `07900_transparent-text.png` | a 113-character text in the bytes of R, G, B of the transparent pixels, from the first one (rows from the top) | `transparency-check`: the text; `transparency-extract` saves it. Nothing visible changes |
| `22203_transparent-random.png` | 2048 random bytes (an encrypted message) in the bytes of the first transparent pixels, over the photograph | `transparency-check`: random bytes |
| `07900_transparent-lsbr.png` | random bits in the LSB of R, G, B of all the transparent pixels | `transparency-check`: LSB noise in the transparent pixels; `ws`: nothing (they are left out) |
| `07900_rgb-lsbr.png` | LSB replacement 0.40 in R, G, B of all the pixels, as a tool that ignores the alpha channel | `ws`: hidden data; `transparency-check`: LSB noise in the transparent pixels |
| `22203_alpha-lsbr.png` | LSB replacement 0.40 in the alpha channel, random positions | `transparency-check`: LSB noise in the alpha channel |
| `07900_alpha-text.png` | the same text in bit 0 of the alpha channel from the first pixel | `transparency-check`: LSB noise in the alpha channel; `lsb-check`: the text (layout `b1,A,rows,msb`) |

### `synthetic`

Synthetic images drawn for these tests (no third-party artwork): flat colors,
antialiased shapes and text (drawn at 4x and reduced, as a renderer does),
512x512. The stegos change pixels by ±1; `synthetic-check` finds them in the
flat areas. The photographs of the other directories get no verdict.

| File | What it is | Expected result |
| --- | --- | --- |
| `diagram_cover.png`, `chart_cover.png`, `screenshot_cover.png`, `gray_cover.png` | a diagram with boxes and arrows, a bar chart, a settings window and a grayscale schematic (RGB; the last one gray) | `synthetic-check`: no hidden data |
| `icon_cover.png` | an icon with a transparent background (RGBA) | `synthetic-check`: no hidden data (only the opaque pixels are analyzed) |
| `diagram_lsbm.png` | LSB matching 0.05 (`lsbm-sim`) | `synthetic-check`: hidden data (scattered 254 in the white background) |
| `chart_lsbm.png`, `gray_lsbm.png` | LSB matching 0.10 (`lsbm-sim`) | `synthetic-check`: hidden data |
| `screenshot_lsbm-blue.png` | LSB matching 0.10 in the blue channel only | `synthetic-check`: hidden data, channel B |
| `screenshot_lsbr.png` | LSB replacement 0.10 (`lsbr-sim`, 5% of the values changed) | `synthetic-check`: hidden data (LSB replacement is also a ±1 change); `ws`: hidden data, estimated payload 0.19 (0.00 in the cover) |
| `icon_lsbm.png` | LSB matching 0.10 in R, G, B of the opaque pixels (alpha unchanged) | `synthetic-check`: hidden data |
| `diagram_hill.png` | HILL 0.40 (`hill-color-sim`) | `synthetic-check`: hidden data |
| `chart_uniw.png` | S-UNIWARD 0.40 (`s-uniward-color-sim`) | `synthetic-check`: hidden data |

The stegos are random embeddings: making them again gives different files.
Adaptive embedding with low payloads (0.05-0.10) is detected much less often
(README-ATTACKS.md). `qim-check` and `jpeg-compatibility` give no verdict on
all of them: they are synthetic images, where those attacks give false
positives.

### `input`

Covers for the embedding simulators and the feature extractors.

| Directory | What it is |
| --- | --- |
| `jpeg-color` | the 16 ALASKA2 JPEG files |
| `spatial-color` | the same 16 images as PNG (the decompressed JPEG) |
| `spatial-gray` | the first 8 of `spatial-color` converted to grayscale |

### `input/special`

Fixtures for format-specific tools. The cover each one is made from is in brackets.

| File | Purpose | Expected result |
| --- | --- | --- |
| `grayscale.png`, `grayscale.jpg` | grayscale images for the grayscale simulators and models (00084; the JPEG has quality 90) | |
| `rgba.png` | alpha channel handling (00124 with a constant alpha of 128) | |
| `metadata.jpg` | `print-metadata` (00084 with the Artist EXIF tag) | `metadata-check`: nothing suspicious |
| `animated.gif`, `palette.png` | palette images with 256 colors: the GIF is animated, 4 frames (00124, 00312, 00420, 00604) of 500 ms in a loop; the PNG comes from 00420 | rejected by the pixel-domain methods |
| `eof-payload.gif`, `.jpg`, `.png` | ZIP appended after the end of the image (the GIF is `animated.gif`, so the ZIP is after the last frame; the JPEG and PNG are 00124) | `eof-check`: hidden data; `eof-extract` recovers the ZIP |
| `eof-mpf.jpg` | multi-picture JPEG (second image after the first EOI, as cameras do; 00312 saved with quality 90) | `eof-check`: camera trailer, not hidden data |
| `f5-signature.jpg` | 40-byte message hidden with F5 (Westfeld), password `aletheia` (00420, quality 80, the F5 default) | `metadata-check`: F5 signature |
| `metadata-comment-zip.jpg` | ZIP stored as JPEG comment (00312 saved with quality 90) | `metadata-check`: hidden data indication; `metadata-extract` recovers the ZIP |
| `metadata-text-base64.png` | compressed PNG text chunk with 512 base64 characters (00312) | `metadata-check`: suspicious; `metadata-extract` saves the field and the 384 decoded bytes |
| `double-compression.jpg` | JPEG 00124 (quality 75) saved again with quality 90 | `double-compression`: detected, first quality about 75 (also in `eof-mpf.jpg` and `metadata-comment-zip.jpg`, made the same way from 00312) |
| `lsb-sequential-text.png` | ASCII text (17 KB) hidden sequentially in the LSB of the first 17% of the samples of 00420 (about 90 rows) | `bit-planes`: textured band at the top of bit 0; `lsb-check` finds the text and `lsb-extract` saves it |
| `lsb-flat.png` | synthetic image with flat areas (all LSB 0) and a random message in the LSB of the first 40% of the samples | `bit-planes`: noise over a black plane |
| `lsb-sequential-random.png` | 00604 with 1000 random bytes (an encrypted message) in bit 0 of RGB from the first pixel, rows from the top | `ws`: hidden data, sequential message of about 1050 bytes (the whole-image estimate alone, 0.02, would not detect it); `lsb-check`: nothing (not text or a known file); `jpeg-compatibility`: hidden data (the cover comes from a JPEG of quality 90) |
| `lsb-short-text.png` | 00124 with a 38-character text in bit 0 of RGB, rows from the top, with a decimal length and `:` before it (as Stegano writes it) | `ws`: nothing found; `lsb-check`: the text; `jpeg-compatibility`: hidden data (the cover comes from a JPEG of quality 75) |
| `lsb-zip-header.png` | 00312 with a ZIP in bits 1-0 of RGB after a 3-byte little-endian length (as stego-lsb writes it) | `lsb-check`: ZIP; `lsb-extract` recovers it |
| `jpeg-decoded-lsb.png` | 00759 (a decompressed JPEG of quality 90) with 64 random bytes in bit 0 of RGB from the first pixel | `ws` and `lsb-check`: nothing found; `jpeg-compatibility`: 15 blocks modified after the decompression |
| `hpf-hidden-text.png` | synthetic drawing (512x384) with the text "MEET AT NOON" written over the sky in a color 1 level above the background | `hpf` (gain 16): the text shows up as outlines |

### `pairs`

Cover/stego pairs with the same file name in each subdirectory, for the commands that
take two sets. All 16 images.

| Directory | What it is |
| --- | --- |
| `spatial/cover`, `spatial/stego-lsbr` | PNG covers and LSB replacement at payload 0.40 |
| `jpeg/cover`, `jpeg/stego-jpeg-coeff` | JPEG covers and the same files with one nonzero AC coefficient changed by one. Not a steganographic scheme: valid fixtures for the JPEG-pair and DCI code paths without an external MATLAB/Octave implementation. To run the actual J-UNIWARD, J-MiPOD, EBS, UED and nsF5 simulators, use `input/jpeg-color` |
| `dci/cover`, `dci/stego`, `dci/double` | JPEG covers, the `jpeg/stego-jpeg-coeff` files and those with a second AC coefficient changed (the "double" stego of DCI) |

### `bruteforce`

A known message hidden with a password from the wordlist, for the `brute-force-*`
commands.

| File | What it is |
| --- | --- |
| `steghide-password.jpg` | Steghide (00084) |
| `f5-password.jpg` | F5 of Westfeld (00312, saved by F5 with quality 90) |
| `outguess-password.jpg` | OutGuess (00124) |
| `openstego-password.png` | OpenStego (00084) |
| `message.txt` | the message hidden in all four |
| `passwords.txt` | wordlist of three passwords; the right one is `aletheia-test-password` |

### `tools`

The harmless `bruteforce/message.txt` hidden by each tool. The stego of
OpenStego with a password is the one of `bruteforce` (`openstego-check` with
the password), which also has a Steghide stego without encryption.

| File | What it is |
| --- | --- |
| `openstego.png` | OpenStego 0.8.6 without a password (00124) |
| `steghide.jpg` | Steghide 0.5.1 with the password `aletheia-test-password` and its default encryption, rijndael-128 cbc (00759) |
| `silenteye.bmp` | SilentEye, default configuration (00312), made by a transcription of its embedding: SilentEye has no command line |
| `pixelknot.jpg` | the Java encoder of F5 without a comment, the one of PixelKnot (00420, quality 90) |
| `invisible-secrets.jpg` | 00604 with a second comment that starts with the length of its data, the format of Invisible Secrets |
| `camouflage.jpg` | 00604 with data after the end and bytes 2 to 21 at zero, the format of Camouflage |

Examples:

```bash
./aletheia.py auto sample_images/auto/jpeg
./aletheia.py j-uniward-color-sim sample_images/input/jpeg-color 0.40 /tmp/aletheia-juniward
./aletheia.py qim-dct-dither-sim sample_images/input/spatial-color 0.40 /tmp/aletheia-qim
./aletheia.py qim-jpeg-sim sample_images/input/jpeg-color 0.40 /tmp/aletheia-qim-jpeg
./aletheia.py print-dct-diffs sample_images/pairs/jpeg/cover/00084.jpg sample_images/pairs/jpeg/stego-jpeg-coeff/00084.jpg
./aletheia.py split-sets sample_images/pairs/spatial/cover sample_images/pairs/spatial/stego-lsbr /tmp/aletheia-split 4 4 0 symlink
./aletheia.py split-sets-dci sample_images/pairs/dci/cover sample_images/pairs/dci/stego sample_images/pairs/dci/double /tmp/aletheia-dci 4 4 0
./aletheia.py eof-check sample_images/input/special
./aletheia.py metadata-check sample_images/input/special
./aletheia.py double-compression sample_images/input/special/double-compression.jpg
./aletheia.py bit-planes sample_images/input/special/lsb-sequential-text.png /tmp/aletheia-planes
./aletheia.py ws sample_images/input/special/lsb-sequential-random.png
./aletheia.py lsb-check sample_images/input/special
./aletheia.py lsb-extract sample_images/input/special/lsb-zip-header.png /tmp/aletheia-message.zip
./aletheia.py transparency-check sample_images/transparency
./aletheia.py transparency-extract sample_images/transparency/07900_transparent-text.png /tmp/aletheia-message.txt
./aletheia.py jpeg-compatibility sample_images/input/special/jpeg-decoded-lsb.png
./aletheia.py hpf sample_images/input/special/hpf-hidden-text.png /tmp/aletheia-hpf.png 16
./aletheia.py openstego-check sample_images/tools/openstego.png
./aletheia.py openstego-extract sample_images/tools/openstego.png /tmp/aletheia-message.txt
./aletheia.py silenteye-check sample_images/tools/silenteye.bmp
./aletheia.py metadata-check sample_images/tools
./aletheia.py eof-check sample_images/tools/camouflage.jpg
./aletheia.py steghide-check sample_images/tools/steghide.jpg
./aletheia.py steghide-check sample_images/bruteforce/steghide-password.jpg
./aletheia.py brute-force-openstego sample_images/bruteforce/openstego-password.png sample_images/bruteforce/passwords.txt
./aletheia.py brute-force-steghide sample_images/bruteforce/steghide-password.jpg sample_images/bruteforce/passwords.txt
./aletheia.py brute-force-f5 sample_images/bruteforce/f5-password.jpg sample_images/bruteforce/passwords.txt
./aletheia.py brute-force-generic 'steghide extract -sf sample_images/bruteforce/steghide-password.jpg -xf /tmp/aletheia-output.txt -p <PASSWORD> -f' sample_images/bruteforce/passwords.txt
```

For a functional test, use an output directory under `/tmp`; sample fixtures
are source data and should not be overwritten.  Sixteen pairs are sufficient
for command and one-epoch smoke tests, but never for reporting accuracy.

Every brute-force fixture contains the harmless `message.txt` payload.  The
wordlist is intentionally public and includes `aletheia-test-password`; it is
only a deterministic functional test, never a password example to reuse.
