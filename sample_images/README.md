# Sample-image fixtures

This directory is a compact, deterministic test corpus.  It is intended to
exercise Aletheia commands, not to estimate detection performance.  All cover
images are 512x512 RGB images selected from the previously shipped ALASKA2
test material; their source identifiers are recorded in `manifest.json`.

| Directory | Contents | Commands covered |
| --- | --- | --- |
| `auto/spatial` | 6 covers, their LSBR counterparts and 6 LSBM, HILL and S-UNIWARD stegos | `auto`, structural attacks and bitmap tools |
| `auto/jpeg` | 6 covers, valid JPEG coefficient-change counterparts and 8 Steghide, nsF5, J-UNIWARD and F5 stegos | `auto`, `calibration`, JPEG tools |
| `input/spatial-color` | 16 PNG RGB covers | all spatial embedding simulators; SRM/SRMQ1/SCRMQ1 |
| `input/jpeg-color` | 16 JPEG RGB covers | all JPEG embedding simulators; GFR/DCTR |
| `input/spatial-gray` | 8 grayscale PNG covers (the first 8 of `spatial-color`) | `e4s-predict` and other grayscale models |
| `input/special` | grayscale, RGBA, EXIF, palette, appended-data, metadata, bit-plane and high-pass fixtures (see below) | format-specific tools (`rm-alpha`, `print-metadata`, `eof-check`, `eof-extract`, `metadata-check`, `metadata-extract`, `bit-planes`, `lsb-check`, `lsb-extract`, `jpeg-compatibility`, `double-compression`, `hpf`) |
| `pairs/spatial` | 16 matching PNG cover/LSBR-stego files | `print-diffs`, `split-sets`, ML smoke runs |
| `pairs/jpeg` | 16 matching JPEG cover/coefficient-change files | `print-dct-diffs`, `split-sets`, ML smoke runs |
| `pairs/dci` | 16 matching JPEG cover/stego/double-stego files | `split-sets-dci`, DCI workflows |
| `bruteforce` | F5, Steghide, OutGuess and OpenStego stegos plus a known wordlist | all `brute-force-*` commands |

The images in `pairs/jpeg/stego-jpeg-coeff` are not claimed to be a named
steganographic scheme.  Each has a deterministic nonzero AC coefficient
change, so they are valid fixtures for JPEG-pair and DCI code paths without
requiring an external MATLAB/Octave implementation.  Use the images under
`input/jpeg-color` to run the actual J-UNIWARD, J-MiPOD, EBS, UED and nsF5
simulators.

The stegos in `auto/spatial` (`_lsbm`, `_hill`, `_uniw`) and `auto/jpeg`
(`_steghide`, `_nsf5`, `_juniw`, `_f5`) were made from the covers of the same
name with the Aletheia simulators at payload 0.40 (`_f5` with the real F5 of
Westfeld, through `f5-sim`, from the quality 75 covers), so that `auto` has something to
detect for each column.  They are random embeddings, not deterministic.

Fixtures in `input/special`:

| File | Purpose | Expected result |
| --- | --- | --- |
| `grayscale.png`, `grayscale.jpg` | grayscale simulators and models | |
| `rgba.png` | alpha channel handling | |
| `metadata.jpg` | `print-metadata` (Artist EXIF tag) | `metadata-check`: nothing suspicious |
| `animated.gif`, `palette.png` | palette images | rejected by the pixel-domain methods |
| `eof-payload.gif`, `.jpg`, `.png` | ZIP appended after the end of the image | `eof-check`: hidden data; `eof-extract` recovers the ZIP |
| `eof-mpf.jpg` | multi-picture JPEG (second image after the first EOI, as cameras do) | `eof-check`: camera trailer, not hidden data |
| `f5-signature.jpg` | 40-byte message hidden with F5 (Westfeld), password `aletheia` | `metadata-check`: F5 signature |
| `metadata-comment-zip.jpg` | ZIP stored as JPEG comment | `metadata-check`: hidden data indication; `metadata-extract` recovers the ZIP |
| `metadata-text-base64.png` | compressed PNG text chunk with 512 base64 characters | `metadata-check`: suspicious; `metadata-extract` saves the field and the 384 decoded bytes |
| `double-compression.jpg` | JPEG 00124 (quality 75) saved again with quality 90 | `double-compression`: detected, first quality about 75 (also in `eof-mpf.jpg` and `metadata-comment-zip.jpg`, made the same way from 00312) |
| `lsb-sequential-text.png` | ASCII text (17 KB) hidden sequentially in the LSB of the first 17% of the samples of 00420 (about 90 rows) | `bit-planes`: textured band at the top of bit 0; `lsb-check` finds the text and `lsb-extract` saves it |
| `lsb-flat.png` | synthetic image with flat areas (all LSB 0) and a random message in the LSB of the first 40% of the samples | `bit-planes`: noise over a black plane |
| `lsb-sequential-random.png` | 00604 with 1000 random bytes (an encrypted message) in bit 0 of RGB from the first pixel, rows from the top | `ws`: hidden data, sequential message of about 1050 bytes (the whole-image estimate alone, 0.02, would not detect it); `lsb-check`: nothing (not text or a known file); `jpeg-compatibility`: hidden data (the cover comes from a JPEG of quality 90) |
| `lsb-short-text.png` | 00124 with a 38-character text in bit 0 of RGB, rows from the top, with a decimal length and `:` before it (as Stegano writes it) | `ws`: nothing found; `lsb-check`: the text; `jpeg-compatibility`: hidden data (the cover comes from a JPEG of quality 75) |
| `lsb-zip-header.png` | 00312 with a ZIP in bits 1-0 of RGB after a 3-byte little-endian length (as stego-lsb writes it) | `lsb-check`: ZIP; `lsb-extract` recovers it |
| `jpeg-decoded-lsb.png` | 00759 (a decompressed JPEG of quality 90) with 64 random bytes in bit 0 of RGB from the first pixel | `ws` and `lsb-check`: nothing found; `jpeg-compatibility`: 15 blocks modified after the decompression |
| `hpf-hidden-text.png` | synthetic drawing with the text "MEET AT NOON" written over the sky in a color 1 level above the background | `hpf` (gain 16): the text shows up as outlines |

Examples:

```bash
./aletheia.py auto sample_images/auto/jpeg
./aletheia.py j-uniward-color-sim sample_images/input/jpeg-color 0.40 /tmp/aletheia-juniward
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
./aletheia.py jpeg-compatibility sample_images/input/special/jpeg-decoded-lsb.png
./aletheia.py hpf sample_images/input/special/hpf-hidden-text.png /tmp/aletheia-hpf.png 16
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
