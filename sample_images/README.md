# Sample-image fixtures

This directory is a compact, deterministic test corpus.  It is intended to
exercise Aletheia commands, not to estimate detection performance.  All cover
images are 512x512 RGB images selected from the previously shipped ALASKA2
test material; their source identifiers are recorded in `manifest.json`.

| Directory | Contents | Commands covered |
| --- | --- | --- |
| `auto/spatial` | 6 covers and their LSBR counterparts | `auto`, structural attacks and bitmap tools |
| `auto/jpeg` | 6 covers and valid JPEG coefficient-change counterparts | `auto`, JPEG tools |
| `input/spatial-color` | 16 PNG RGB covers | all spatial embedding simulators; SRM/SRMQ1/SCRMQ1 |
| `input/jpeg-color` | 16 JPEG RGB covers | all JPEG embedding simulators; GFR/DCTR |
| `input/special` | grayscale, RGBA, EXIF and EOF GIF fixtures | format-specific tools (`rm-alpha`, metadata, EOF) |
| `pairs/spatial` | 16 matching PNG cover/LSBR-stego files | `print-diffs`, `split-sets`, ML smoke runs |
| `pairs/jpeg` | 16 matching JPEG cover/coefficient-change files | `print-dct-diffs`, `split-sets`, ML smoke runs |
| `pairs/dci` | 16 matching JPEG cover/stego/double-stego files | `split-sets-dci`, DCI workflows |

The images in `pairs/jpeg/stego-jpeg-coeff` are not claimed to be a named
steganographic scheme.  Each has a deterministic nonzero AC coefficient
change, so they are valid fixtures for JPEG-pair and DCI code paths without
requiring an external MATLAB/Octave implementation.  Use the images under
`input/jpeg-color` to run the actual J-UNIWARD, J-MiPOD, EBS, UED and nsF5
simulators.

Examples:

```bash
./aletheia.py auto sample_images/auto/jpeg
./aletheia.py j-uniward-color-sim sample_images/input/jpeg-color 0.40 /tmp/aletheia-juniward
./aletheia.py print-dct-diffs sample_images/pairs/jpeg/cover/00084.jpg sample_images/pairs/jpeg/stego-jpeg-coeff/00084.jpg
./aletheia.py split-sets sample_images/pairs/spatial/cover sample_images/pairs/spatial/stego-lsbr /tmp/aletheia-split 4 4 0 symlink
./aletheia.py split-sets-dci sample_images/pairs/dci/cover sample_images/pairs/dci/stego sample_images/pairs/dci/double /tmp/aletheia-dci 4 4 0
```

For a functional test, use an output directory under `/tmp`; sample fixtures
are source data and should not be overwritten.  Sixteen pairs are sufficient
for command and one-epoch smoke tests, but never for reporting accuracy.
