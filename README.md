
# Aletheia: an open-source toolbox for steganalysis
[![DOI](https://joss.theoj.org/papers/10.21105/joss.05982/status.svg)](https://doi.org/10.21105/joss.05982)
[![Try it online](https://img.shields.io/badge/Try%20it%20online-stegoscan.com-2ea44f)](https://stegoscan.com)

> **Try it online, without installing anything:** [StegoScan](https://stegoscan.com)
> is a web tool based on Aletheia. Upload an image and it is analyzed in your
> browser: the image is never sent to a server.


## What is Aletheia?

Aletheia is an open source image steganalysis tool for the detection of hidden messages in images. To achieve its objectives, Aletheia uses state-of-the-art machine learning techniques. It is capable of detecting several different steganographic methods as for example F5, Steghide, LSB replacement, LSB matching and some kind of adaptive schemes.

Aletheia addresses two main needs. Firstly, it aims to provide specialized analysts with a tool that implements modern steganalysis algorithms, leveraging deep learning techniques. These algorithms are designed to effectively handle even the most advanced steganography techniques. Secondly, Aletheia serves as a valuable tool for researchers by simplifying the process of conducting experiments and comparing methods. It includes simulators for common algorithms as well as state-of-the-art steganography methods enabling researchers to prepare and evaluate their work efficiently.


## Examples:

#### JPEG images
```bash
./aletheia.py auto sample_images/auto/jpeg


                      F5^    Steghide      nsF5          J-UNIWARD * 
-----------------------------------------------------------------------
00604_cover.jpg        0.0     0.0  (1.0)   [0.8] (0.9)    0.4  (0.8) 
00420_nsf5.jpg         0.1     0.1  (0.8)   [0.9] (0.9)   [0.8] (0.6) 
00604_juniw.jpg        0.0     0.0  (1.0)   [0.8] (0.8)   [0.9] (0.6) 
00124_steghide.jpg     0.0    [0.9] (1.0)   [0.9] (0.8)    0.4  (0.9) 
00312_f5.jpg          [0.4]    0.1  (0.9)   [0.9] (0.5)   [0.9] (0.8) 
00420_cover.jpg        0.0     0.0  (1.0)    0.4  (0.9)   [0.6] (0.8) 
00312_cover.jpg        0.0     0.0  (1.0)    0.1  (0.6)    0.1  (1.0) 
00084_steghide.jpg     0.0    [0.9] (0.9)   [0.7] (0.8)   [0.6] (0.8) 
00759_juniw.jpg        0.0     0.0  (1.0)    0.5  (0.7)   [0.8] (0.5) 
00124_cover.jpg        0.0     0.0  (1.0)    0.1  (1.0)    0.4  (0.8) 
00124_f5.jpg          [0.2]    0.0  (1.0)   [0.9] (0.5)   [0.9] (0.7) 
00312_nsf5.jpg         0.1     0.0  (1.0)   [0.9] (0.6)   [0.9] (0.5) 
00084_cover.jpg        0.0     0.0  (1.0)    0.2  (1.0)   [0.7] (0.7) 
00759_cover.jpg        0.0     0.0  (1.0)    0.4  (0.7)   [0.7] (0.5) 

Data after the end of the image: none
Robust steganography (QIM): none
Metadata:
  00312_f5.jpg: Hidden data indication: F5 signature: gd-jpeg comment written by the Java encoder of F5, not by gd/libjpeg
  00124_f5.jpg: Hidden data indication: F5 signature: gd-jpeg comment written by the Java encoder of F5, not by gd/libjpeg

 *  Probability of steganographic content using the indicated method
    (shown at most as 0.9).
( ) Accuracy (confidence) of the results using the DCI-SI technique.
 ^  Instead of the probability: in LSBR the estimated payload (WS; '-' if
    the image does not fit the attack), and in F5 the calibration beta
    (modified nonzero AC coefficients, from 0.10).


```

#### Uncompressed images
```bash
$ ./aletheia.py auto sample_images/auto/spatial


                      LSBR^   LSBM          HILL          UNIWARD *
--------------------------------------------------------------------
00759_uniw.png         0      0.0  (1.0)   [0.7] (0.8)   [0.9] (0.9)
00084_lsbr.png       [0.36]  [0.9] (1.0)   [0.9] (0.5)   [0.9] (1.0)
00084_cover.png        0      0.0  (1.0)    0.1  (0.9)    0.1  (0.7)
00420_cover.png        0      0.0  (1.0)    0.0  (1.0)    0.0  (1.0)
00420_lsbr.png       [0.39]  [0.9] (0.9)   [0.9] (0.7)   [0.9] (0.6)
00124_lsbr.png       [0.39]  [0.9] (1.0)   [0.9] (0.5)   [0.9] (0.9)
00124_cover.png        0      0.0  (1.0)    0.0  (1.0)    0.0  (1.0)
00084_lsbm.png         0     [0.9] (1.0)   [0.9] (0.5)   [0.9] (1.0)
00759_cover.png        0      0.0  (1.0)    0.1  (1.0)    0.2  (0.9)
00124_lsbm.png         0     [0.9] (1.0)   [0.9] (0.5)   [0.9] (0.9)
00604_uniw.png         0      0.0  (1.0)   [0.9] (0.7)   [0.9] (0.7)
00604_cover.png        0      0.0  (1.0)    0.0  (1.0)    0.0  (0.7)
00604_lsbr.png       [0.38]  [0.9] (1.0)   [0.9] (0.5)   [0.9] (0.5)
00312_hill.png         0      0.4  (0.9)   [0.9] (1.0)   [0.9] (0.5)
00312_cover.png        0      0.0  (1.0)    0.0  (1.0)    0.0  (1.0)
00312_lsbr.png       [0.48]  [0.9] (1.0)   [0.9] (0.5)   [0.9] (1.0)
00420_hill.png         0      0.2  (0.9)   [0.9] (1.0)   [0.9] (0.6)
00759_lsbr.png       [0.38]  [0.9] (1.0)   [0.9] (0.9)   [0.9] (0.7)

Data after the end of the image: none
Message in the LSBs: none
Sequential message in the LSBs (WS by prefixes): none
JPEG compatibility (images that come from a JPEG):
  00759_uniw.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 2048 of 2775 blocks were modified after the decompression
  00084_lsbr.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 4015 of 4016 blocks were modified after the decompression
  00084_cover.png: No hidden data found: the image comes from a JPEG (libjpeg quality 90), and all its blocks are compatible
  00420_cover.png: No verdict: it comes from a JPEG (libjpeg quality 95), but the quality is too high for the attack
  00420_lsbr.png: No verdict: it comes from a JPEG (libjpeg quality 95), but the quality is too high for the attack
  00124_lsbr.png: Hidden data found: the image comes from a JPEG (libjpeg quality 75), and 4096 of 4096 blocks were modified after the decompression
  00124_cover.png: No hidden data found: the image comes from a JPEG (libjpeg quality 75), and all its blocks are compatible
  00084_lsbm.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 4014 of 4014 blocks were modified after the decompression
  00759_cover.png: No hidden data found: the image comes from a JPEG (libjpeg quality 90), and all its blocks are compatible
  00124_lsbm.png: Hidden data found: the image comes from a JPEG (libjpeg quality 75), and 4095 of 4096 blocks were modified after the decompression
  00604_uniw.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 2895 of 4001 blocks were modified after the decompression
  00604_cover.png: No hidden data found: the image comes from a JPEG (libjpeg quality 90), and all its blocks are compatible
  00604_lsbr.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 4004 of 4004 blocks were modified after the decompression
  00312_hill.png: Hidden data found: the image comes from a JPEG (libjpeg quality 75), and 2574 of 4081 blocks were modified after the decompression
  00312_cover.png: No hidden data found: the image comes from a JPEG (libjpeg quality 75), and all its blocks are compatible
  00312_lsbr.png: Hidden data found: the image comes from a JPEG (libjpeg quality 75), and 4078 of 4080 blocks were modified after the decompression
  00420_hill.png: No verdict: it comes from a JPEG (libjpeg quality 95), but the quality is too high for the attack
  00759_lsbr.png: Hidden data found: the image comes from a JPEG (libjpeg quality 90), and 2834 of 2834 blocks were modified after the decompression
Robust steganography (QIM): none
Metadata: nothing suspicious

 *  Probability of steganographic content using the indicated method
    (shown at most as 0.9).
( ) Accuracy (confidence) of the results using the DCI-SI technique.
 ^  Instead of the probability: in LSBR the estimated payload (WS; '-' if
    the image does not fit the attack), and in F5 the calibration beta
    (modified nonzero AC coefficients, from 0.10).
    To inspect the bit planes of an uncompressed image:
    ./aletheia.py bit-planes <image> <output-dir>


```


#### Quick scan of a directory
The checks that do not need a model, on every image of a directory and its
subdirectories, with one line per image: data after the end of the image,
metadata and encoder signatures, messages in the LSBs, OpenStego, SilentEye,
transparency, LSB matching in synthetic images and LSB replacement (WS
confirmed by AUMP, always shown as possible: it is a statistical estimate).
With a CSV file as the last argument, the results are also saved there.

```bash
$ ./aletheia.py scan sample_images/tools
camouflage.jpg: Hidden data detected: Hidden data found after the end of the image: 108 bytes at offset 85296, data of Camouflage
invisible-secrets.jpg: Hidden data detected: Invisible Secrets signature: JPEG comment with the length of its own data
openstego.png: Hidden data detected: OpenStego (RandomLSB) header, message 'message.txt', 86 bytes, compressed
pixelknot.jpg: Possible hidden data: Encoded with the Java encoder of F5 without a comment, as PixelKnot (F5 for Android) writes it
silenteye.bmp: Hidden data detected: SilentEye data, UTF-8 text, 86 bytes (header signature, equi, 3 bits of RGB)
steghide.jpg: Nothing found

Hidden data detected: 4, Possible hidden data: 1, Nothing found: 1, Not checked: 0
Only the quick checks were run: an image without findings may still
contain data hidden by adaptive methods (use auto on it).
```

The image of Steghide is not found by the quick checks: `steghide-check`
tries all its seeds, and `auto` runs the models.


## Documentation

- [Installation](/INSTALL.md)
- Doc by example:
	* [Introduction to steganalysis using Aletheia](https://daniellerch.me/stego/aletheia/current/intro-en/)
   * [Identifying the steganographic scheme](https://daniellerch.me/stego/aletheia/current/identify-en)
	* [Practical attack on Steghide](https://daniellerch.me/stego/aletheia/current/steghide-attack-en/)
	* [Practical attack on F5](https://daniellerch.me/stego/aletheia/current/f5-attack-en/)
	* [Practical attack on LSB replacement: OpenStego and OpenPuff](https://daniellerch.me/stego/aletheia/current/lsbr-attack-en/)
	* [Detection of robust steganography (QIM)](https://daniellerch.me/stego/aletheia/current/qim-attack-en/)
	* [Data hidden in the transparent pixels and in the alpha channel](https://daniellerch.me/stego/aletheia/current/transparency-attack-en/)
	* [LSB matching in synthetic images](https://daniellerch.me/stego/aletheia/current/synthetic-attack-en/)
	* [Signatures of steganography tools](https://daniellerch.me/stego/aletheia/current/tool-signatures-en/)
   * [Solving Stego-Puzzles with Aletheia](https://daniellerch.me/stego/aletheia/current/stego-puzzles-en/)
   * [Comparison of Image Steganography Tools](https://daniellerch.me/stego/aletheia/current/tool-comparison-en/).
   * [Training models for Aletheia](https://daniellerch.me/stego/aletheia/current/training-en/).
- [Documentation for Aletheia v0.3](https://daniellerch.me/stego/aletheia/v03/intro-en/)

- [Models: training and measured performance](/README-MODELS.md)
- [Measured performance of the attacks](/README-ATTACKS.md)
- [External resources](/EXTERNAL.md)
- [How to cite Aletheia?](/CITING.md)
- [How to contribute?](/CONTRIBUTING.md)
- [References](/REFERENCES.md)



