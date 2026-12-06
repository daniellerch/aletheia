# Models: training and measured performance

This page describes the trained models included in Aletheia (directory
[aletheia-models](aletheia-models)): how they were trained, which commands
use them, and how well they work, both on images like the ones used for
training and on images from other sources. The attacks that do not use
trained models are measured in [README-ATTACKS](README-ATTACKS.md).

The numbers are a reference, not a guarantee. A model learns the images it
was trained with as well as the steganographic method, and on images from a
different source (another camera, another processing, another JPEG
quality) its accuracy can drop a lot. This is the cover source mismatch
(CSM), and it is the main limitation of every model on this page. The DCI
technique, described below, estimates for each image whether the model can
be trusted.

Contents:

1. [Models](#models)
2. [How the EfficientNet models were trained](#how-the-efficientnet-models-were-trained)
3. [Commands that use the models](#commands-that-use-the-models)
4. [Accuracy on the training source](#accuracy-on-the-training-source)
5. [Cover source mismatch and DCI](#cover-source-mismatch-and-dci)
6. [Low payloads](#low-payloads)
7. [F5 detected with the nsF5 model](#f5-detected-with-the-nsf5-model)
8. [Stable Diffusion models (SRNet)](#stable-diffusion-models-srnet)
9. [Grayscale models (SRM and ensemble classifier)](#grayscale-models-srm-and-ensemble-classifier)
10. [Training new models](#training-new-models)
11. [References](#references)


## Models

The model files are named `<network>-<A|B>-<image set>-<method>`:

| Part | Meaning |
|------|---------|
| Network | `effnetb0`: EfficientNet-B0 [[1](#references)]; `srnet`: SRNet [[2](#references)]; `e4s_srm`: SRM features [[3](#references)] with an ensemble classifier [[4](#references)] |
| A / B | A: cover against stego. B: stego against the stego embedded again (double stego), used by DCI |
| Image set | `alaska2`: ALASKA2 [[5](#references)]; `alaska`: ALASKA v1 [[6](#references)]; `sd`: images generated with Stable Diffusion [[7](#references)]; `bossbase`: BOSSbase 1.01 [[8](#references)] |

EfficientNet-B0 models, color images:

| Method | JPEG images | Uncompressed images | A | B | Used by `auto` |
|--------|:-:|:-:|:-:|:-:|:-:|
| Steghide [[9](#references)] | ✓ | | ✓ | ✓ | ✓ |
| nsF5 [[10](#references)] (also F5 [[11](#references)]) | ✓ | | ✓ | ✓ | ✓ |
| J-UNIWARD [[12](#references)] | ✓ | | ✓ | ✓ | ✓ |
| J-UNIWARD + Wiener filter | ✓ | | ✓ | ✓ | |
| J-MiPOD [[13](#references)] | ✓ | | ✓ | ✓ | |
| OutGuess [[14](#references)] | ✓ | | ✓ | ✓ | |
| LSB replacement | | ✓ | ✓ | | |
| LSB matching | | ✓ | ✓ | ✓ | ✓ |
| HILL [[15](#references)] | | ✓ | ✓ | ✓ | ✓ |
| S-UNIWARD [[12](#references)] | | ✓ | ✓ | ✓ | ✓ |
| HILL and S-UNIWARD (one model for both) | | ✓ | ✓ | ✓ | |
| SteganoGAN [[16](#references)] | | ✓ | ✓ | ✓ | |
| HILL, ALASKA v1 | | ✓ | ✓ | ✓ | |

Notes:

- **OutGuess** is not used by `auto`: OutGuess saves the image with quality
  75, and the model flags any recompressed JPEG, with or without a message.
- **LSB replacement** is not used by `auto` either: the structural attacks
  (WS confirmed by AUMP) detect it without training and estimate the
  payload; see [README-ATTACKS](README-ATTACKS.md#structural-attacks-to-lsb-replacement).
- **F5** has no model of its own: F5 and nsF5 make the same kind of change
  (they reduce the absolute value of nonzero AC coefficients) and the nsF5
  model detects F5; see [below](#f5-detected-with-the-nsf5-model). `auto`
  also shows the calibration attack, which needs no training.
- The `effnetb0-init.h5` file is not a steganalysis model: it holds the
  EfficientNet-B0 weights from which every model starts (the network is
  built with them, also for training new models).


## How the EfficientNet models were trained

- **Images.** ALASKA2 has 75000 color images of 512x512. JPEG models use
  the JPEG images; models for uncompressed images use the same images
  decoded to pixels. ALASKA v1 has 78000 images; there the RAW images are
  used. Each set is split at random into 1000 images for validation, 1000
  for testing and the rest for training.
- **Payload.** Each stego image carries a random payload: between 0.10 and
  0.50 for the adaptive methods and nsF5 (S-UNIWARD, J-UNIWARD, J-UNIWARD +
  Wiener filter, HILL, HILL and S-UNIWARD, J-MiPOD and nsF5), and between
  0.05 and 0.50 for the rest (Steghide, OutGuess, LSB replacement, LSB
  matching and SteganoGAN). The payload is in bits per pixel in the spatial
  domain and in bits per nonzero AC coefficient in JPEG.
- **A and B models.** The A model is trained with cover and stego images.
  The B model is trained with stego images and the same images embedded
  again with the same method (double stego). The pair is used by DCI.
- **Images of any size.** The network takes 512x512 patches. Larger images
  are split into patches that cover them completely, and the prediction is
  the mean. The images are never resized or recompressed.


## Commands that use the models

| Command | What it does |
|---------|--------------|
| `auto` | Analyzes an image or directory with all the methods; the models are run with DCI-SI and the result shows the probability and, in parentheses, the accuracy estimated by DCI-SI |
| `dci-si <sim> <image\|dir>` | DCI-SI with one method: the B set is built by embedding each image again with the simulator |
| `dci <sim> <dir>` | DCI with a whole directory |
| `effnetb0-predict <dir> <model>` | Prediction of a single model, without DCI |
| `effnetb0-score` | Accuracy of a model on cover and stego directories |
| `srnet-predict`, `e4s-predict` | Prediction with the SRNet and the ensemble classifier models |

In `auto`, the probabilities are shown at most as 0.9: a model never gives
certainty, least of all on images from another source.


## Accuracy on the training source

Accuracy on the validation and test parts of the same image set used for
training (no cover source mismatch). The A models classify cover against
stego; the B models, stego against double stego.

JPEG images (ALASKA2):

| Model | Validation | Test |
|-------|-----------:|-----:|
| effnetb0-A-alaska2-steghide | 0.944 | 0.945 |
| effnetb0-B-alaska2-steghide | 0.762 | 0.697 |
| effnetb0-A-alaska2-outguess | 0.999 | 0.999 |
| effnetb0-B-alaska2-outguess | 0.851 | 0.856 |
| effnetb0-A-alaska2-nsf5 | 0.825 | 0.809 |
| effnetb0-B-alaska2-nsf5 | 0.702 | 0.668 |
| effnetb0-A-alaska2-jmipod | 0.873 | 0.837 |
| effnetb0-B-alaska2-jmipod | 0.716 | 0.670 |
| effnetb0-A-alaska2-juniw | 0.769 | 0.759 |
| effnetb0-B-alaska2-juniw | 0.701 | 0.698 |
| effnetb0-A-alaska2-juniw+wiener | 0.723 | 0.706 |
| effnetb0-B-alaska2-juniw+wiener | 0.732 | 0.714 |

Uncompressed images (ALASKA2 decoded, or ALASKA v1):

| Model | Validation | Test |
|-------|-----------:|-----:|
| effnetb0-A-alaska2-lsbr | 0.925 | 0.913 |
| effnetb0-A-alaska2-lsbm | 0.913 | 0.918 |
| effnetb0-B-alaska2-lsbm | 0.838 | 0.849 |
| effnetb0-A-alaska2-hill | 0.942 | 0.923 |
| effnetb0-B-alaska2-hill | 0.910 | 0.873 |
| effnetb0-A-alaska-hill | 0.935 | 0.935 |
| effnetb0-B-alaska-hill | 0.850 | 0.846 |
| effnetb0-A-alaska2-uniw | 0.895 | 0.893 |
| effnetb0-B-alaska2-uniw | 0.811 | 0.811 |
| effnetb0-A-alaska2-hilluniw | 0.918 | 0.900 |
| effnetb0-B-alaska2-hilluniw | 0.841 | 0.807 |
| effnetb0-A-alaska2-steganogan | 1.000 | 0.994 |
| effnetb0-B-alaska2-steganogan | 0.998 | 0.989 |


## Cover source mismatch and DCI

The same A models on test sets from other sources. "No CSM" is the test
accuracy on ALASKA2 (previous section); "CSM" is the accuracy on the other
set. DCI (Detection of Classifier Inconsistencies) [[17](#references)]
compares the predictions of the A and B models on each image and on the
image embedded again: when they are inconsistent, the model is not working
on that image. The last column is the accuracy that DCI estimates for the
set without knowing the labels; it should be close to the real one ("CSM").

JPEG images:

| Models | Test set | No CSM | CSM | Estimated by DCI |
|--------|----------|-------:|----:|-----------------:|
| effnetb0-A/B-alaska2-steghide | BOSSbase, JPEG quality 80 | 0.945 | 0.985 | 0.830 |
| effnetb0-A/B-alaska2-steghide | BOSSbase, JPEG quality 95 | 0.945 | 0.978 | 0.804 |
| effnetb0-A/B-alaska2-steghide | Mini-ImageNet | 0.945 | 0.813 | 0.695 |
| effnetb0-A/B-alaska2-steghide | LFW faces | 0.945 | 0.665 | 0.639 |
| effnetb0-A/B-alaska2-nsf5 | BOSSbase, JPEG quality 80 | 0.809 | 0.771 | 0.780 |
| effnetb0-A/B-alaska2-nsf5 | BOSSbase, JPEG quality 95 | 0.809 | 0.653 | 0.708 |
| effnetb0-A/B-alaska2-nsf5 | Mini-ImageNet | 0.809 | 0.692 | 0.645 |
| effnetb0-A/B-alaska2-nsf5 | LFW faces | 0.809 | 0.667 | 0.687 |
| effnetb0-A/B-alaska2-juniw | BOSSbase, JPEG quality 80 | 0.759 | 0.566 | 0.595 |
| effnetb0-A/B-alaska2-juniw | BOSSbase, JPEG quality 95 | 0.759 | 0.700 | 0.685 |
| effnetb0-A/B-alaska2-juniw | Mini-ImageNet | 0.759 | 0.561 | 0.559 |
| effnetb0-A/B-alaska2-juniw | LFW faces | 0.759 | 0.558 | 0.515 |
| effnetb0-A/B-alaska2-jmipod | BOSSbase, JPEG quality 80 | 0.837 | 0.656 | 0.530 |
| effnetb0-A/B-alaska2-jmipod | BOSSbase, JPEG quality 95 | 0.837 | 0.853 | 0.621 |

Uncompressed images:

| Models | Test set | No CSM | CSM | Estimated by DCI |
|--------|----------|-------:|----:|-----------------:|
| effnetb0-A/B-alaska2-lsbm | BOSSbase, color | 0.918 | 0.606 | 0.596 |
| effnetb0-A/B-alaska2-lsbm | Mini-ImageNet | 0.918 | 0.584 | 0.558 |
| effnetb0-A/B-alaska2-hill | BOSSbase, color | 0.923 | 0.503 | 0.583 |
| effnetb0-A/B-alaska2-hill | Mini-ImageNet | 0.923 | 0.750 | 0.753 |
| effnetb0-A/B-alaska2-uniw | BOSSbase, color | 0.895 | 0.500 | 0.500 |
| effnetb0-A/B-alaska2-uniw | Mini-ImageNet | 0.895 | 0.702 | 0.701 |

On other sources the accuracy goes down in almost every case, sometimes to
0.5 (chance), and DCI follows that drop. Steghide is the exception: it
works even better on BOSSbase than on ALASKA2.

DCI-SI, used by `auto` and `dci-si`, applies the same idea to a single
image: the B image is the image embedded again with the simulator of the
method, and the predictions are compared on every 512x512 patch of the
image (with rotated and flipped versions when the image has fewer than 32
patches).


## Low payloads

Accuracy of the A models with a fixed low payload, to see from which
payload the method is no longer detected:

| Model | Test set | Payload | Accuracy |
|-------|----------|--------:|---------:|
| effnetb0-A-alaska2-juniw | ALASKA2 test | 0.05 | 0.537 |
| effnetb0-A-alaska2-juniw | ALASKA2 test | 0.10 | 0.603 |
| effnetb0-A-alaska2-juniw | BOSSbase, JPEG quality 95 | 0.05 | 0.526 |
| effnetb0-A-alaska2-juniw | Mini-ImageNet test | 0.05 | 0.509 |
| effnetb0-A-alaska2-juniw | Mini-ImageNet test | 0.10 | 0.522 |
| effnetb0-A-alaska2-juniw | Mini-ImageNet test | 0.20 | 0.553 |
| effnetb0-A-alaska2-hill | ALASKA2 test | 0.05 | 0.574 |
| effnetb0-A-alaska2-hill | ALASKA2 test | 0.10 | 0.768 |
| effnetb0-A-alaska2-hill | BOSSbase test | 0.05 | 0.500 |
| effnetb0-A-alaska2-hill | BOSSbase test | 0.10 | 0.502 |
| effnetb0-A-alaska2-hill | CAMID test | 0.05 | 0.649 |

At payload 0.05 J-UNIWARD is practically undetectable, and HILL too on
BOSSbase.


## F5 detected with the nsF5 model

Measured on 2026-12-06 with the image sets of the calibration attack in
[README-ATTACKS](README-ATTACKS.md#calibration-attack-to-f5): 300 ALASKA2
JPEG images from the test part of the training split (not used for
training) and 200 crops of DIV2K [[18](#references)], with the original
Java implementation of F5 and the payload in bits per nonzero AC
coefficient. The model is `effnetb0-A-alaska2-nsf5`, without DCI; an image
is detected when the prediction is above 0.5. For comparison, the table
also shows the calibration attack, which does not use training, on the
same images (measured in README-ATTACKS):

| Images | Detector | Cover (false positives) | F5 0.10 | F5 0.20 | F5 0.40 |
|--------|----------|------------------------:|--------:|--------:|--------:|
| ALASKA2: original cover; F5 on the JPEG, keeping its quality | nsF5 model | 14.7% | 94.3% | 99.3% | 97.7% |
| | Calibration | 4.0% | 27.7% | 73.3% | 95.3% |
| ALASKA2: cover recompressed with quality 80; F5 on the decoded image, quality 80 | nsF5 model | 34.0% | 79.3% | 96.0% | 99.0% |
| | Calibration | 6.0% | 20.7% | 68.7% | 97.3% |
| DIV2K: cover compressed with quality 80; F5 with quality 80 | nsF5 model | 16.5% | 94.0% | 98.5% | 98.5% |
| | Calibration | 11.5% | 28.5% | 68.3% | 93.0% |

- The nsF5 model detects F5 well, also at payload 0.10, where the
  calibration attack detects less than 30%.
- It has many more false positives, and more on recompressed images: a
  cover recompressed with quality 80 looks like an F5 image. F5 on the JPEG
  also recompresses it with the same quality, and there are no covers
  recompressed that way to compare with, so its false positives there may
  be higher than 14.7%. The ALASKA2 images come from the training source;
  on other sources the false positives can be higher.
- The two attacks complement each other: the model for low payloads, and
  the calibration attack when false positives must be avoided.

The F5 model that Aletheia had until 2026 was removed: it was trained with
a payload far above the capacity of F5 (almost every stego image carried
the maximum) and with stego images always saved with quality 80, while the
ALASKA2 covers have qualities 75, 90 and 95, so it could also be detecting
the recompression.


## Stable Diffusion models (SRNet)

SRNet [[2](#references)] models, A only, from the study of side-informed
steganography in images generated by Stable Diffusion [[20](#references)].
The images (50000 covers, 512x512 color) were generated with Stable
Diffusion v2.1 [[7](#references)], each from a different text prompt; 500
covers and 500 stegos were kept for validation, 500 and 500 for testing,
and the rest for training. Each model is trained with a fixed payload.

The side-informed versions use the output of the decoder before rounding to
8 bits, which only the sender has: the change of a pixel in the direction
of the rounding error costs less. The detector only sees the rounded image.

Test accuracy (from [[20](#references)]):

| Model | Method | Payload | Accuracy | AUC |
|-------|--------|--------:|---------:|----:|
| srnet-A-sd-hill-0.20 | HILL [[15](#references)] | 0.20 | 0.904 | 0.973 |
| srnet-A-sd-hill-0.10 | HILL | 0.10 | 0.855 | 0.938 |
| srnet-A-sd-sihill-0.20 | Side-informed HILL | 0.20 | 0.653 | 0.727 |
| srnet-A-sd-sihill-0.10 | Side-informed HILL | 0.10 | 0.491 | 0.505 |
| srnet-A-sd-suniw-0.20 | S-UNIWARD [[12](#references)] | 0.20 | 0.856 | 0.952 |
| srnet-A-sd-suniw-0.10 | S-UNIWARD | 0.10 | 0.755 | 0.851 |
| srnet-A-sd-sisuniw-0.20 | Side-informed S-UNIWARD | 0.20 | 0.623 | 0.670 |
| srnet-A-sd-sisuniw-0.10 | Side-informed S-UNIWARD | 0.10 | 0.501 | 0.507 |

At payload 0.10 the side-informed versions are not detected (accuracy 0.5,
chance). All of them were measured on images from the same generator and
configuration; on images from another generator or on photographs they
have not been measured. They are used with `srnet-predict`; `auto` does
not use them.


## Grayscale models (SRM and ensemble classifier)

SRM features [[3](#references)] with an ensemble classifier
[[4](#references)], trained with the grayscale BOSSbase 1.01 images
[[8](#references)] (10000), 90% for training and 10% for validation, with
a fixed payload. The models without a letter classify cover against stego;
the `b` models, stego against double stego (the stego embedded again), and
the `c` models, double stego against triple stego. They are used with
`e4s-predict`; `auto` does not use them.

| Model | Classes | Validation accuracy |
|-------|---------|--------------------:|
| e4s_srm_bossbase_lsbr0.40_gs | cover / stego | 0.99 |
| e4s_srm_bossbase_lsbr0.20_gs | cover / stego | 0.95 |
| e4s_srm_bossbase_lsbr0.10_gs | cover / stego | 0.92 |
| e4s_srm_bossbase_lsbr0.05_gs | cover / stego | 0.87 |
| e4s_srm_bossbase_lsbm0.40_gs | cover / stego | 0.98 |
| e4s_srm_bossbase_lsbm0.40b_gs | stego / double | 0.98 |
| e4s_srm_bossbase_lsbm0.40c_gs | double / triple | 0.96 |
| e4s_srm_bossbase_lsbm0.20_gs | cover / stego | 0.96 |
| e4s_srm_bossbase_lsbm0.20b_gs | stego / double | 0.94 |
| e4s_srm_bossbase_lsbm0.20c_gs | double / triple | 0.94 |
| e4s_srm_bossbase_lsbm0.10_gs | cover / stego | 0.91 |
| e4s_srm_bossbase_lsbm0.10b_gs | stego / double | 0.91 |
| e4s_srm_bossbase_lsbm0.10c_gs | double / triple | 0.91 |
| e4s_srm_bossbase_lsbm0.05_gs | cover / stego | 0.88 |
| e4s_srm_bossbase_lsbm0.05b_gs | stego / double | 0.87 |
| e4s_srm_bossbase_lsbm0.05c_gs | double / triple | 0.86 |
| e4s_srm_bossbase_hill0.40_gs | cover / stego | 0.72 |
| e4s_srm_bossbase_uniw0.40_gs | cover / stego | 0.77 |

There is also `e4s_srm_bossbase_wow0.40_gs` (WOW [[19](#references)],
payload 0.40), without a recorded accuracy.


## Training new models

When the images to analyze come from a known source, a model trained with
images of that source avoids most of the cover source mismatch. The steps
(preparing cover, stego and double stego sets, training the A and B models
and using them with DCI) are explained in
[Training models for Aletheia](https://daniellerch.me/stego/aletheia/current/training-en/).


## References

1. M. Tan and Q. V. Le. EfficientNet: Rethinking Model Scaling for
   Convolutional Neural Networks. International Conference on Machine
   Learning (ICML), 2019.

2. M. Boroumand, M. Chen and J. Fridrich. Deep Residual Network for
   Steganalysis of Digital Images. IEEE Transactions on Information
   Forensics and Security, 14(5), 2019.

3. J. Fridrich and J. Kodovský. Rich Models for Steganalysis of Digital
   Images. IEEE Transactions on Information Forensics and Security, 7(3),
   2012.

4. J. Kodovský, J. Fridrich and V. Holub. Ensemble Classifiers for
   Steganalysis of Digital Media. IEEE Transactions on Information
   Forensics and Security, 7(2), 2012.

5. R. Cogranne, Q. Giboulot and P. Bas. ALASKA#2: Challenging Academic
   Research on Steganalysis with Realistic Images. IEEE International
   Workshop on Information Forensics and Security (WIFS), 2020. Images:
   [ALASKA2 Image Steganalysis](https://www.kaggle.com/c/alaska2-image-steganalysis)
   (Kaggle) and [ALASKA v2](https://alaska.utt.fr/).

6. R. Cogranne, Q. Giboulot and P. Bas. The ALASKA Steganalysis Challenge:
   A First Step Towards Steganalysis "Into The Wild". ACM Workshop on
   Information Hiding and Multimedia Security (IH&MMSec), 2019. Images:
   [ALASKA](https://alaska.utt.fr/).

7. R. Rombach, A. Blattmann, D. Lorenz, P. Esser and B. Ommer.
   High-Resolution Image Synthesis with Latent Diffusion Models. IEEE/CVF
   Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

8. P. Bas, T. Filler and T. Pevný. "Break Our Steganographic System": The
   Ins and Outs of Organizing BOSS. Information Hiding (IH), LNCS 6958,
   2011. Images: [BOSSbase 1.01](https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip).

9. S. Hetzl and P. Mutzel. A Graph-Theoretic Approach to Steganography.
   Communications and Multimedia Security (CMS), LNCS 3677, 2005.

10. J. Fridrich, T. Pevný and J. Kodovský. Statistically Undetectable JPEG
    Steganography: Dead Ends, Challenges, and Opportunities. ACM Workshop
    on Multimedia and Security (MM&Sec), 2007.

11. A. Westfeld. F5 — A Steganographic Algorithm: High Capacity Despite
    Better Steganalysis. Information Hiding (IH), LNCS 2137, 2001.

12. V. Holub, J. Fridrich and T. Denemark. Universal Distortion Function
    for Steganography in an Arbitrary Domain. EURASIP Journal on
    Information Security, 2014(1), 2014.

13. R. Cogranne, Q. Giboulot and P. Bas. Steganography by Minimizing
    Statistical Detectability: The Cases of JPEG and Color Images. ACM
    Workshop on Information Hiding and Multimedia Security (IH&MMSec),
    2020.

14. N. Provos. Defending Against Statistical Steganalysis. 10th USENIX
    Security Symposium, 2001.

15. B. Li, M. Wang, J. Huang and X. Li. A New Cost Function for Spatial
    Image Steganography. IEEE International Conference on Image Processing
    (ICIP), 2014.

16. K. A. Zhang, A. Cuesta-Infante, L. Xu and K. Veeramachaneni.
    SteganoGAN: High Capacity Image Steganography with GANs.
    arXiv:1901.03892, 2019.

17. D. Lerch-Hostalot and D. Megías. Detection of Classifier
    Inconsistencies in Image Steganalysis. ACM Workshop on Information
    Hiding and Multimedia Security (IH&MMSec), 2019.

18. E. Agustsson and R. Timofte. NTIRE 2017 Challenge on Single Image
    Super-Resolution: Dataset and Study. IEEE Conference on Computer Vision
    and Pattern Recognition Workshops (CVPRW), 2017. Images:
    [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).

19. V. Holub and J. Fridrich. Designing Steganographic Distortion Using
    Directional Filters. IEEE Workshop on Information Forensics and
    Security (WIFS), 2012.

20. D. Lerch-Hostalot and D. Megías. On the Effectiveness of Side-Informed
    Steganography in Diffusion-Generated Images. ARES 2026 Workshops, LNCS
    16902, 2027. doi:10.1007/978-3-032-35586-7_8
