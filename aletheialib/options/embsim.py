import sys
import os
import numpy as np
from imageio import imread, imwrite
from aletheialib.utils import download_octave_code
from aletheialib.utils import download_octave_aux_file
from aletheialib.utils import download_octave_jpeg_toolbox
from aletheialib.utils import download_F5

doc="\n" \
"  Embedding simulators:\n" \
"  - lsbr-sim:             LSB replacement simulator.\n" \
"  - lsbm-sim:             LSB matching simulator.\n" \
"  - hugo-sim:             HUGO simulator.\n" \
"  - wow-sim:              WOW simulator.\n" \
"  - s-uniward-sim:        Spatial UNIWARD simulator.\n" \
"  - s-uniward-color-sim:  Spatial UNIWARD color simulator.\n" \
"  - j-uniward-sim:        JPEG UNIWARD simulator.\n" \
"  - j-uniward-color-sim:  JPEG UNIWARD color simulator.\n" \
"  - j-mipod-sim:          JPEG MiPOD simulator.\n" \
"  - j-mipod-color-sim:    JPEG MiPOD color simulator.\n" \
"  - hill-sim:             HILL simulator.\n" \
"  - hill-color-sim:       HILL color simulator.\n" \
"  - ebs-sim:              EBS simulator.\n" \
"  - ebs-color-sim:        EBS color simulator.\n" \
"  - ued-sim:              UED simulator.\n" \
"  - ued-color-sim:        UED color simulator.\n" \
"  - nsf5-sim:             nsF5 simulator.\n" \
"  - nsf5-color-sim:       nsF5 color simulator.\n" \
"  - steghide-sim:         Steghide simulator.\n" \
"  - outguess-sim:         Outguess simulator.\n" \
"  - steganogan-sim:       SteganoGAN simulator.\n" \
"  - f5-sim:               F5 simulator.\n" \
"  - qim-dct-sim:          QIM simulator (DCT, robust).\n" \
"  - qim-dct-dither-sim:   Dither modulation simulator (DCT, robust).\n" \
"  - dc-qim-dct-sim:       Distortion-compensated QIM simulator (DCT, robust).\n" \
"  - stdm-dct-sim:         Spread transform dither modulation simulator (DCT, robust).\n" \
"  - qim-dwt-sim:          QIM simulator (Haar wavelet, robust).\n" \
"  - qim-jpeg-sim:         QIM simulator (JPEG coefficients, robust).\n" \
"  - qim-jpeg-dither-sim:  Dither modulation simulator (JPEG coefficients, robust).\n" \
"  - dc-qim-jpeg-sim:      Distortion-compensated QIM simulator (JPEG coefficients, robust).\n" \
"  - stdm-jpeg-sim:        Spread transform dither modulation simulator (JPEG coefficients, robust).\n" 




# {{{ lsbr
def lsbr():

    if len(sys.argv)!=5:
        print(sys.argv[0], "lsbr-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.lsbr, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ lsbm
def lsbm():

    if len(sys.argv)!=5:
        print(sys.argv[0], "lsbm-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.lsbm, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ hugo
def hugo():

    if len(sys.argv)!=5:
        print(sys.argv[0], "hugo-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_code("HUGO")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.hugo, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ wow
def wow():

    if len(sys.argv)!=5:
        print(sys.argv[0], "wow-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("WOW")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.wow, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ s_uniward
def s_uniward():

    if len(sys.argv)!=5:
        print(sys.argv[0], "s-uniward-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_code("S_UNIWARD")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.s_uniward, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ s_uniward_color
def s_uniward_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "s-uniward-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_code("S_UNIWARD_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.s_uniward_color, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ hill
def hill():

    if len(sys.argv)!=5:
        print(sys.argv[0], "hill-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_code("HILL")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.hill, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ hill_color
def hill_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "hill-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_code("HILL_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.hill_color, 
                                       sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ j_uniward
def j_uniward():

    if len(sys.argv)!=5:
        print(sys.argv[0], "j-uniward-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("J_UNIWARD")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.j_uniward, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ j_uniward_color
def j_uniward_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "j-uniward-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("J_UNIWARD_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.j_uniward_color, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ j_mipod
def j_mipod():

    if len(sys.argv)!=5:
        print(sys.argv[0], "j-mipod-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("J_MIPOD")
    download_octave_aux_file("ixlnx3_5.mat")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.j_mipod, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ j_mipod_color
def j_mipod_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "j-mipod-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("J_MIPOD_COLOR")
    download_octave_aux_file("ixlnx3_5.mat")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.j_mipod_color, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ ebs
def ebs():

    if len(sys.argv)!=5:
        print(sys.argv[0], "ebs-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("EBS")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.ebs, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ ebs-color
def ebs_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "ebs-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("EBS_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.ebs_color, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ ued
def ued():

    if len(sys.argv)!=5:
        print(sys.argv[0], "ued-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("UED")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.ued, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ ued-color
def ued_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "ued-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("UED_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.ued_color, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ nsf5
def nsf5():

    if len(sys.argv)!=5:
        print(sys.argv[0], "nsf5-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("NSF5")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.nsf5, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ nsf5_color
def nsf5_color():

    if len(sys.argv)!=5:
        print(sys.argv[0], "nsf5-color-sim <image/dir> <payload> <output-dir>\n")
        sys.exit(0)

    download_octave_jpeg_toolbox()
    download_octave_code("NSF5_COLOR")

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.nsf5_color, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ experimental
def experimental():

    if len(sys.argv)!=5:
        print(sys.argv[0], "experimental-sim <image/dir> <payload> <output-dir>")
        print("NOTE: Please, put your EXPERIMENTAL.m file into external/octave\n")
        sys.exit(0)

    import aletheialib.stegosim
    aletheialib.stegosim.embed_message(aletheialib.stegosim.experimental, sys.argv[2], sys.argv[3], sys.argv[4])
    sys.exit(0);
# }}}

# {{{ steghide
def steghide():

    if len(sys.argv)!=5:
        print(sys.argv[0], "steghide-sim <image/dir> <payload> <output-dir>")
        sys.exit(0)

    import aletheialib.stegosim
    import aletheialib.utils
    aletheialib.utils.check_bin("steghide")

    aletheialib.stegosim.embed_message(aletheialib.stegosim.steghide, sys.argv[2], sys.argv[3], sys.argv[4],
                  embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ outguess
def outguess():

    if len(sys.argv)!=5:
        print(sys.argv[0], "outguess-sim <image/dir> <payload> <output-dir>")
        sys.exit(0)

    import aletheialib.stegosim
    import aletheialib.utils
    aletheialib.utils.check_bin("outguess")

    aletheialib.stegosim.embed_message(aletheialib.stegosim.outguess, sys.argv[2], sys.argv[3], sys.argv[4],
                  embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ steganogan
def steganogan():

    if len(sys.argv)!=5:
        print(sys.argv[0], "steganogan-sim <image/dir> <payload> <output-dir>")
        sys.exit(0)

    import aletheialib.stegosim
    import aletheialib.utils
    aletheialib.utils.check_bin("steganogan")

    aletheialib.stegosim.embed_message(aletheialib.stegosim.steganogan, 
            sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ f5
def f5():

    if len(sys.argv)!=5:
        print(sys.argv[0], "f5-sim <image/dir> <payload> <output-dir>")
        sys.exit(0)

    import aletheialib.stegosim
    import aletheialib.utils

    download_octave_jpeg_toolbox()
    download_F5()

    aletheialib.stegosim.embed_message(aletheialib.stegosim.f5, sys.argv[2], sys.argv[3], sys.argv[4],
                  embed_fn_saving=True)
    sys.exit(0);
# }}}

# {{{ qim
QIM_HELP = {
    "qim-dct-sim": "QIM (quantization index modulation) in the mid-frequency 8x8 DCT\n"
                   "coefficients of the luminance, without dither.",
    "qim-dct-dither-sim": "Dither modulation: QIM with a secret dither, different for each\n"
                          "coefficient, in the mid-frequency 8x8 DCT coefficients.",
    "dc-qim-dct-sim": "Distortion-compensated QIM (scalar Costa scheme) with a secret\n"
                      "dither, in the mid-frequency 8x8 DCT coefficients.",
    "stdm-dct-sim": "Spread transform dither modulation: one bit per 8x8 block, in the\n"
                    "projection of its mid-frequency DCT coefficients on a secret direction.",
    "qim-dwt-sim": "QIM in the HL and LH subbands of level 2 of the Haar wavelet of the\n"
                   "luminance, without dither.",
    "qim-jpeg-sim": "QIM in the quantized mid-frequency luminance coefficients of a JPEG,\n"
                    "without dither.",
    "qim-jpeg-dither-sim": "Dither modulation in the quantized mid-frequency luminance\n"
                           "coefficients of a JPEG, with a secret integer dither.",
    "dc-qim-jpeg-sim": "Distortion-compensated QIM (scalar Costa scheme) in the quantized\n"
                       "mid-frequency luminance coefficients of a JPEG.",
    "stdm-jpeg-sim": "Spread transform dither modulation in the quantized mid-frequency\n"
                     "luminance coefficients of a JPEG: one bit per 8x8 block.",
}

JPEG_QIM = ["qim-jpeg-sim", "qim-jpeg-dither-sim", "dc-qim-jpeg-sim", "stdm-jpeg-sim"]

def qim():
    """ The QIM simulators: qim-dct-sim, qim-dct-dither-sim, dc-qim-dct-sim,
        stdm-dct-sim and qim-dwt-sim (bitmaps) and qim-jpeg-sim,
        qim-jpeg-dither-sim, dc-qim-jpeg-sim and stdm-jpeg-sim (JPEG) """
    import functools
    import aletheialib.stegosim as sim
    name = sys.argv[1]
    jpeg = name in JPEG_QIM
    default = {"stdm-dct-sim": sim.STDM_DELTA, "qim-jpeg-sim": sim.QIM_JPEG_DELTA,
               "qim-jpeg-dither-sim": sim.QIM_JPEG_DELTA,
               "dc-qim-jpeg-sim": sim.DC_QIM_JPEG_DELTA,
               "stdm-jpeg-sim": sim.STDM_JPEG_DELTA}.get(name, sim.QIM_DELTA)
    if len(sys.argv) not in (5, 6):
        print(sys.argv[0], name, "<image/dir> <payload> <output-dir> [delta]\n")
        print(QIM_HELP[name])
        print("Robust embedding, as in watermarking: the message survives small changes")
        if jpeg:
            print("of the image, such as a recompression with the same or a higher quality.")
            print("The output is a JPEG with the same quantization tables.\n")
        else:
            print("of the image, such as a JPEG recompression of high quality.\n")
        print("     payload: fraction of the coefficients that carry a message bit")
        if name in ["stdm-dct-sim", "stdm-jpeg-sim"]:
            print("              (here, fraction of the 8x8 blocks).")
        if jpeg:
            print(f"     delta:   quantization step, in steps of the quantization table of")
            print(f"              the image: an even integer (default {default:g}); larger")
            print("              survives lower qualities and is more visible.\n")
        else:
            print(f"     delta:   quantization step (default {default:g}); larger is more")
            print("              robust and more visible.\n")
        sys.exit(0)
    fn = sim.embedding_fn(name)
    if len(sys.argv) == 6:
        try:
            delta = float(sys.argv[5])
        except ValueError:
            delta = -1
        if delta <= 0 or (jpeg and (delta < 2 or delta != int(delta) or int(delta) % 2)):
            print("ERROR: delta must be a positive number" +
                  (", an even integer of at least 2 for JPEG" if jpeg else ""))
            sys.exit(1)
        fn = functools.partial(fn, delta=delta)
    if jpeg:
        download_octave_jpeg_toolbox()
    sim.embed_message(fn, sys.argv[2], sys.argv[3], sys.argv[4], embed_fn_saving=jpeg)
    sys.exit(0)
# }}}

# {{{ adversarial_adaptive
def adversarial_adaptive():

    if len(sys.argv)<6:
        print(sys.argv[0], "adversarial-adaptive-sim <image/dir> <payload> <output-dir> <model-file> [dev]\n")
        sys.exit(0)


    input_dir = sys.argv[2]
    payload = sys.argv[3]
    output_dir = sys.argv[4]
    model_file=sys.argv[5]

    if len(sys.argv)<7:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[6]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    import glob
    import aletheialib.stegosim
    import aletheialib.models

    nn = aletheialib.models.NN("effnetb0", inference=True)
    nn.load_model(model_file)

    # Generate gradient files
    if not os.path.exists("/tmp/gradients"):
        os.mkdir("/tmp/gradients")

    for f in glob.glob(os.path.join(input_dir, '*')):
        bn = os.path.basename(f)
        gradient = nn.get_gradient(f, 0)
        gradient_path = os.path.join("/tmp/gradients", bn)
        print("Save gradient", gradient_path)
        np.save(gradient_path, gradient)

    aletheialib.stegosim.embed_message(
        aletheialib.stegosim.adversarial_adaptive, input_dir, payload, output_dir)


    sys.exit(0);
# }}}

# {{{ adversarial_fix
def adversarial_fix():

    if len(sys.argv)<6:
        print(sys.argv[0], "adversarial-fix <image/dir> <output-dir> <model-file> [dev]\n")
        sys.exit(0)


    input_dir = sys.argv[2]
    output_dir = sys.argv[3]
    model_file=sys.argv[4]

    if len(sys.argv)<6:
        dev_id = "CPU"
        print("'dev' not provided, using:", dev_id)
    else:
        dev_id = sys.argv[5]

    if dev_id == "CPU":
        print("Running with CPU. It could be very slow!")

    os.environ["CUDA_VISIBLE_DEVICES"] = dev_id
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

    import glob
    import aletheialib.stegosim
    import aletheialib.models

    nn = aletheialib.models.NN("effnetb0", inference=True)
    nn.load_model(model_file)

    # Generate gradient files
    if not os.path.exists("/tmp/gradients"):
        os.mkdir("/tmp/gradients")

    for f in glob.glob(os.path.join(input_dir, '*')):

        I = imread(f).astype('int16')
        bn = os.path.basename(f)
        dst_path=os.path.join(output_dir, bn)
        imwrite(dst_path, I.astype('uint8'))

        for it in range(100):

            gradient, prediction = nn.get_gradient(dst_path, 0, return_prediction=True)
            gradient = gradient.reshape((gradient.shape[1:]))
            prediction = prediction.reshape((2,))[1]

            gradient = np.round(gradient).astype('int16')
            gradient -= gradient%4

            #gradient[gradient>16] = 16
            #gradient[gradient<-16] = -16

            print(it, ":", f, "prediction:", prediction, ":", np.sum(gradient>=4), np.sum(gradient<=-4))
            if prediction<0.5:
                print("ok")
                break

            if np.sum(gradient>=4)==0 and np.sum(gradient<=-4)==0:
                print("cannot improve")
                break

            I = imread(dst_path).astype('int16')
            #I[gradient>=4] += gradient[gradient>=4]
            #I[gradient<=-4] -= gradient[gradient<=-4]
            I[gradient>=4] += 4
            I[gradient<=-4] -= 4
            #I[gradient>=1] -= 1
            #I[gradient<=-1] += 1
            I[I<0] = 0
            I[I>255] = 255
            imwrite(dst_path, I.astype('uint8'))


    sys.exit(0);
# }}}









