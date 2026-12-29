#!/usr/bin/env python3 

import os
import sys
import glob
import json
import time
import scipy
import numpy
import pandas
import pickle
import shutil
import random
import imageio
import tempfile
import subprocess

import numpy as np

from imageio import imread

import aletheialib.options as options



def main():

    # File names that are not valid UTF-8 are printed escaped instead of
    # raising UnicodeEncodeError
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.stderr.reconfigure(errors="backslashreplace")

    if len(sys.argv)<2:
        print(sys.argv[0], "<command>\n")
        print("COMMANDS:")
        print(options.auto.doc)
        print(options.scan.doc)
        print(options.structural.doc)
        print(options.calibration.doc)
        print(options.feaext.doc)
        print(options.embsim.doc)
        print(options.ml.doc)
        print(options.brute_force.doc)
        print(options.tools.doc)
        print("\n")
        sys.exit(0)


    # Automatic steganalysis
    if sys.argv[1] == "auto":
        options.auto.auto()

    elif sys.argv[1] == "scan":
        options.scan.scan()

    elif sys.argv[1] == "dci":
        options.auto.dci()

    elif sys.argv[1] == "dci-si":
        options.auto.dci_si()




    # Structural LSB detectors
    elif sys.argv[1] == "ws":
        options.structural.ws()

    elif sys.argv[1] == "triples":
        options.structural.triples()

    elif sys.argv[1] == "aump":
        options.structural.aump()
  
    elif sys.argv[1] == "spa":
        options.structural.spa()

    elif sys.argv[1] == "rs":
        options.structural.rs()

    elif sys.argv[1] == "spa-score":
        options.structural.spa_score()

    elif sys.argv[1] == "ws-score":
        options.structural.ws_score()

    elif sys.argv[1] == "jpeg-compatibility":
        options.structural.jpeg_compatibility()

    elif sys.argv[1] == "qim-check":
        options.structural.qim_check()

    elif sys.argv[1] == "synthetic-check":
        options.structural.synthetic_check()


    # Calibration attacks
    elif sys.argv[1] == "calibration":
        options.calibration.launch()

    elif sys.argv[1] == "double-compression":
        options.calibration.double_compression()


    # Feature extraction
    elif sys.argv[1] == "srm":
        options.feaext.srm()

    elif sys.argv[1] == "srmq1":
        options.feaext.srmq1()

    elif sys.argv[1] == "scrmq1":
        options.feaext.scrmq1()

    elif sys.argv[1] == "gfr":
        options.feaext.gfr()

    elif sys.argv[1] == "dctr":
        options.feaext.dctr()



    # Embedding simulators
    elif sys.argv[1] == "lsbr-sim":
        options.embsim.lsbr()

    elif sys.argv[1] == "lsbm-sim":
        options.embsim.lsbm()

    elif sys.argv[1] == "hugo-sim":
        options.embsim.hugo()

    elif sys.argv[1] == "wow-sim":
        options.embsim.wow()

    elif sys.argv[1] == "s-uniward-sim":
        options.embsim.s_uniward()

    elif sys.argv[1] == "s-uniward-color-sim":
        options.embsim.s_uniward_color()

    elif sys.argv[1] == "hill-sim":
        options.embsim.hill()

    elif sys.argv[1] == "hill-color-sim":
        options.embsim.hill_color()

    elif sys.argv[1] == "j-uniward-sim":
        options.embsim.j_uniward()

    elif sys.argv[1] == "j-uniward-color-sim":
        options.embsim.j_uniward_color()

    elif sys.argv[1] == "j-mipod-sim":
        options.embsim.j_mipod()

    elif sys.argv[1] == "j-mipod-color-sim":
        options.embsim.j_mipod_color()

    elif sys.argv[1] == "ebs-sim":
        options.embsim.ebs()

    elif sys.argv[1] == "ebs-color-sim":
        options.embsim.ebs_color()

    elif sys.argv[1] == "ued-sim":
        options.embsim.ued()

    elif sys.argv[1] == "ued-color-sim":
        options.embsim.ued_color()

    elif sys.argv[1] == "nsf5-sim":
        options.embsim.nsf5()

    elif sys.argv[1] == "nsf5-color-sim":
        options.embsim.nsf5_color()

    elif sys.argv[1] == "experimental-sim":
        options.embsim.experimental()

    elif sys.argv[1] == "steghide-sim":
        options.embsim.steghide()

    elif sys.argv[1] == "outguess-sim":
        options.embsim.outguess()

    elif sys.argv[1] == "steganogan-sim":
        options.embsim.steganogan()

    elif sys.argv[1] == "f5-sim":
        options.embsim.f5()

    elif sys.argv[1] in ["qim-dct-sim", "qim-dct-dither-sim", "dc-qim-dct-sim",
                         "stdm-dct-sim", "qim-dwt-sim", "qim-jpeg-sim",
                         "qim-jpeg-dither-sim", "dc-qim-jpeg-sim", "stdm-jpeg-sim"]:
        options.embsim.qim()

    #elif sys.argv[1] == "adversarial-adaptive-sim":
    #    options.embsim.adversarial_adaptive()

    #elif sys.argv[1] == "adversarial-fix":
    #    options.embsim.adversarial_fix()


    # ML base steganaysis
    elif sys.argv[1] == "split-sets":
        options.ml.split_sets()

    elif sys.argv[1] == "split-sets-dci":
        options.ml.split_sets_dci()

    elif sys.argv[1] == "create-actors":
        options.ml.create_actors()


    elif sys.argv[1] == "srnet":
        options.ml.nn_train("srnet")

    elif sys.argv[1] == "srnet-score":
        options.ml.nn_score("srnet")

    elif sys.argv[1] == "srnet-predict":
        options.ml.nn_predict("srnet")

    elif sys.argv[1] == "effnetb0":
        options.ml.nn_train("effnetb0")

    elif sys.argv[1] == "effnetb0-score":
        options.ml.nn_score("effnetb0")

    elif sys.argv[1] == "effnetb0-predict":
        options.ml.nn_predict("effnetb0")

    elif sys.argv[1] == "srnet-shift":
        options.ml.nn_train("srnet-shift")

    elif sys.argv[1] == "srnet-shift-pairs":
        options.ml.nn_train("srnet-shift-pairs")

    elif sys.argv[1] == "srnet-shift-score":
        options.ml.nn_score("srnet-shift")

    elif sys.argv[1] == "srnet-shift-predict":
        options.ml.nn_predict("srnet-shift")

    elif sys.argv[1] == "effnetb0-shift":
        options.ml.nn_train("effnetb0-shift")

    elif sys.argv[1] == "effnetb0-shift-score":
        options.ml.nn_score("effnetb0-shift")

    elif sys.argv[1] == "effnetb0-shift-predict":
        options.ml.nn_predict("effnetb0-shift")

    elif sys.argv[1] == "effnetb0-dci-score":
        options.ml.effnetb0_dci_score()

    elif sys.argv[1] == "effnetb0-dci-predict":
        options.ml.effnetb0_dci_predict()

    elif sys.argv[1] == "e4s":
        options.ml.e4s()

    elif sys.argv[1] == "e4s-predict":
        options.ml.e4s_predict()

    elif sys.argv[1] == "ats":
        options.ml.ats()

    elif sys.argv[1] == "actor-predict-fea":
        options.ml.actor_predict_fea()

    elif sys.argv[1] == "actors-predict-fea":
        options.ml.actors_predict_fea()




    # Brute force passwords
    elif sys.argv[1] == "brute-force-f5":
        options.brute_force.f5()

    elif sys.argv[1] == "brute-force-stegosuite":
        options.brute_force.stegosuite()

    elif sys.argv[1] == "brute-force-steghide":
        options.brute_force.steghide()

    elif sys.argv[1] == "brute-force-outguess":
        options.brute_force.outguess()

    elif sys.argv[1] == "brute-force-openstego":
        options.brute_force.openstego()

    elif sys.argv[1] == "brute-force-generic":
        options.brute_force.generic()


    # Tools
    elif sys.argv[1] == "hpf":
        options.tools.hpf()

    elif sys.argv[1] == "print-diffs":
        options.tools.print_diffs()

    elif sys.argv[1] == "print-dct-diffs":
        options.tools.print_dct_diffs()

    elif sys.argv[1] == "print-pixels":
        options.tools.print_pixels()

    elif sys.argv[1] == "print-coeffs":
        options.tools.print_coeffs()

    elif sys.argv[1] == "rm-alpha":
        options.tools.rm_alpha()

    elif sys.argv[1] == "plot-histogram":
        options.tools.plot_histogram()

    elif sys.argv[1] == "plot-dct-histogram":
        options.tools.plot_dct_histogram()

    elif sys.argv[1] == "bit-planes":
        options.tools.bit_planes()

    elif sys.argv[1] == "eof-check":
        options.tools.eof_check()

    elif sys.argv[1] == "metadata-check":
        options.tools.metadata_check()

    elif sys.argv[1] == "metadata-extract":
        options.tools.metadata_extract()

    elif sys.argv[1] == "eof-extract":
        options.tools.eof_extract()

    elif sys.argv[1] == "lsb-check":
        options.tools.lsb_check()

    elif sys.argv[1] == "lsb-extract":
        options.tools.lsb_extract()

    elif sys.argv[1] == "transparency-check":
        options.tools.transparency_check()

    elif sys.argv[1] == "transparency-extract":
        options.tools.transparency_extract()

    elif sys.argv[1] == "openstego-check":
        options.tools.openstego_check()

    elif sys.argv[1] == "openstego-extract":
        options.tools.openstego_extract()

    elif sys.argv[1] == "silenteye-check":
        options.tools.silenteye_check()

    elif sys.argv[1] == "silenteye-extract":
        options.tools.silenteye_extract()

    elif sys.argv[1] == "steghide-check":
        options.tools.steghide_check()

    elif sys.argv[1] == "print-metadata":
        options.tools.print_metadata()

    elif sys.argv[1] == "download-external":
        options.tools.download_external()

    else:
        print("Wrong command!")
        sys.exit(1)



if __name__ == "__main__":
    main()





