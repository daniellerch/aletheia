
import os
import sys
import glob

doc = "\n" \
"  Calibration attacks to JPEG steganography:\n" \
"  - calibration:   Calibration attack on F5."

DOUBLE_COMPRESSION_NOTE = (
    "Note: beta is the estimated fraction of nonzero AC luminance coefficients\n"
    "modified by F5, not the payload. A previous JPEG compression is estimated\n"
    "and compensated, but recompressed images can still give false positives.")

def launch():
    if len(sys.argv) not in [3, 4]:
        print(sys.argv[0], "calibration <image|dir> [threshold]\n")
        sys.exit(0)

    import aletheialib.utils
    import aletheialib.attacks

    threshold = aletheialib.attacks.CALIBRATION_F5_THRESHOLD
    if len(sys.argv) == 4:
        threshold = float(sys.argv[3])
    print("Using threshold:", threshold)
    print(DOUBLE_COMPRESSION_NOTE)
    print("")

    if os.path.isdir(sys.argv[2]):
        for f in sorted(glob.glob(os.path.join(sys.argv[2], "*"))):
            if not aletheialib.utils.is_valid_image(f):
                print(f, " is not a valid image")
                continue

            if not aletheialib.utils.is_jpeg_file(f):
                print(f, "is not a JPEG file")
                continue

            try:
                fn = aletheialib.utils.absolute_path(f)
                beta = aletheialib.attacks.calibration_f5_octave_jpeg(fn, True)
            except Exception as e:
                print("Error processing", f, ":", e)
                continue
            verdict = "hidden data found" if beta > threshold else "no hidden data found"
            print(f, ", beta:", round(beta, 3), ",", verdict)
    else:

        if not aletheialib.utils.is_valid_image(sys.argv[2]):
            print("Please, provide a valid image")
            sys.exit(1)

        if not aletheialib.utils.is_jpeg_file(sys.argv[2]):
            print("Please, provide a JPEG file")
            sys.exit(1)

        fn = aletheialib.utils.absolute_path(sys.argv[2])
        aletheialib.attacks.calibration_f5_octave_jpeg(fn, threshold=threshold)
