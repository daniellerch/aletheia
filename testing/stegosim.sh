#!/bin/bash


test(){
   echo "Testing $1 / $2 ..."
   ./aletheia.py $1 $2 0.10 out
   rm -fr out
}


test lsbr-sim sample_images/input/spatial-color/00084.png
test lsbm-sim sample_images/input/spatial-color/00084.png
#test hugo-sim sample_images/input/special/grayscale.png
test wow-sim sample_images/input/special/grayscale.png
test s-uniward-sim sample_images/input/special/grayscale.png
test s-uniward-color-sim sample_images/input/spatial-color/00084.png
test j-uniward-sim sample_images/input/special/grayscale.jpg
test j-uniward-color-sim sample_images/input/jpeg-color/00084.jpg
test hill-sim sample_images/input/special/grayscale.png
test hill-color-sim sample_images/input/spatial-color/00084.png
test ebs-sim sample_images/input/special/grayscale.jpg
test ebs-color-sim sample_images/input/jpeg-color/00084.jpg
test ued-sim sample_images/input/special/grayscale.jpg
test ued-color-sim sample_images/input/jpeg-color/00084.jpg
test nsf5-sim sample_images/input/special/grayscale.jpg
test nsf5-color-sim sample_images/input/jpeg-color/00084.jpg
test steghide-sim sample_images/input/jpeg-color/00084.jpg
test outguess-sim sample_images/input/jpeg-color/00084.jpg
test steganogan-sim sample_images/input/spatial-color/00084.png




