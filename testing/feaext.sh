#!/bin/bash




test(){
   echo "Testing $1 / $2 ..."
   ./aletheia.py $1 $2 fea.txt
   wc -l fea.txt
   rm -f fea.txt fea.txt.label
}

test gfr sample_images/input/jpeg-color
test dctr sample_images/input/jpeg-color
test srm sample_images/input/spatial-color
test srmq1 sample_images/input/special/grayscale.png
test scrmq1 sample_images/input/spatial-color



