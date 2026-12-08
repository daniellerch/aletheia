#!/bin/bash
# Reproduces the measurements of README-ATTACKS.md. Needs BOSSbase 1.01 (PGM),
# bows2-1g.tar.gz (BOWS2), DIV2K_valid_HR.zip and DIV2K_train_HR.zip (or their
# extracted directories), the CLIC 2020
# mobile and professional zips (train and valid), the Octave code and F5 of
# Aletheia (download-external), Java, and the v0.3 tag of the repository
# (git fetch --tags). The ALASKA v2 images are downloaded to ALASKA_DIR.
#
#   BOSSBASE_DIR=/path/BOSSbase_1.01 BOWS2_TGZ=/path/bows2-1g.tar.gz \
#   DIV2K_ZIP=/path/DIV2K_valid_HR.zip DIV2K_TRAIN_ZIP=/path/DIV2K_train_HR.zip \
#   CLIC_DIR=/path/CLIC ALASKA_DIR=/path/ALASKA_v2 \
#   SYSTEM_IMAGES=/usr/share testing/attacks/run.sh
#
# The variables can also go in testing/attacks/local.env (not in the
# repository), which is read if it exists.
#
# It takes about a day with 14 workers (WORKERS=14).
set -e
cd "$(dirname "$0")"
if [ -f local.env ]; then set -a; . ./local.env; set +a; fi
python3 prepare.py
python3 experiments.py
python3 analyze.py | tee "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
python3 lsb_messages.py | tee -a "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
python3 ws_sequential.py | tee -a "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
python3 jpeg_compatibility.py | tee -a "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
python3 qim.py
python3 qim.py recompressed
python3 qim.py table | tee -a "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
python3 transparency.py
python3 transparency.py table | tee -a "${ATTACKS_EVAL_DIR:-/tmp/aletheia-attacks-eval}/results.txt"
