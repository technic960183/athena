#!/bin/bash
# Build Athena++ for the Jiang & Oh (2018) cosmic-ray runs, outside the source tree.
#   usage: build.sh            (login node is fine; BUILD_JOBS sets make -j)
# Output: $ROOT/build/bin/athena  (one binary for the 1D .tab and 2D double-precision .athdf runs)
set -eu

REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=${ROOT:-/work1/ymhsu/gamer-fork-ymhsu/bin/cr_certificate_runs/athena}
HDF5_PATH=${HDF5_PATH:-/software/hdf5/1.10.6-intel-2023.1.0}

if ! command -v icpc >/dev/null 2>&1; then
   type module >/dev/null 2>&1 || . /etc/profile.d/modules.sh
   module load intel/oneapi-2023.1.0
fi

# configure.py writes into its own directory, so build a copy of the working tree
mkdir -p "$ROOT"
rm -rf "$ROOT/build"
mkdir "$ROOT/build"
cp -r "$REPO/configure.py" "$REPO/Makefile.in" "$REPO/src" "$ROOT/build/"
rm -f "$ROOT/build/src/defs.hpp"
{
   echo "source: $REPO  commit: $(git -C "$REPO" rev-parse HEAD)"
   git -C "$REPO" status --porcelain -- src configure.py Makefile.in
} > "$ROOT/build/SOURCE"

cd "$ROOT/build"
python3 configure.py --prob=cr_jiang_oh -cr -b -omp -hdf5 -h5double --cxx=icpc --hdf5_path="$HDF5_PATH"
# -xhost does not compile on the AMD CPUs of this cluster
sed -i -E 's/ -xhost//g; s/ -ipo//g; s/^(CXXFLAGS := .*)$/\1 -march=core-avx2/' Makefile
make -j"${BUILD_JOBS:-8}" > make.log 2>&1 || { tail -30 make.log; exit 1; }
ls -l "$ROOT/build/bin/athena"
