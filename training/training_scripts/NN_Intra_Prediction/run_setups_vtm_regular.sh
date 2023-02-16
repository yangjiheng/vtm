#!/bin/bash

mkdir build
cd build

# Step 0: VTM-11-NNVC without Filter-Set, without the neural network-based intra prediction mode is built (for writing training data).
mkdir regular
cd regular
cmake ../../ -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG"
make -j 8
cd ../..

