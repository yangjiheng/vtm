#!/bin/bash

cd ../../build

# Step 1: VTM-11-NNVC without Filter-Set, with the neural network-based intra prediction mode in floating-point is built (for writing training data).
mkdir search
cd search
cmake ../../training/training_intra_prediction -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" -DUSE_SEARCH=1
make -j 8
cd ../..

