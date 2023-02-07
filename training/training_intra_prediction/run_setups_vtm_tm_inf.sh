#!/bin/bash

cd ../../build

# Step 2: VTM-11-NNVC without Filter-Set, with the neural network-based intra prediction mode in floating-point is built (for final rate-distortion tests).
mkdir tm_inf
cd tm_inf
cmake ../../training/training_intra_prediction -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" -DUSE_TM_INF=1
make -j 8
cd ../..

