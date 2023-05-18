## Schedule 
### 1- extract VTM data for intra training. (1 week)
   - can be started now
   - extract json, YUV, md5 etc.
    
### 2- train intra model (2 weeks)
   - need a first working training script

### 3- validate intra model
   - need a first working NNVC-5.0 VTM (only for intra frame)
   - 

## Software structure
### Main classes

- NNFilterHOP
```C
class NNFilterHOP {
  init: call once
  filter: call with prms to filter the whole picture
  filterBlock: call per block. results in a CPelUnitBuf (storage own by the class NNFilterHOP). No scaling done, output on 14 bits (log2OutputScale)
  scaleResidualBlock: from filtered block + scale, put results in tgt
  signal2parameters: transform parameters read in slice header into parameters used to filter the whole picture
};
```
- EncNNFilterHOP
```C
class EncNNFilterHOP {
  chooseParameters: perform the RDO to get the best parameters

};
```

- encoder algorithm
```C
compressGOP() {
 ...
#if NN_HOP_UNIFIED
      if (pcSlice->getSPS()->getNnlfHOPEnabledFlag()) {
        m_nnfilterHOP.initCabac( m_pcEncLib->getCABACEncoder(), m_pcEncLib->getCtxCache(), *pcSlice);
        auto prms=m_nnfilterHOP.chooseParameters(*pcPic);
        pcSlice->setNNlfHOPParameters(prms);
        auto pic_prms=m_nnfilterHOP.signal2parameters(*pcPic,prms);
        m_nnfilterHOP.filter(*pcPic,pic_prms,pcPic->getRecoBuf(false));
      }
#endif
```

- NNFilterHOP::PictureParameters
```C
struct PictureParameters {
  int block_size;
  int extension;
  int nb_blocks_width;
  int nb_blocks_height;
  std::vector<int> qpoffset;
  std::vector<int> scale[MAX_NUM_CHANNEL_TYPE];  // 0 means no filtering
};
```

- NNFilterHOP::SliceParameters
```C
struct SliceParameters {
    int block_size_idx;
    int qpoffset_idx;
    int scale_idx; // -1 means signaled scale
    int scaleCustom[3];
};
```

- CABAC write/readNNlfHOPParameters:
 currently very simple signaling
 static const CtxSet   nnlfHopParams; prepare for siglaing contexts.

### Algorithms
- rdo: currently very simple, to be enriched with what was decided in table 2 of AD0380
- signaling: data in SliceParameters are transmitted. To be enriched (for example on/off per CTU)  with what was decided in table 2 of AD0380
- signal2parameters: transformed the signaled parameters into generic parameters to filter the whole frame. 


### Model
- model inputs: see NNFilterHOP::filterBlock to see model inputs and inputs quantizers. 
 - assume input in SADL as quantizer >=10 (because perform a left shift)
 - assume output in SADL as quantizer <=14 (because perform a  right shift)
- model output: the 6 data plan (4Y and UV) are unshuffled in C++ side (see NNFilterHOP.cpp:extractOutputs) 
 

### Other changes
 - pass to C++-17 (aligned with VTM, simplify generic code for int16/float handling)
 - added some const in prepareInputs
 
