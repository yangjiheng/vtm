import json
import math
import sys
from typing import NamedTuple
import numpy as np
import struct

class PatchInfo(NamedTuple):
    data_index: int
    frame_index: int
    patch_x0: int
    patch_y0: int
    
    
def readData(patch_size,border_size,norm,fn,off,ctype,h,w,x0,y0):
    t = np.zeros((patch_size+2*border_size,patch_size+2*border_size),dtype='float32') # implicit zeros padding
    with open(fn,"rb") as file:
         frame = np.fromfile(file,dtype=ctype,count=h*w,offset=off).reshape(h,w)
         cropc = [ y0-border_size, y0+patch_size+border_size, x0-border_size, x0+patch_size+border_size ]
         srcc = [max(cropc[0], 0), min(cropc[1], frame.shape[0]), max(cropc[2], 0), min(cropc[3], frame.shape[1])]
         dstc = [srcc[0] - cropc[0], srcc[1] - cropc[0], srcc[2] - cropc[2], srcc[3] - cropc[2]]
         t[dstc[0]:dstc[1], dstc[2]:dstc[3]] = frame[srcc[0]:srcc[1], srcc[2]:srcc[3]]
         return t.astype('float32')/norm
    
def readData2(tsize,norm,fn,off,ctype,w,x0):
    with open(fn,"rb") as file:
        t = np.fromfile(file,dtype=ctype,count=tsize*w,offset=off).reshape(tsize,w)
        t = t[:, x0:x0 + tsize]
        return t.astype('float32')/norm
 
def readOne(patch_size,border_size,norm,fn,off,ctype):
    with open(fn,"rb") as file:
         if ctype == 'int32':
             file.seek(off)
             v = float(struct.unpack("i",file.read(4))[0])/norm
         else:
             sys.exit("readOne todo")
         t = np.full((patch_size+2*border_size,patch_size+2*border_size),v,dtype='float32') 
         return t
    
              
  
class DataLoader:
    components=[]
    database=None # contains the whole database
    patch_info=None # contains address of each patch in the database: dataset index, frame index in the dataset, patch_index in the frame
    suffix={} # suffix for each file
    
    # patch_size in luma sample
    def __init__(self, jsonfile, patch_size, poc_list, generate_type = 0, qp_filter=-1, slice_type_filter=-1):
        self.generate_type=generate_type
        if self.generate_type:
            self.normalizer_rec  = 1023.0
            self.normalizer_pred = 1023.0
            self.normalizer_bs   = 1023.0
            self.normalizer_cu_average = 1023.0
            self.normalizer_org8bits = 255.0
            self.normalizer_org10bits = 1023.0
            self.normalizer_qp   = 1023.0
        else:
            self.normalizer_rec  = 1024.0
            self.normalizer_pred = 1024.0
            self.normalizer_bs   = 1024.0
            self.normalizer_cu_average = 1024.0
            self.normalizer_org8bits = 256.0
            self.normalizer_org10bits = 1024.0
            self.normalizer_qp   = 256.0
        self.patch_size=patch_size
        self.patch_info=[]
        with open(jsonfile, "r") as file:
         content = file.read()
         dcontent = json.loads(content)
         if qp_filter>0 and 'suffix_qp' not in dcontent:
             sys.exit("Filtering on qp impossible: no qp data in the dataset")
         if slice_type_filter>0 and 'suffix_slicetype' not in dcontent:
             sys.exit("Filtering on slice type impossible: no slice data in the dataset")
         if qp_filter>0 or slice_type_filter>0:
             sys.exit("todo")
         self.components.append("org_Y")
         self.components.append("org_U")
         self.components.append("org_V")
         if  'suffix_rec_after_dbf' in dcontent: 
             self.suffix['rec_after_dbf']=dcontent['suffix_rec_after_dbf']
             self.components.append("rec_after_dbf_Y")
             self.components.append("rec_after_dbf_U")
             self.components.append("rec_after_dbf_V")
         if  'suffix_rec_before_dbf' in dcontent: 
             self.suffix['rec_before_dbf']=dcontent['suffix_rec_before_dbf']
             self.components.append("rec_before_dbf_Y")
             self.components.append("rec_before_dbf_U")
             self.components.append("rec_before_dbf_V")
         if  'suffix_pred' in dcontent: 
             self.suffix['pred']=dcontent['suffix_pred']
             self.components.append("pred_Y")
             self.components.append("pred_U")
             self.components.append("pred_V")
         if  'suffix_bs' in dcontent: 
             self.suffix['bs']=dcontent['suffix_bs']             
             self.components.append("bs_Y")
             self.components.append("bs_U")
             self.components.append("bs_V")
         if  'suffix_cu_average' in dcontent:
             self.suffix['partition_cu_average']=dcontent['suffix_partition_cu_average']    
             self.components.append("partition_cu_average_Y")
             self.components.append("partition_cu_average_U")
             self.components.append("partition_cu_average_V")
         if  'suffix_qp' in dcontent: 
             self.components.append("qp_slice")
             self.suffix['qp_slice']=dcontent['suffix_qp']    
         self.components.append("qp_base") # always here
         if  'suffix_slicetype' in dcontent: 
             self.components.append("slice_type")
             self.suffix['slice_type']=dcontent['suffix_slicetype']    
             
         self.database=dcontent['data']
         # create array of patches adress
        
        if self.generate_type:
            psize = self.patch_size
            for didx in range(len(self.database)):
                 d=self.database[didx]
                 w = int(d['width'])
                 h = int(d['height'])
                 w -= w % psize
                 h -= h % psize
                 nb_w=int(w//psize - 2)
                 nb_h=int(h//psize - 2)
                 
                 id_ra = '_T2RA_'
                 ra_flag = True if id_ra in d['bsname'] else False
                 for fidx in range(int(d['data_count'])):
                    if ra_flag and (fidx == 0 or fidx == 32 or fidx == 64):
                        continue
                    for y0 in range(nb_h):
                        for x0 in range(nb_w):
                            self.patch_info.append(PatchInfo(didx,fidx,x0,y0))
        else:
            for didx in range(len(self.database)):
                d=self.database[didx]
                nb_w=int(math.floor(float(d['width'])/patch_size))
                nb_h=int(math.floor(float(d['height'])/patch_size))
                frames = range(int(d['data_count'])) if not poc_list else poc_list
                for fidx in frames:
                    if fidx >= d['data_count']:
                        sys.exit("exceed max number of frames ({})".format(d['data_count']))
                    for y0 in range(nb_h):
                        for x0 in range(nb_w):
                            self.patch_info.append(PatchInfo(didx,fidx,x0,y0))
                     
    def nb_patches(self):
         return len(self.patch_info)
     

    def getPatchData(self,idx,comp,border_size=0):
        assert(idx<len(self.patch_info))
        pinfo=self.patch_info[idx]
        d=self.database[pinfo.data_index]
        psize=self.patch_size
        bsize=border_size
        # print(pinfo,d)
        chroma_block=('_U' in comp[0] or '_V' in comp[0])
        w=int(d['width'])
        h=int(d['height'])
        frame_size_Y=w*h
        if chroma_block:
            psize//=2
            bsize//=2
            w//=2
            h//=2
        tsize=bsize+psize+bsize
        if self.generate_type:
            x0 = (pinfo.patch_x0+1)*psize-bsize
            y0 = (pinfo.patch_y0+1)*psize-bsize
        else:
            x0 = pinfo.patch_x0*psize
            y0 = pinfo.patch_y0*psize
        t = np.zeros((1,tsize,tsize,len(comp)),dtype='float32')
        
        for idx, c in enumerate(comp):
            assert(c in self.components)
                           
            if 'org' in c:
                fn=d['original_yuv']
                off_frame=d['original_frame_skip']+pinfo.frame_index
                if d['original_bitdepth'] == 8: # 8bits
                    norm=self.normalizer_org8bits
                    b='uint8' 
                    nbb = 1
                else: # 10bits
                    norm=self.normalizer_org10bits
                    b='uint16'                
                    nbb = 2
                off = off_frame*(frame_size_Y*nbb*3//2)
                if c == 'org_U': 
                    off+=frame_size_Y*nbb                  
                elif c == 'org_V': 
                    off+=frame_size_Y*nbb+(frame_size_Y*nbb)//4
                if self.generate_type:
                    off+= y0*w*nbb                  
                    v = readData2(tsize,norm,fn,off,b,w,x0)
                else:
                    v = readData(psize,bsize,norm,fn,off,b,h,w,x0,y0)
                
            elif 'rec_after_dbf' in c or 'rec_before_dbf' in c or 'pred' in c or 'cu_average' in c or 'bs' in c:
                fn=d['dirname']+'/'+d['basename']+self.suffix[c[:-2]]
                nbb=2 # 16 bits data
                off=pinfo.frame_index*(frame_size_Y*nbb*3//2)
                if '_U' in c: 
                    off+=frame_size_Y*nbb
                elif '_V' in c: 
                    off+=frame_size_Y*nbb+(frame_size_Y*nbb)//4
                if self.generate_type:
                    off+= y0*w*nbb
                if   'rec_after_dbf' in c or 'rec_before_dbf' in c: norm = self.normalizer_rec
                elif 'pred' in c :          norm = self.normalizer_pred
                elif 'bs' in c :            norm = self.normalizer_bs
                elif 'cu_average' in c :     norm = self.normalizer_cu_average
                     
                if self.generate_type:
                    v = readData2(tsize,norm,fn,off,'uint16',w,x0)
                else:
                    v = readData(psize,bsize,norm,fn,off,'uint16',h,w,x0,y0)
                
            elif c == 'qp_slice':
                fn=d['dirname']+'/'+d['basename']+self.suffix['qp_slice']
                norm=self.normalizer_qp
                off=pinfo.frame_index*4
                v = readOne(psize,bsize,norm,fn,off,'int32')

            elif c == 'qp_base':
                norm=self.normalizer_qp
                f = float(d['qp_base'])/norm                
                v = np.full((tsize,tsize),f,dtype='float32')                 
            elif c == 'slice_type':
                fn=d['dirname']+'/'+d['basename']+self.suffix['slice_type']
                norm=1
                off=pinfo.frame_index*4
                v = readOne(psize,bsize,norm,fn,off,'int32')
            else:
                 sys.exit("Unkwown component {}".format(c))
            t[0,:,:,idx]=v
        return t
            