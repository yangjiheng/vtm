import matplotlib.pyplot as plt
import numpy as np
import json
import sys


with open(sys.argv[1], "r") as file:
  content = file.read()
  dcontent = json.loads(content)
         
file=open(dcontent['data'],"r")
s=dcontent['patch_size']
b=dcontent['border_size']
d=len(dcontent['components'])
c=dcontent['nb_patches']
sb=s+2*b

for c in range(c):
 t=np.fromfile(file,dtype='float32',count=sb*sb*d).reshape((sb,sb,d))
 fig, ax = plt.subplots(nrows=1, ncols=d)
 i = 0
 for col in ax:
   col.set_title(dcontent['components'][i])
   col.imshow(t[:,:,i],cmap='gray',vmin=0.,vmax=1.)
   i+=1
 plt.show()
   

