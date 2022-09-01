import torch
import torch.nn as nn
from net import ConditionalNet
import numpy as np
import os

# input
yuv = np.ones((1, 1, 32, 32), dtype=np.float32)
pred = np.ones((1, 1, 32, 32), dtype=np.float32)
split = np.ones((1, 1, 32, 32), dtype=np.float32)
bs = np.ones((1, 1, 32, 32), dtype=np.float32)
qp = np.ones((1, 1, 32, 32), dtype=np.float32)

# model = nn.DataParallel(ConditionalNet(96, 8)) # if model is trained on multiple GPUs
model = ConditionalNet(96, 8) # if model is trained with single GPU
state = torch.load('50.ckpt', map_location=torch.device('cpu'))
model.load_state_dict(state)

dummy_input = (torch.from_numpy(yuv), torch.from_numpy(pred), torch.from_numpy(split), torch.from_numpy(bs), torch.from_numpy(qp))
torch.onnx.export(model.module, dummy_input, "NnlfSet1_LumaCNNFilter_IntraSlice.onnx")






