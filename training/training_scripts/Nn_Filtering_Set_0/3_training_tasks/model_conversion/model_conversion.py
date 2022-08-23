from nn_model_for_conversion import Net
import argparse
import numpy as np
import torch
from argparse import ArgumentParser

if __name__ == '__main__':
    model = Net()
    model_name = 'model_1000.pth'
    model.load_state_dict(torch.load(model_name, map_location=lambda storage, loc: storage)["network"])
    model.eval()

    h = 144
    w = 144
    s0 = (3, h, w)
    s1 = (1, h, w)

    input0 = np.linspace(-1.,1,np.prod(s0)).reshape((1,h,w,3)).astype(np.float32) # in sadl, tensor are nhwc...
    input0 = np.transpose(input0,(0,3,1,2)) # transpose for pytorch
    input0 = torch.from_numpy(input0)
    input0.requires_grad=True

    input1 = np.linspace(-1.,1,np.prod(s1)).reshape((1,h,w,1)).astype(np.float32) # in sadl, tensor are nhwc...
    input1 = np.transpose(input1,(0,3,1,2)) # transpose for pytorch
    input1 = torch.from_numpy(input1)
    input1.requires_grad=True


    output = model(input0, input0, input1, input1, input1)
    print("Output",output)
    torch.onnx.export(model, (input0, input0, input1, input1, input1), "./IB_model.onnx") 
