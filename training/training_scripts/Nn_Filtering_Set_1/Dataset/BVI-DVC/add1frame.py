from __future__ import print_function, division
import os

yuv_dir = 'yuv' # 64 frames YUV files
yuv_dir2 = 'yuv65Frames' # 65 frames YUV files
yuv_list = os.listdir(yuv_dir)

for file in yuv_list:
    print(file)
    file_id = file.split('.')[0]
    resolution = file_id.split('_')[1]
    w = int(resolution.split('x')[0])
    h = int(resolution.split('x')[1])
    fid_out = open(os.path.join(yuv_dir2, file), 'wb')
    w_c = int(w / 2)
    h_c = int(h / 2)
    with open(os.path.join(yuv_dir, file), 'rb') as fid_in:
        for i_frame in range(64):
            y = fid_in.read(h * w * 2)
            u = fid_in.read(h_c * w_c * 2)
            v = fid_in.read(h_c * w_c * 2)
            fid_out.write(y)
            fid_out.write(u)
            fid_out.write(v)
    fid_out.write(y) # duplicate the last frame
    fid_out.write(u) # duplicate the last frame
    fid_out.write(v) # duplicate the last frame
    fid_out.close()


