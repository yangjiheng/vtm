import os

mp4_dir = './Video'
yuv_dir = './TVD_Video_YUV'
if not os.path.exists(yuv_dir):
    os.makedirs(yuv_dir)

for mp4_file in sorted(os.listdir(mp4_dir)):
    if '_10bit_' not in mp4_file:
        continue
    
    mp4_path = os.path.join(mp4_dir, mp4_file)
    yuv_path = os.path.join(yuv_dir, mp4_file[:-4]+'.yuv')
    if not os.path.exists(tar):
        os.makedirs(tar)
    
    size = mp4_file.split('_')[1]
    
    cmd = f'ffmpeg -i {mp4_path} -pix_fmt yuv420p10le {yuv_path}'
    os.system(cmd)
    
    
