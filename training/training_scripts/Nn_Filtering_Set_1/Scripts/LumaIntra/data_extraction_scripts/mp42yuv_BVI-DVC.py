
import csv
import sys
import os
import time
from sys import platform
import subprocess
from subprocess import Popen, PIPE


srcdir = '/proj/video_data4/videosim/ejacstr/extract/BVI-DVC_mp4/Videos/'
destdir = '/proj/video_no_backup/videosim/ejacstr/jvet_training_extraction/links_to_AB0053_data/BVI_DVC_train_yuv/'
mycurrentdir = '/proj/video_data3/videosim/ejacstr/JVET/replication/loopNN/our_data_generation/jvet-v0115-training/tools/toshare/'    
executablefile = "/proj/video_data3/videosim/ejacstr/JVET/replication/loopNN/our_data_generation/jvet-v0115-training/tools/toshare/ffmpeg_bin/ffmpeg-5.0.1-amd64-static/ffmpeg"

csvdir = mycurrentdir + '/csv/'
filecsv = csvdir + 'training-data.csv'
seqnum = 0
cnt = 0
cntfound = 0

with open(filecsv, newline='') as csvfile1:
    reader = csv.DictReader(csvfile1)
    
    for row in reader:
        videoname = row['Sequence'][0:-4]
        if videoname[0:len(sys.argv[1])] == sys.argv[1] and row['Sequence'][-3:] == 'mp4':  
            cnt += 1
            for image_path in os.listdir(srcdir):                                        
                input_path = srcdir + image_path
                dest_path = destdir + videoname + '.yuv'
                if videoname == image_path[0:-4]:
                    cntfound +=1
                    if os.path.exists(dest_path)==False: 
                        print(dest_path)
                        p1 = Popen([executablefile,  "-i", input_path, "-pix_fmt","yuv420p10le", dest_path], stdout=PIPE, stderr=PIPE)
                        # Avoid having all decodings start at the same time (to not overload system).
                        print('Waiting 20 seconds before starting next. (Remove this if your system can handle it.)')
                        time.sleep(20)
                    break
            
print('Complete checking {} seqs.'.format(cnt))
print('We found {} seqs.'.format(cntfound))
print('{} sequences not found.'.format(cnt - cntfound))
