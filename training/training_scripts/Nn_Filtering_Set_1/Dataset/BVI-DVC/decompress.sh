
for file in original_videos/*.mp4
do
echo $file
filename=$(basename $file .mp4)
echo $filename
ffmpeg -i original_videos/$filename.mp4 -pix_fmt yuv420p10le yuv/$filename.yuv 1>../log/$filename.txt 2>&1
done
