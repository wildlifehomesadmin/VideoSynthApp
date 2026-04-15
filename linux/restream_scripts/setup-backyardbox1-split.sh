# 1. Clear the failed container
docker rm -f backyardbox1-split

# 2. Run the High-Stability Vertical Stitcher
docker run -d --name backyardbox1-split \
  --restart always \
  --network host \
  --device /dev/dri:/dev/dri \
  jrottenberg/ffmpeg:vaapi \
  -init_hw_device vaapi=intel:/dev/dri/renderD128 \
  -filter_hw_device intel \
  -re \
  -rtsp_transport tcp -thread_queue_size 4096 -i "rtsp://192.168.3.165:7447/rS7T2Y2e3QJHGKQ5" \
  -rtsp_transport tcp -thread_queue_size 4096 -i "rtsp://192.168.3.165:7447/oQCIofxsvkayUQgE" \
  -filter_complex \
  "[0:v]fifo,format=nv12,hwupload,scale_vaapi=w=1280:h=720,hwdownload,format=nv12[v1]; \
   [1:v]fifo,format=nv12,hwupload,scale_vaapi=w=1280:h=720,hwdownload,format=nv12[v2]; \
   [v1][v2]vstack=inputs=2,format=nv12,hwupload[v_out]; \
   [1:a]aresample=async=1000:min_hard_comp=0.010000:first_pts=0[a_out]" \
  -map "[v_out]" \
  -map "[a_out]" \
  -c:v h264_vaapi -r 30 -vsync cfr -b:v 4500k -maxrate 5000k -bufsize 10000k \
  -profile:v high -level 4.2 -g 60 -bf 0 \
  -c:a aac -b:a 128k -ar 44100 -ac 2 -strict -2 \
  -metadata:s:a:0 bitrate=128000 \
  -f flv -flvflags no_duration_filesize "rtmp://192.168.3.50/13d672a5-14d3-4865-a02d-d27f42f2896b.stream?rw_timeout=5000000"