# 1. Clear the failed container
  docker rm -f backyardbox1-outside-premium

# 2. Run the High-Stability Vertical Stitcher
  docker run -d --name backyardbox1-outside-premium \
  --restart always \
  --network host \
  --device /dev/dri:/dev/dri \
  jrottenberg/ffmpeg:vaapi \
  -init_hw_device vaapi=intel:/dev/dri/renderD128 \
  -filter_hw_device intel \
  -re \
  -rtsp_transport tcp -thread_queue_size 2048 \
  -stimeout 5000000 \
  -i "rtsp://192.168.3.165:7447/tOxsFHmExNA4dNez" \
  -vf "format=nv12,hwupload,scale_vaapi=w=2560:h=1440" \
  -af "aresample=async=1:min_hard_comp=0.1:first_pts=0" \
  -c:v h264_vaapi -b:v 9000k -maxrate 12000k -bufsize 20000k \
  -g 60 -bf 0 \
  -c:a aac -b:a 128k -ar 44100 \
  -f flv -flvflags no_duration_filesize "rtmp://192.168.3.50/3e8d7ba1-fa2b-4d56-bd17-3502e1cc877a.stream?rw_timeout=5000000"