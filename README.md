# Required Package
- gstreamer
- gstreamer-rstp
- opencv4
- nlohmann json 
- ncnn

# How to build
``` shell 
cd justTALK
mkdir build && cd build
cmake .. # options DEBUG, USE_RPI_CAM ex) cmake .. -DUSE_RPI_CAM=ON
make -j$(nproc)
```

# directory sturcture
/
|-build/
|-config/
    |-model/
        |-yolov11n/
            |-model.ncnn.bin
            |-model.ncnn.param
    |-camera_calibration_fisheye.yml
    |-homography.yml