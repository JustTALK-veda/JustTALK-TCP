#pragma once

#include "layer.h"
#include "net.h"

#if defined(USE_NCNN_SIMPLEOCV)
#include "simpleocv.h"
#else
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#endif
#include <float.h>
#include <stdio.h>
#include <vector>
#include <iostream>
#include <string>

namespace detect
{
    struct Object
    {
        cv::Rect_<float> rect;
        int label;
        float prob;
    };

    int load_yolo11(ncnn::Net& yolo11, char* model_path);
    int detect_yolo11(ncnn::Net& yolo11, cv::Mat& frame, std::vector<int>& metadata, float prob_threshold, float nms_threshold);
    void filterIdenticalObjects(std::vector<int>& rect_data, int frame_width, double overlap_threshold);
}