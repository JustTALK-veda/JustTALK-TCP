#pragma once

#include <opencv2/opencv.hpp>

namespace cam
{
    int captureThread();
    int getUndistortionMap_hemi(cv::Mat& transform_map_x, cv::Mat& transform_map_y, int cam_W, int cam_H);
}
