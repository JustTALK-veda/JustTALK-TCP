#include <opencv2/opencv.hpp>

namespace pano
{
    int getCameraIntrinsicParameters(cv::Mat& cameraMatrix, cv::Mat& distCoeffs);
    int getWarpingMap(cv::Mat& map_LC_X, cv::Mat& map_LC_Y, 
                        cv::Mat& map_RC_X, cv::Mat& map_RC_Y,
                        int w, int h);
    int makePanorama(cv::Mat& pano, 
                    const cv::Mat& srcL, const cv::Mat& srcC, const cv::Mat& srcR, 
                    cv::Mat map_LC_X, cv::Mat map_LC_Y, 
                    cv::Mat map_RC_X, cv::Mat map_RC_Y, 
                    int w, int h);
}