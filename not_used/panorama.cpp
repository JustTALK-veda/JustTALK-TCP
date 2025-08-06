#include "panorama.h"
#include <opencv2/opencv.hpp>

namespace pano
{
    const int LEFT = 0;
    const int CENTER = 1;
    const int RIGHT = 2;

    int getCameraIntrinsicParameters(cv::Mat& cameraMatrix, cv::Mat& distCoeffs) 
    {
        cv::FileStorage fs("../config/camera_calibration_fisheye.yml", cv::FileStorage::READ);
        if (!fs.isOpened()) 
        {
            std::cerr << "❌ cannot open camera_calibration_fisheye.yml" << std::endl;
            return -1;
        }

        fs["K"] >> cameraMatrix;
        fs["D"] >> distCoeffs;
        fs.release();

        return 0;
    }

    int getWarpingMap(cv::Mat& map_LC_X, cv::Mat& map_LC_Y, 
                        cv::Mat& map_RC_X, cv::Mat& map_RC_Y,
                        int w, int h) 
    {
        // let H cached in map
        cv::FileStorage fs("../config/homography.yml", cv::FileStorage::READ);
        if (!fs.isOpened()) 
        {
            std::cerr << "❌ cannot open homography.yml" << std::endl;
            return -1;
        }

        cv::Mat H_LC, H_RC;
        fs["H_LC"] >> H_LC;
        fs["H_RC"] >> H_RC;
        fs.release();

        if (!H_LC.empty()) 
        {
            cv::Mat H_LC_inv = H_LC.inv();
            
            for(int y = 0; y < h; y++)
            {
                for(int x = 0; x < 2*w; x++)
                {
                    // 동차좌표 역변환: (u,v,1) → (x',y',w')
                    double rx = H_LC_inv.at<double>(0,0)*x + H_LC_inv.at<double>(0,1)*y + H_LC_inv.at<double>(0,2);
                    double ry = H_LC_inv.at<double>(1,0)*x + H_LC_inv.at<double>(1,1)*y + H_LC_inv.at<double>(1,2);
                    double rw = H_LC_inv.at<double>(2,0)*x + H_LC_inv.at<double>(2,1)*y + H_LC_inv.at<double>(2,2);
                    // 실제 원본 좌표
                    map_LC_X.at<float>(y,x) = float(rx / rw);
                    map_LC_Y.at<float>(y,x) = float(ry / rw);
                }
            } 
        }

        if (!H_RC.empty()) 
        {
            cv::Mat H_RC_inv = H_RC.inv();
            for(int y = 0; y < h; y++)
            {
                for(int x = 0; x < 2*w; x++)
                {
                    // 동차좌표 역변환: (u,v,1) → (x',y',w')
                    double rx = H_RC_inv.at<double>(0,0)*x + H_RC_inv.at<double>(0,1)*y + H_RC_inv.at<double>(0,2);
                    double ry = H_RC_inv.at<double>(1,0)*x + H_RC_inv.at<double>(1,1)*y + H_RC_inv.at<double>(1,2);
                    double rw = H_RC_inv.at<double>(2,0)*x + H_RC_inv.at<double>(2,1)*y + H_RC_inv.at<double>(2,2);
                    // 실제 원본 좌표
                    map_RC_X.at<float>(y,x) = float(rx / rw);
                    map_RC_Y.at<float>(y,x) = float(ry / rw);
                }
            } 
        }

        return 0;
    }

    void copyToPanorama(const cv::Mat &srcL, const cv::Mat &srcC, const cv::Mat &srcR, cv::Mat &pano, int w, int h) 
    {
        pano.setTo(cv::Scalar::all(0));
        
        // center copy
        cv::Mat roiC(pano, cv::Rect(w, 0, w, h));
        srcC.copyTo(roiC);
        
        // 왼쪽 복사
        cv::Mat roiL(pano, cv::Rect(0, 0, 2*w, h));
        srcL.copyTo(roiL, srcL);
        
        // 오른쪽 복사
        cv::Mat roiR(pano, cv::Rect(w, 0, 2*w, h));
        srcR.copyTo(roiR, srcR);
    }

    void copyToPanoramaAlphaBlending(const cv::Mat &srcL,
                        const cv::Mat &srcC,
                        const cv::Mat &srcR,
                        cv::Mat &pano,
                        int w, int h)
    {
        // 초기화
        pano.setTo(cv::Scalar::all(0));

        cv::Mat roiL(pano, cv::Rect(0, 0, 2*w, h));
        addWeighted(srcL, 0.33, roiL, 0.33, 0.0, roiL);

        cv::Mat roiR(pano, cv::Rect(w, 0, 2*w, h));
        addWeighted(srcR, 0.33, roiR, 0.33, 0.0, roiR);

        cv::Mat roiC(pano, cv::Rect(w, 0, w, h));
        addWeighted(srcC, 0.33, roiC, 0.33, 0.0, roiC);
    }

    int makePanorama(cv::Mat& pano, const cv::Mat& srcL, const cv::Mat& srcC, const cv::Mat& srcR, cv::Mat map_LC_X, cv::Mat map_LC_Y, cv::Mat map_RC_X, cv::Mat map_RC_Y, int w, int h)
    {
        // Warp each source image to the panorama
        cv::Mat warpedL(h, 2*w, srcL.type());
        cv::Mat warpedR(h, 2*w, srcR.type());
        
        remap(srcL, warpedL, map_LC_X, map_LC_Y, cv::INTER_LINEAR, cv::BORDER_CONSTANT);

        // remap(srcR, warpedR, map_RC_X, map_RC_Y, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        warpedR.setTo(cv::Scalar::all(0)); // 오른쪽 이미지는 초기화 후 복사
        srcR.copyTo(warpedR(cv::Rect(w, 0, w, h)));

        // copyToPanorama(warpedL, srcC, warpedR, pano, w, h);
        copyToPanoramaAlphaBlending(warpedL, srcC, warpedR, pano, w, h);

        return 0;
    }
}