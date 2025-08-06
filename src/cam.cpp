#include <iostream>
#include <thread>
#include <mutex>
#include <vector>
#include <atomic>

#include <opencv2/opencv.hpp>
#include <gst/gst.h>
         
#include "cam.h"
#include "panorama.h"

extern cv::Mat panorama_frame;
extern std::mutex panorama_mutex;
extern guint64 global_timestamp;
extern std::atomic<bool> running;

std::vector<cv::Mat> frames;
std::mutex frames_mutex;
std::vector<cv::Mat> undistorted_frames;
std::mutex undistorted_frames_mutex;

namespace cam
{
    int NUM_CAMERAS;
    int cam_W, cam_H;

    std::vector<std::string> getUSBCamDevices() 
    {
        std::vector<std::string> devs;
        // popen 으로 v4l2-ctl 호출
        std::array<char, 128> buffer;
        std::string cmd = "v4l2-ctl --list-devices";
        std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd.c_str(), "r"), pclose);
        if (!pipe) 
        {
            std::cerr << "v4l2-ctl 호출 실패\n";
            return devs;
        }

        bool inUSB = false;
        while (fgets(buffer.data(), buffer.size(), pipe.get())) 
        {
            std::string line(buffer.data());
            // 줄 끝 개행 제거
            if (!line.empty() && line.back() == '\n') 
                line.pop_back();

            // "USB Camera:" 라인 찾으면 다음 줄부터 파싱 시작
            if (line.rfind("USB Camera:", 0) == 0) 
            {
                inUSB = true;
                continue;
            }
            
            if (inUSB) 
            {
                // 앞 공백 제거
                auto firstNon = line.find_first_not_of(" \t");
                if (firstNon == std::string::npos) continue;
                std::string dev = line.substr(firstNon);
                // /dev/video 로 시작하면 첫 번째 디바이스 파일로 인식
                if (dev.rfind("/dev/video", 0) == 0) 
                {
                    devs.push_back(dev);
                    inUSB = false;  // 같은 블록의 나머지는 무시

                } 
                std::sort(devs.begin(), devs.end());
            }
        }

        #ifdef DEBUG
        for (const auto& dev : devs)
            std::cout << "Found camera: " << dev << std::endl;
        #endif
        
        return devs;
    }

    int getUndistortionMap_hemi(cv::Mat& transform_map_x, cv::Mat& transform_map_y, int cam_W, int cam_H) 
    {
        // allocate transfomation maps
        int n_width = cam_W, n_height = cam_H;
        transform_map_x = cv::Mat(n_height, n_width, CV_32FC1);
        transform_map_y = cv::Mat(n_height, n_width, CV_32FC1);

        // distortion parameters
        int Cx = n_width / 2; 
        int Cy = n_height / 2;
        double F = (double)n_width / CV_PI;
        
        for (int v = 0; v < n_height; v++) 
        {
            for (int u = 0; u < n_width; u++) 
            {
                // implement hemi-cylinder target model
                double xt = double(u);
                double yt = double(v - Cy);

                double r = (double)n_width / CV_PI;
                double alpha = double(n_width - xt) / r;
                double xp = r * cos(alpha);
                double yp = /*((double)nWidth / (double)nHeight) **/ yt;
                double zp = r * fabs(sin(alpha));

                double rp = sqrt(xp * xp + yp * yp);
                double theta = atan(rp / zp);

                double x1 = F * theta * xp / rp;
                double y1 = F * theta * yp / rp;

                transform_map_x.at<float>(v, u) = (float)x1 + (float)Cx;
                transform_map_y.at<float>(v, u) = (float)y1 + (float)Cy;
            }
        }

        return 0;
    }

    int getUndistortionMap_fisheye(cv::Mat& map1, cv::Mat& map2, int cam_W, int cam_H)
    {
        // 🔹 K, D 불러오기
        cv::FileStorage fs("../config/camera_calibration_fisheye.yml", cv::FileStorage::READ);
        if (!fs.isOpened()) 
        {
            std::cerr << "cannot open camera_calibration_fisheye.yml" << std::endl;
            return -1;
        }

        cv::Mat K, D;
        fs["K"] >> K;
        fs["D"] >> D;
        fs.release();

        cv::Size input_size(cam_W, cam_H);
        
        int W = static_cast<int>(cam_H * M_PI + 0.5);
        W -= W % 16; // 16의 배수로 맞추기
        cv::Size output_size(W, cam_H);
        double f = W / M_PI;

        cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
        // Mat newK;
        cv::Mat newK = cv::Mat::eye(3, 3, CV_64F);
        newK.at<double>(0,0) = f;
        newK.at<double>(1,1) = f;
        newK.at<double>(0,2) = W * 0.5;  // principal point x-center
        newK.at<double>(1,2) = cam_H * 0.5;  // principal point y-center
        
        double alpha = 0.0; // 0.0: 원본 이미지 크기 유지, 1.0: 새 이미지 크기에 맞춤
        
        cv::fisheye::estimateNewCameraMatrixForUndistortRectify(K, D, input_size, R, newK, alpha, output_size);
        cv::fisheye::initUndistortRectifyMap(K, D, R, newK, output_size, CV_16SC2, map1, map2);

        return 0;
    }
}
