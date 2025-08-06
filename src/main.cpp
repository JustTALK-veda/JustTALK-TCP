#include <thread>

#include "tcp.h"
#include "rtsp.h"
#include "voice.h"
#include "cam.h"
#include "detect.h"

extern cv::Mat panorama_frame;

int angle = 0;
int undistorted_w, undistorted_h;
std::vector<std::vector<int>> detect_results(3);
std::vector<int> detect_results_concat;

bool rtsp_connected = false;

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "[main] Usage: " << argv[0] << " <overlap threshold>\n";
        return -1;
    }
    
    double overlap_threshold = std::stod(argv[1]);
    if (overlap_threshold < 0 || overlap_threshold > 1) {
        std::cerr << "[main] Overlap threshold must be between 0 and 1.\n";
        return -1;
    }

    std::thread rtsp_thread( []() {
        int res = rtsp::rtspClientThread();
        if (res<0){
            std::cout << "rtspClientThread error\n";
            exit(1);
        }
    });

    std::cout << "waiting rtsp server connect...\n";

    while(true)
        if (rtsp_connected) break;

    std::thread tcp_thread( [overlap_threshold]() {
        tcp::metadataServerThread(overlap_threshold);
    });

    // //음성 인식 스레드 시작
    std::thread voice_thread( [&] () {
        int fd = open("/dev/jstdev", O_RDONLY);
        if (fd < 0) {
            perror("open");
            return ;
        }
        /* Buffers */
        uint8_t rx_buf[voice::TOTAL_BYTES];
        float ch1_buf[voice::NUM_SAMPLES];
        float ch2_buf[voice::NUM_SAMPLES];
        float ch3_buf[voice::NUM_SAMPLES];

        int angle_arr[5];
        int angle_idx = 0;
        int angle_num = 0;
        int _angle;
        int filtered_angle;
        int no_voice_time;
        
        while (1) {
            ssize_t len = read(fd, &rx_buf[0], voice::TOTAL_BYTES);  // reading end of DATA
            if (len < 0) {
                perror("read");
                break;
            }
            _angle = voice::get_sound_direction(rx_buf, ch1_buf, ch2_buf, ch3_buf, voice::NUM_SAMPLES, voice::FS);
            if(_angle>=0)
            {
                angle_arr[angle_idx] = _angle;
                angle_idx = (angle_idx+1) % voice::FILTER_NUM;

                if(angle_num < voice::FILTER_NUM)
                {
                    angle_num++;
                }
                if(angle_num == voice::FILTER_NUM)
                {
                    filtered_angle = voice::median_filter(angle_arr, voice::FILTER_NUM);
                    no_voice_time = 0;
                }
                angle = filtered_angle;
            }
            else
            {
                no_voice_time++;
                if(no_voice_time >= 50)
                {
                    angle = -1;
                }
            }

        }
        close(fd);    
    });

    // std::thread voice_thread( [&] () {
    //     while(true)
    //     {
    //         std::this_thread::sleep_for(std::chrono::seconds(3));
    //         angle = (angle + 90) % 360;
    //         std::cout << "Fake angle: " << angle << "\n";
    //     }
    // });

    // yolo detect
    std::thread yolo_thread([] () {
        std::vector<std::pair<cv::Mat,cv::Mat>> maps(3);
        std::vector<std::string> paths = {"config/fisheye_calibration_L.yml",
                                           "config/fisheye_calibration_C.yml",
                                           "config/fisheye_calibration_R.yml"};

        for (size_t i=0; i<maps.size(); i++)
        {
            cv::Mat& map1 = maps[i].first;
            cv::Mat& map2 = maps[i].second;
            // cam::getUndistortionMap_fisheye(map1, map2, rtsp::cam_W, rtsp::cam_H, paths[i]);
            cam::getUndistortionMap_hemi(map1, map2, rtsp::cam_W, rtsp::cam_H);
        }

        undistorted_w = static_cast<int>(maps[0].first.cols);
        undistorted_h = static_cast<int>(maps[0].first.rows);

        ncnn::Net yolo11;
        float prob_threshold = 0.25f;
        float nms_threshold = 0.45f;
        detect::load_yolo11(yolo11, "../config/model/yolo11n/");

        std::vector<cv::Mat> undistorted_frames(3);
        cv::Mat undistorted_concat;
        while(true)
        {
            // #ifdef DEBUG
                std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            // #endif
            if(panorama_frame.empty()){
                std::cerr << "[yolo_thread] panorama_frame is empty\n";
                continue;
            }

            for (size_t i = 0; i < 3; ++i) 
            {
                // cv::remap(mat(cv::Rect(i*rtsp::cam_W, 0, rtsp::cam_W, rtsp::cam_H)), undistorted_frames[i], maps[i].first, maps[i].second, cv::INTER_LINEAR);
                cv::remap(panorama_frame(cv::Rect(i*rtsp::cam_W, 0, rtsp::cam_W, rtsp::cam_H)), undistorted_frames[i], maps[i].first, maps[i].second, cv::INTER_NEAREST);

                // undistorted_frames[i] = mat(cv::Rect(i*rtsp::cam_W, 0, rtsp::cam_W, rtsp::cam_H)).clone();
            }

            std::vector<std::thread> threads;
            for (size_t i = 0; i < undistorted_frames.size(); ++i) 
            {
                if (undistorted_frames[i].empty()) 
                {
                    std::cerr << "[yolo_thread] undistorted frame [" << i << "] is empty\n";
                    continue;
                }
                
                // 2) 스레드 생성 시 threads 벡터에 emplace_back
                threads.emplace_back(
                    detect::detect_yolo11,
                    std::ref(yolo11),
                    std::ref(undistorted_frames[i]),
                    std::ref(detect_results[i]),
                    prob_threshold,
                    nms_threshold
                );
            }

            for (auto &t : threads) {
                if (t.joinable())
                    t.join();
            }
            
            // cv::hconcat(undistorted_frames, undistorted_concat);
            // detect::detect_yolo11(yolo11,
            //                     undistorted_concat, 
            //                     detect_results_concat,
            //                     prob_threshold,
            //                     nms_threshold);
            
            // #ifdef DEBUG
                std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
                std::chrono::duration<double> elapsed_seconds = end - start;
                std::cout << "Detection time: " << elapsed_seconds.count() << " seconds\n";
                std::cout << "FPS : " << 1.0 / elapsed_seconds.count() << "\n";
            // #endif
        }
    });

    rtsp_thread.join();
    tcp_thread.join();
    voice_thread.join();
    yolo_thread.join();

    return 0;
}