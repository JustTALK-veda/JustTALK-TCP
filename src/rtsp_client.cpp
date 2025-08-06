#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/rtsp-server/rtsp-server.h>
#include <opencv2/opencv.hpp>

#include "rtsp.h"

cv::Mat panorama_frame;
extern bool rtsp_connected;

namespace rtsp
{
    int rtspClientThread()
    {
        gst_init(nullptr, nullptr);
        std::string m_url = "rtsps://192.168.0.50:8555/low";

        std::ostringstream oss;
        oss << "rtspsrc location=" << m_url
            << " latency=100 tls-validation-flags=0 ! "
            "decodebin ! "
            "videoconvert ! "
            "video/x-raw,format=RGB ! "
            "appsink name=mysink";

        std::string pipelineStr = oss.str();

        GstElement* pipeline = gst_parse_launch(pipelineStr.c_str(), nullptr);
        if (!pipeline)
        {
            std::cerr << "[rtspServerThread] 파이프라인 생성 실패";
            return -1;
        }

        
        std::cout << "[rtspServerThread] 파이프라인 생성 성공\n";

        GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "mysink");
        if (!sink)
        {
            std::cerr << "[rtspServerThread] appsink 핸들 가져오기 실패";
            gst_object_unref(pipeline);
            return -1;
        }

        std::cout << "[rtspServerThread] 파이프라인 생성 성공\n";

        g_object_set(sink,
                    "emit-signals", FALSE,
                    "sync", FALSE,
                    "max-buffers", 1,
                    "drop", TRUE,
                    nullptr);

        gst_element_set_state(pipeline, GST_STATE_PLAYING);
        std::cout << "[rtspServerThread] rtsp streaming starts\n";
        rtsp_connected = true;

        while (true)
        {
            #ifdef DEBUG
            std::cout << "[rtspServerThread] sample 수신 대기 중";
            #endif

            GstSample* sample = gst_app_sink_pull_sample(GST_APP_SINK(sink));
            if (!sample)
            {
                std::cout << "[rtspServerThread] sample 수신 실패";
                continue;
            }

            #ifdef DEBUG
            std::cout << "[rtspServerThread] sample 수신 성공";
            #endif

            GstBuffer* buffer = gst_sample_get_buffer(sample);
            GstMapInfo map;
            if (!gst_buffer_map(buffer, &map, GST_MAP_READ))
            {
                std::cout << "[rtspServerThread] 버퍼 매핑 실패\n";
                gst_sample_unref(sample);
                continue;
            }

            int width = 0, height = 0;
            GstCaps* caps = gst_sample_get_caps(sample);
            GstStructure* s = gst_caps_get_structure(caps, 0);
            gst_structure_get_int(s, "width", &width);
            gst_structure_get_int(s, "height", &height);

            panorama_frame = cv::Mat(height, width, CV_8UC3, (char*)map.data);

            #ifdef DEBUG
            std::cout << "[rtspServerThread] width =" << width << ", height =" << height << '\n';
            #endif

            gst_buffer_unmap(buffer, &map);
            gst_sample_unref(sample);
        }

        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(pipeline);
        return 0;
    }
}