#include <gst/gst.h>
#include <gst/rtsp-server/rtsp-server.h>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>              
#include <netinet/in.h>        
#include <unistd.h>            
#include <sys/socket.h>        
#include <arpa/inet.h>         

#include "cam.h" 
#include "tcp.h" 

#define RTSP_PORT "8555" 
#define CERT_FILE "rtsp_server.crt"
#define KEY_FILE "rtsp_server.key"

// 전역 변수
std::mutex panorama_mutex;
cv::Mat panorama_frame;
std::atomic<bool> running(true);
guint64 global_timestamp = 0;

typedef struct{
    int is_high_quality;
} Fps_t;

// RTSP 프레임 전송 루프
void loopPushFrame(GstElement* appsrc, int sleep_second) 
{
    guint64 timestamp = 0;
    while (running) 
    {
        #ifdef DEBUG
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        #endif
        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(panorama_mutex);
            if (panorama_frame.empty()) continue;
            frame = panorama_frame.clone();  
        }

        if (!frame.isContinuous()) frame = frame.clone();
        int size = frame.total() * frame.elemSize();
        GstBuffer *buffer = gst_buffer_new_allocate(NULL, size, NULL);
        GstMapInfo map;
        gst_buffer_map(buffer, &map, GST_MAP_WRITE);
        memcpy(map.data, frame.data, size);
        gst_buffer_unmap(buffer, &map);

        GST_BUFFER_PTS(buffer) = timestamp;
        GST_BUFFER_DURATION(buffer) = gst_util_uint64_scale_int(1, GST_SECOND, 30);
        timestamp += GST_BUFFER_DURATION(buffer);

        GstFlowReturn ret;
        g_signal_emit_by_name(appsrc, "push-buffer", buffer, &ret);
        gst_buffer_unref(buffer);

        if (ret != GST_FLOW_OK) 
        {
            std::cerr << "GStreamer frame send failed\n";
            std::cerr << "Error: " << gst_flow_get_name(ret) << std::endl;
            break;
        }
        #ifdef DEBUG
            std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
            std::chrono::duration<double, std::milli> elapsed = end - start;
            double fps = 1000.0 / elapsed.count();
            std::cout << "[loopPushFrame]" <<"Frame time: " << elapsed.count() << " ms, FPS: " << fps << std::endl;
        #endif

        if (sleep_second > 0)
            // sleep for a while to control frame rate
            // 30 FPS = 1000 ms / 30 = 33.33 ms
            // sleep_second 는 초 단위로 설정
            // 예: 1초마다 프레임 전송
            std::this_thread::sleep_for(std::chrono::milliseconds(1000 / 30 * sleep_second));
    }
}

// RTSP 설정 콜백
static void onMediaConfigure(GstRTSPMediaFactory *factory, GstRTSPMedia *media, gpointer user_data) 
{
    GstElement *element = gst_rtsp_media_get_element(media);
    GstElement *appsrc = gst_bin_get_by_name_recurse_up(GST_BIN(element), "mysrc");
    
    // 2) 최초 프레임 크기 가져오기 (panorama_frame 은 이미 캡처 쓰레드에서 업데이트 중)
    cv::Mat first_frame;
    int width, height;
    {
        std::lock_guard<std::mutex> lock(panorama_mutex);
        // 아직 빈 프레임이면 잠시 대기하거나 기본 크기 사용
        if (panorama_frame.empty()) {
            // 예: 기본 640×480
            first_frame = cv::Mat(480, 640, CV_8UC3);
            width = 640;
            height = 480;
        }
        else {
            width = panorama_frame.cols;
            height = panorama_frame.rows;
        }
    }

    // 3) 동적으로 GstCaps 생성 및 appsrc 에 설정
    GstCaps *caps = gst_caps_new_simple(
        "video/x-raw",
          "format",   G_TYPE_STRING,   "BGR",
          "width",    G_TYPE_INT,      width,
          "height",   G_TYPE_INT,      height,
          "framerate",GST_TYPE_FRACTION, 30, 1,
        NULL);
    g_object_set(G_OBJECT(appsrc), "caps", caps, NULL);
    gst_caps_unref(caps);    
    
    // appsrc를 전달하고, sleep_second 인자로 예를 들어 1초를 전달

    Fps_t* fps = static_cast<Fps_t*>(user_data);
    if (!fps->is_high_quality)
        std::thread(loopPushFrame, appsrc, 1).detach();
    else
        std::thread(loopPushFrame, appsrc, -1).detach();

    gst_object_unref(appsrc);
    gst_object_unref(element);
}

// 메인 함수
int main (int argc, char **argv) {
    // GMainLoop *loop;
    // GstRTSPServer *server;
    // GstRTSPMountPoints *mounts;
    // GstRTSPMediaFactory *factory;
    // GOptionContext *optctx;
    // GError *error = NULL;

    // optctx = g_option_context_new("RTSP Server\n");
    // g_option_context_add_group(optctx, gst_init_get_option_group());
    // if(!g_option_context_parse(optctx, &argc, &argv, &error)) {
    //     g_printerr("Error parsing options: %s\n", error->message);
    //     return -1;
    // }
    // g_option_context_free(optctx);

    // loop = g_main_loop_new(NULL, FALSE);
    gst_init(&argc, &argv);
    GstRTSPServer* server = gst_rtsp_server_new();
    g_object_set(server, "service", RTSP_PORT, NULL);

    // 인증서 로드 및 TLS 등록
    GTlsCertificate* cert = g_tls_certificate_new_from_files(CERT_FILE, KEY_FILE, NULL);
    if (!cert) 
    {
        g_printerr("cannot load cert\n");
        return -1;
    }
    
    // RTSP 인증 객체 생성
    GstRTSPAuth* auth = gst_rtsp_auth_new();
    gst_rtsp_auth_set_tls_certificate(auth, cert);  // TLS 인증서 연결
    
    GstRTSPToken* token = gst_rtsp_token_new(GST_RTSP_TOKEN_MEDIA_FACTORY_ROLE, G_TYPE_STRING, "user", NULL);
    gst_rtsp_auth_set_default_token(auth, token);
    gst_rtsp_token_unref(token);    

    // 인증 없이 모든 클라이언트 허용
    gst_rtsp_server_set_auth(server, auth);
    
    gst_object_unref(cert);
    gst_object_unref(auth);  
    
    GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(server);
    GstRTSPMediaFactory* factoryHigh = gst_rtsp_media_factory_new();
    GstRTSPMediaFactory* factoryLow = gst_rtsp_media_factory_new();

    gst_rtsp_media_factory_add_role(factoryHigh, "user",
        GST_RTSP_PERM_MEDIA_FACTORY_ACCESS, G_TYPE_BOOLEAN, TRUE,
        GST_RTSP_PERM_MEDIA_FACTORY_CONSTRUCT, G_TYPE_BOOLEAN, TRUE,
        NULL);

    gst_rtsp_media_factory_add_role(factoryLow, "user",
        GST_RTSP_PERM_MEDIA_FACTORY_ACCESS, G_TYPE_BOOLEAN, TRUE,
        GST_RTSP_PERM_MEDIA_FACTORY_CONSTRUCT, G_TYPE_BOOLEAN, TRUE,
        NULL);
        
    //interleaved TCP 전송 강제
    gst_rtsp_media_factory_set_protocols(factoryHigh, GST_RTSP_LOWER_TRANS_TCP);
    gst_rtsp_media_factory_set_protocols(factoryLow, GST_RTSP_LOWER_TRANS_TCP);

    // gst_rtsp_media_factory_set_launch(factory,
    //     "( appsrc name=mysrc "
    //     "  is-live=true "
    //     "  block=true "
    //     "  stream-type=stream "
    //     "  format=GST_FORMAT_TIME "
    //     "  caps=video/x-raw,format=BGR,framerate=30/1 "
    //     " ! queue "
    //     " ! videoconvert "
    //     " ! video/x-raw,format=I420,width=1920,height=480,framerate=30/1 "
    //     " ! x264enc tune=zerolatency bitrate=512 speed-preset=ultrafast key-int-max=30 "
    //     " ! h264parse "
    //     " ! rtph264pay name=pay0 pt=96 "
    //     ")"
    // );

    // gst_rtsp_media_factory_set_launch(factory,
    //     "( appsrc name=mysrc is-live=true block=true format=TIME "
    //     "caps=video/x-raw,format=BGR,framerate=30/1 "
    //     "! videoconvert ! video/x-raw,format=I420 "
    //     "! x264enc tune=zerolatency bitrate=512 speed-preset=ultrafast "
    //     "! rtph264pay name=pay0 pt=96 )"
    // );
    
    gst_rtsp_media_factory_set_launch(factoryHigh,
        "( appsrc name=mysrc is-live=true block=true format=TIME "
        "caps=video/x-raw,format=BGR,framerate=30/1 "
        "! videoconvert ! video/x-raw,format=I420 "
        "! x264enc tune=zerolatency bitrate=1600 speed-preset=superfast "
        "! rtph264pay name=pay0 pt=96 )"
    );

    gst_rtsp_media_factory_set_launch(factoryLow,
        "( appsrc name=mysrc is-live=true block=true format=TIME "
        "caps=video/x-raw,format=BGR,framerate=30/1 "
        "! videoconvert ! video/x-raw,format=I420 "
        "! x264enc tune=zerolatency bitrate=1600 speed-preset=superfast "
        "! rtph264pay name=pay0 pt=96 )"
    );

    gst_rtsp_mount_points_add_factory(mounts, "/test", factoryHigh);
    gst_rtsp_mount_points_add_factory(mounts, "/low", factoryLow);

    g_object_unref(mounts);


    Fps_t* high_fps = g_new0(Fps_t, 1);
    Fps_t* low_fps = g_new0(Fps_t, 1);

    high_fps->is_high_quality = 1;
    low_fps->is_high_quality = 0;

    g_signal_connect(factoryHigh, "media-configure", G_CALLBACK(onMediaConfigure), high_fps);
    g_signal_connect(factoryLow, "media-configure", G_CALLBACK(onMediaConfigure), low_fps);

    gst_rtsp_server_attach(server, NULL);

    // 🎥 RTSP 프레임 수집 쓰레드
    std::thread(cam::captureThread).detach();

    // 📡 메타데이터 TCP 송신 쓰레드
    std::thread(tcp::metadataServerThread).detach();

    g_print("RTSPS server listening (port %s)...\n", RTSP_PORT);
    GMainLoop* loop = g_main_loop_new(NULL, FALSE);
    g_main_loop_run(loop);
    g_main_loop_unref(loop);
    running = false;

    return 0;
}
