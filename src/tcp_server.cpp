#include <iostream>
#include <opencv2/opencv.hpp>
#include <unistd.h>
#include <thread>
#include <atomic>
#include <nlohmann/json.hpp>
#include <netinet/in.h>        
#include <sys/socket.h>        
#include <arpa/inet.h>         
#include <fstream>
#include <chrono>
#include <openssl/ssl.h>
#include <openssl/err.h>

#include "tcp.h"
#include "detect.h"

#define TCP_PORT 12345
#define CERT_FILE "tcp_server.crt"
#define KEY_FILE "tcp_server.key"

extern int angle;
extern std::vector<std::vector<int>> detect_results;
extern std::vector<int> detect_results_concat;

extern cv::Mat panorama_frame;
extern int undistorted_w;

std::vector<int> rect_data; // [x1,y1,w1,h1, x2,y2,w2,h2] 
std::vector<int> filtered_rect_data;

namespace tcp
{
    // ⭐️ 메타데이터 TCP 서버 스레드
    void metadataServerThread(double overlap_threshold)
    {
        SSL_library_init();
        SSL_load_error_strings();
        OpenSSL_add_all_algorithms();

        SSL_CTX* ctx = SSL_CTX_new(TLS_server_method());
        if (!ctx) 
        {
            ERR_print_errors_fp(stderr);
            exit(EXIT_FAILURE);
        }

        if (SSL_CTX_use_certificate_file(ctx, CERT_FILE, SSL_FILETYPE_PEM) <= 0 ||
            SSL_CTX_use_PrivateKey_file(ctx, KEY_FILE, SSL_FILETYPE_PEM) <= 0 ||
            !SSL_CTX_check_private_key(ctx)) 
        {
            ERR_print_errors_fp(stderr);
            exit(EXIT_FAILURE);
            return;
        }

        int server_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd < 0) 
        {
            perror("[metadataServerThread] socket creation failed");
            return;
        }

        int opt = 1;
        // TIME_WAIT 중인 주소/포트라도 bind 허용
        if (setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) 
            perror("[metadataServerThread] setsockopt SO_REUSEADDR");

        sockaddr_in address;
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = INADDR_ANY;
        address.sin_port = htons(TCP_PORT);

        if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) 
        {
            perror("[metadataServerThread] bind failed");
            return;
        }

        listen(server_fd, SOMAXCONN);
        printf("[metadataServerThread] metadata TCP server listening (port %d)...\n", TCP_PORT);

        std::vector<SSL*> clients;
        std::mutex clients_mutex;
        std::thread([&]() 
        {
            while(true)
            {
                sockaddr_in cli_addr; 
                socklen_t len=sizeof(cli_addr);
                int client_fd = accept(server_fd,(sockaddr*)&cli_addr,&len);
                if(client_fd < 0) continue;

                SSL *ssl = SSL_new(ctx);
                SSL_set_fd(ssl,client_fd);
                if(SSL_accept(ssl) > 0){
                    std::lock_guard lock(clients_mutex);
                    clients.push_back(ssl);
                    printf("[metadataServerThread] new TLS client\n");
                } else {
                    SSL_free(ssl);
                    close(client_fd);
                }
            }
        }).detach();

        // Main loop to send metadata
        nlohmann::json j;
        while (true)
        {
            rect_data.clear();
            for (size_t i = 0; i < detect_results.size(); ++i) 
            {
                for (size_t j = 0; j < detect_results[i].size(); j += 4) 
                // for (size_t j = 0; j < detect_results_concat.size(); j += 4) 
                {
                    // x1, y1, w1, h1
                    // int cx = detect_results[i][j];
                    int w  = detect_results[i][j+2];
                    int h  = detect_results[i][j+3];
                    int cx = detect_results[i][j];
                    int cy = detect_results[i][j+1];

                    cx += undistorted_w * i;
                    
                    rect_data.push_back(cx);
                    rect_data.push_back(cy);
                    rect_data.push_back(w);
                    rect_data.push_back(h);
                }
            }

            filtered_rect_data = rect_data;
            detect::filterIdenticalObjects(filtered_rect_data, panorama_frame.cols / 3, overlap_threshold);

            j.clear();
            j["parsing width"] = filtered_rect_data;
            j["parsing full width"] = rect_data;

            j["angle"] = angle;
            
            #ifdef DEBUG
                std::cout << "before filter: " << rect_data.size() / 4 << " objects\n";

                for (size_t idx = 0; idx < rect_data.size(); idx += 4)
                {
                    cv::Rect rect(rect_data[idx], rect_data[idx+1], rect_data[idx+2], rect_data[idx+3]);
                    cv::rectangle(panorama_frame, rect, cv::Scalar(0, 0, 255), 5);
                }
            #endif

            std::cout << "[metadataServerThread] after filter: " << filtered_rect_data.size() / 4 << " objects\n";
            
            #ifdef DEBUG
                // for (size_t i = 0; i < filtered_rect_data.size(); i += 4) 
                // {
                //     std::cout << "(" << filtered_rect_data[i] << ", " << filtered_rect_data[i+1] << ", " 
                //             << filtered_rect_data[i+2] << ", " << filtered_rect_data[i+3] << ") ";
                // }
                // std::cout << std::endl;

                for (size_t idx = 0; idx < filtered_rect_data.size(); idx += 4)
                {
                    cv::Rect rect(filtered_rect_data[idx], filtered_rect_data[idx+1], filtered_rect_data[idx+2], filtered_rect_data[idx+3]);
                    cv::rectangle(panorama_frame, rect, cv::Scalar(0, 255, 0), 2);
                }
            #endif

            std::cout << "[metadataServerThread] angle: " << angle << "\n";

            std::string metadata = j.dump();
            std::lock_guard lock(clients_mutex);
            for (auto it = clients.begin(); it != clients.end(); ) 
            {
                SSL *ssl = *it;
                int ret = SSL_write(ssl, metadata.c_str(), metadata.size());
                if (ret <= 0) 
                {
                    SSL_shutdown(ssl);
                    int fd = SSL_get_fd(ssl);
                    SSL_free(ssl);
                    close(fd);
                    it = clients.erase(it);
                    printf("[metadataServerThread] TLS client disconnected\n");
                } 
                else 
                    ++it;
                
            }
            // std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        
        for (SSL* ssl : clients) 
        {
            SSL_shutdown(ssl);
            SSL_free(ssl);
        }
        close(server_fd);
        SSL_CTX_free(ctx);
        EVP_cleanup();
        ERR_free_strings();

        std::cout << "[metadataServerThread] TLS context cleaned up" << std::endl;
    }
}


