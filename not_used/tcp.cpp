#include <iostream>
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
#include "voice.h"
#include "cam.h"

#define TCP_PORT 12345
#define CERT_FILE "tcp_server.crt"
#define KEY_FILE "tcp_server.key"

extern std::atomic<bool> running;
extern std::mutex panorama_mutex;
extern cv::Mat panorama_frame;

extern std::vector<cv::Mat> frames;
extern std::mutex frames_mutex;
extern std::vector<cv::Mat> undistorted_frames;
extern std::mutex undistorted_frames_mutex;

namespace tcp
{
    // ⭐️ 메타데이터 TCP 서버 스레드
    void metadataServerThread() 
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
            perror("socket creation failed");
            return;
        }

        int opt = 1;
        // TIME_WAIT 중인 주소/포트라도 bind 허용
        if (setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) 
            perror("setsockopt SO_REUSEADDR");

        sockaddr_in address;
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = INADDR_ANY;
        address.sin_port = htons(TCP_PORT);

        if (bind(server_fd, (struct sockaddr *)&address, sizeof(address)) < 0) 
        {
            perror("bind failed");
            return;
        }

        listen(server_fd, SOMAXCONN);
        printf("metadata TCP server listening (port %d)...\n", TCP_PORT);

        std::vector<SSL*> clients;
        std::mutex clients_mutex;
        std::thread([&]() 
        {
            while(running.load())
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
                    printf("new TLS client\n");
                } else {
                    SSL_free(ssl);
                    close(client_fd);
                }
            }
        }).detach();

        nlohmann::json j;
        std::vector<int> rect_data; // [x1,y1,w1,h1, x2,y2,w2,h2] 
        std::vector<int> filtered_rect_data;
        int angle = 0;

        // #ifdef DEBUG
        //     std::ifstream ifs("../config/example_meta_data");
        //     if (!ifs) {
        //         perror("Failed to open config/example_meta_data");
        //         return;
        //     }
        //     float value;
        //     while (ifs >> value) {
        //         rect_data.push_back(value);
        //     }
        //     ifs.close();
        // #endif

        ncnn::Net yolo11;
        float prob_threshold = 0.25f;
        float nms_threshold = 0.45f;
        detect::load_yolo11(yolo11, "../config/model/yolo11n/");
        
        // Human detection
        std::thread ([&]() {
            while(running.load())
            {
                cv::Mat undistortion_map1, undistortion_map2;
                if (cam::getUndistortionMap_hemi(undistortion_map1, undistortion_map2, cam::cam_W, cam::cam_H) < 0) 
                {
                    std::cerr << "failed to get undistortion map\n";
                    return;
                }
                
                std::vector<std::thread> threads;
                std::vector<std::vector<int>> detect_results(undistorted_frames.size());
                
                {
                    std::lock_guard<std::mutex> lock(undistorted_frames_mutex);
                    for (size_t i = 0; i < undistorted_frames.size(); ++i) 
                    {
                        if (frames[i].empty()) 
                        continue;
                        
                        cv::remap(frames[i], undistorted_frames[i], undistortion_map1, undistortion_map2, cv::INTER_LINEAR);
                    }
                }

                #ifdef DEBUG
                    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
                #endif
                {
                    std::lock_guard<std::mutex> lock(undistorted_frames_mutex);

                    for (size_t i = 0; i < undistorted_frames.size(); ++i) 
                    {
                        if (undistorted_frames[i].empty()) 
                        {
                            std::cerr << "Failed to undistort frame " << i << "\n";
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
                } // mutex는 여기서 해제

                // 3) 생성한 모든 스레드가 끝날 때까지 join
                for (auto &t : threads) {
                    if (t.joinable())
                        t.join();
                }
                // #ifdef DEBUG
                //     std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
                //     std::chrono::duration<double, std::milli> elapsed = end - start;
                //     std::cout << "Detection time: " << elapsed.count() << " ms" << std::endl;
                // #endif

                rect_data.clear();
                for (size_t i = 0; i < detect_results.size(); ++i) 
                {
                    for (size_t j = 0; j < detect_results[i].size(); j += 4) 
                    {
                        // x1, y1, w1, h1
                        int cx = detect_results[i][j];
                        int cy = detect_results[i][j+1];
                        int w  = detect_results[i][j+2];
                        int h  = detect_results[i][j+3];

                        cx += undistorted_frames[i].cols * i;
                        
                        rect_data.push_back(cx);
                        rect_data.push_back(cy);
                        rect_data.push_back(w);
                        rect_data.push_back(h);
                    }
                }

                // #ifdef DEBUG
                //     std::cout << "Detected objects: " << rect_data.size() / 4 << " objects" << std::endl;
                //     for (size_t i = 0; i < rect_data.size(); i += 4) 
                //     {
                //         std::cout << "(" << rect_data[i] << ", " << rect_data[i+1] << ", " 
                //                 << rect_data[i+2] << ", " << rect_data[i+3] << ") ";
                //     }
                //     std::cout << std::endl;
                // #endif

                filtered_rect_data = rect_data;
                detect::filterIdenticalObjects(filtered_rect_data, panorama_frame.cols / 3, 0.3);

                #ifdef DEBUG
                    std::cout << "Filtered objects: " << filtered_rect_data.size() / 4 << " objects" << std::endl;
                    for (size_t i = 0; i < filtered_rect_data.size(); i += 4) 
                    {
                        std::cout << "(" << filtered_rect_data[i] << ", " << filtered_rect_data[i+1] << ", " 
                                << filtered_rect_data[i+2] << ", " << filtered_rect_data[i+3] << ") ";
                    }
                    std::cout << std::endl;
                #endif
                
                if (filtered_rect_data.empty()) 
                {   
                    filtered_rect_data.clear();
                }


            }
        }).detach();
            
        std::thread ([&] () {
            int fd = open(voice::SPI_DEV, O_RDONLY);
            if (fd < 0) {
                perror("open");
                return;
            }
            /* Buffers */
            uint8_t rx_buf[voice::TOTAL_BYTES];

            float ch1_buf[voice::NUM_SAMPLES];
            float ch2_buf[voice::NUM_SAMPLES];
            float ch3_buf[voice::NUM_SAMPLES];

            while(running.load())
            {
                ssize_t len = read(fd, &rx_buf[0], voice::TOTAL_BYTES);  // reading end of DATA
                if (len < 0) {
                    perror("read");
                    break;
                }

                //Pre-Processing
                voice::extract_3channels(rx_buf, ch1_buf, ch2_buf, ch3_buf, voice::NUM_SAMPLES);

                voice::apply_window(ch1_buf, voice::NUM_SAMPLES);
                voice::apply_window(ch2_buf, voice::NUM_SAMPLES);
                voice::apply_window(ch3_buf, voice::NUM_SAMPLES);

                // GCC-PHAT 알고리즘 수행
                if(voice::vad_detect(ch1_buf, voice::NUM_SAMPLES, voice::FS)
                    && voice::vad_detect(ch2_buf, voice::NUM_SAMPLES, voice::FS)
                    && voice::vad_detect(ch3_buf, voice::NUM_SAMPLES, voice::FS))
                {
                    float t_12 = voice::gcc_phat((float*)ch1_buf, (float*)ch2_buf, voice::NUM_SAMPLES, voice::FS);
                    float t_23 = voice::gcc_phat((float*)ch2_buf, (float*)ch3_buf, voice::NUM_SAMPLES, voice::FS);
                    float t_13 = voice::gcc_phat((float*)ch1_buf, (float*)ch3_buf, voice::NUM_SAMPLES, voice::FS);

                    angle = voice::estimate_angle_custom(t_12, t_23, t_13);
                }
            }
        }).detach();
        
        // Main loop to send metadata
        while (running.load())
        {
            #ifdef DEBUG
                // Draw a rectangle(color: red) based on rectdata
                if(!rect_data.empty() && rect_data.size() >= 4) 
                {
                    for (size_t i = 0; i < rect_data.size(); i += 4) 
                    {
                        int cx = rect_data[i];
                        int cy = rect_data[i+1];
                        int w  = rect_data[i+2];
                        int h  = rect_data[i+3];
                        cv::Point tl(cx - w/2, cy - h/2);
                        cv::Point br(cx + w/2, cy + h/2);
                        cv::rectangle(panorama_frame, tl, br, cv::Scalar(0, 0, 255), 7);
                    }
                }
                // Draw a rectangle(color: blue) based on filtered_rect_data
                if(!filtered_rect_data.empty() && filtered_rect_data.size() >= 4) 
                {
                    for (size_t i = 0; i < filtered_rect_data.size(); i += 4) 
                    {
                        int cx = filtered_rect_data[i];
                        int cy = filtered_rect_data[i+1];
                        int w  = filtered_rect_data[i+2];
                        int h  = filtered_rect_data[i+3];
                        cv::Point tl(cx - w/2, cy - h/2);
                        cv::Point br(cx + w/2, cy + h/2);
                        cv::rectangle(panorama_frame, tl, br, cv::Scalar(255, 0, 0), 2);
                    }
                }

                int angle_to_px = angle * panorama_frame.cols / 360;
                cv::line(panorama_frame, cv::Point(angle_to_px, 0),
                        cv::Point(angle_to_px, panorama_frame.rows),
                        cv::Scalar(255, 255, 0), 2);
                cv::putText(panorama_frame, std::to_string(angle),
                            cv::Point(angle_to_px + 10, panorama_frame.rows - 10),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);


            #endif

            j.clear();
            j["parsing width"] = filtered_rect_data;
            j["angle"] = angle;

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
                    printf("TLS client disconnected\n");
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

        std::cout << "TLS context cleaned up" << std::endl;
    }
}


