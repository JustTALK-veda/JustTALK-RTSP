#include <iostream>
#include <thread>
#include <mutex>
#include <vector>
#include <atomic>

#include <opencv2/opencv.hpp>
#include <gst/gst.h>
         
#include "cam.h"
// #include "panorama.h"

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

    // 프레임 수집 쓰레드
    int captureThread(double overlap_threshold) 
    {

        #ifndef USE_RPI_CAM
            std::vector<std::string> dev_files;
            dev_files = getUSBCamDevices();
            if (dev_files.empty()) 
            {
                std::cerr << "No USB cameras found.\n";
                return -1;
            }
            NUM_CAMERAS = dev_files.size();
            cv::VideoCapture cap[NUM_CAMERAS];

            for (size_t i = 0; i < NUM_CAMERAS; ++i) 
            {
                cap[i].open(dev_files[i], cv::CAP_V4L2);
                
                if (!cap[i].isOpened()) 
                {
                    std::cerr << "camera " << dev_files[i] << " cannot open\n";
                    exit(EXIT_FAILURE);
                }
                cap[i].set(cv::CAP_PROP_FRAME_WIDTH, 640);
                cap[i].set(cv::CAP_PROP_FRAME_HEIGHT, 480);
            }
            cam_W = static_cast<int>(cap[0].get(cv::CAP_PROP_FRAME_WIDTH));
            cam_H = static_cast<int>(cap[0].get(cv::CAP_PROP_FRAME_HEIGHT));

        #else
            std::string pipeline = "libcamerasrc camera-name=/base/soc/i2c0mux/i2c@1/imx219@10 \
            ! video/x-raw,width=640,height=480,framerate=10/1,format=RGBx ! videoconvert ! videoscale \
            ! appsink";
 	        cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
            if (!cap.isOpened()) 
            {
                std::cerr << "Raspberry Pi Camera cannot open\n";
                return -1;
            }
            NUM_CAMERAS = 3;
            cam_W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            cam_H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        #endif
        
        std::cout << "Number of cameras: " << NUM_CAMERAS << "\n";
        std::cout << "Camera resolution: " << cam_W << "x" << cam_H << "\n";

        cv::Mat undistortion_map1, undistortion_map2;
        // if (getUndistortionMap_fisheye(undistortion_map1, undistortion_map2, cam_W, cam_H) < 0) 
        if (getUndistortionMap_hemi(undistortion_map1, undistortion_map2, cam_W, cam_H) < 0) 
        {
            std::cerr << "failed to get undistortion map\n";
            return -1;
        }
        int undistorted_w = static_cast<int>(undistortion_map1.cols);
        int undistorted_h = static_cast<int>(undistortion_map1.rows);
        panorama_frame = cv::Mat(undistorted_h, 3 * undistorted_w, CV_8UC3);
        
        #ifdef DEBUG
            std::cout << "panorama_frame size: " << panorama_frame.size() << "\n";
        #endif

        // #ifdef DEBUG
        //     const int NUM_OVERLAP = 2;
        //     std::vector<std::pair<float, float>> roi;
            
        //     for (size_t i=0; i<NUM_OVERLAP; i++)
        //     {
        //         roi.push_back(std::make_pair((i+1)*undistorted_w - undistorted_w * overlap_threshold, (i+1)*undistorted_w));
        //         roi.push_back(std::make_pair((i+1)*undistorted_w, (i+1)*undistorted_w + undistorted_w * overlap_threshold));
        //     }
        // #endif
        
        frames.resize(NUM_CAMERAS);
        undistorted_frames.resize(NUM_CAMERAS);

        while (running.load()) 
        {
            #ifdef DEBUG
                std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            #endif

            #ifndef USE_RPI_CAM
                // spawn one thread per camera to grab frames in parallel
                std::vector<std::thread> workers;
                workers.reserve(NUM_CAMERAS);
                for (size_t i = 0; i < NUM_CAMERAS; ++i) {
                    workers.emplace_back([&, i]() {
                        cap[i] >> frames[i];
                    });
                }
                // wait for all captures to finish before proceeding
                for (auto &t : workers) {
                    if (t.joinable()) t.join();
                }

            #else
                cap >> frames[0];
                if (frames[0].empty()) 
                {
                    std::cerr << "Failed to capture frame from camera\n";
                    return -1;
                }
                else 
                {
                    // RPi 카메라는 하나의 스트림만 사용하므로 frames[0] 만 사용
                    for (size_t i = 1; i < NUM_CAMERAS; ++i) 
                    {
                        frames[i] = frames[0].clone();
                    }
                }
            #endif


            {
                std::lock_guard<std::mutex> lock(panorama_mutex);
                cv::hconcat(frames, panorama_frame);
            }
            
            // #ifdef DEBUG
            //     for (int i = 1; i < 3; ++i) {
            //         int x = i * panorama_frame.cols / 3;
            //         cv::line(panorama_frame,
            //                  cv::Point(x, 0),
            //                  cv::Point(x, panorama_frame.rows),
            //                  cv::Scalar(0, 255, 0), 2);
            //     }
                
            //     // Draw ROI rectangles
            //     for (size_t j = 0; j < roi.size(); j += 2)
            //     {
            //         {
            //             // 반투명 색상 채우기를 위한 블록
            //             cv::Rect fillRect(
            //                 static_cast<int>(roi[j].first), 
            //                 0, 
            //                 static_cast<int>(roi[j+1].second - roi[j].first), 
            //                 panorama_frame.rows
            //             );

            //             // 투명도 설정 (0.0 = 완전 투명, 1.0 = 완전 불투명)
            //             float alpha = 0.2f;

            //             // ROI 영역 참조
            //             cv::Mat roiArea = panorama_frame(fillRect);

            //             // 동일 크기의 컬러 매트릭스 생성
            //             cv::Mat colorMat(roiArea.size(), panorama_frame.type(), cv::Scalar(0, 255, 0));

            //             // 합성: colorMat * alpha + roiArea * (1 - alpha) → roiArea에 덮어쓰기
            //             cv::addWeighted(colorMat, alpha, roiArea, 1.0f - alpha, 0, roiArea);
            //         }
            //     }
            // #endif

            global_timestamp++;  // ⭐️ 메타데이터용 프레임 ID 증가
        }

        #ifndef USE_RPI_CAM
            for (size_t i = 0; i < NUM_CAMERAS; ++i) 
            {
                cap[i].release();
            }
        #else
            cap.release();
        #endif

        return 0;
    }
}
