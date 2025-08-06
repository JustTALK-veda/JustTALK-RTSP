#pragma once

namespace cam
{
    extern int NUM_CAMERAS;
    extern int cam_W, cam_H;


    int captureThread(double overlap_threshold = 0.3);
    int getUndistortionMap_hemi(cv::Mat& transform_map_x, cv::Mat& transform_map_y, int cam_W, int cam_H);
}
