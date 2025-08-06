#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <signal.h>
#include <stdint.h>

#include <alsa/asoundlib.h> //need -lasound for compile

#include <kissfft/kiss_fftr.h> //need -lkissfft-float
#include <math.h> //need -lm


namespace voice
{
    inline constexpr const char*  SPI_DEV         = "/dev/jstdev";
    inline constexpr int  SPI_SPEED       = 10000000;

    inline constexpr int   NUM_SAMPLES     = 1024;
    inline constexpr int   NUM_CHANNELS    = 3;

    inline constexpr int   TOTAL_SAMPLES   = (NUM_SAMPLES * NUM_CHANNELS);

    inline constexpr int   TOTAL_BYTES     = (TOTAL_SAMPLES * 2);

    inline constexpr float  FS  = 24000.0f;
    inline constexpr int    N   = NUM_SAMPLES;
    inline constexpr float  MIC_DIST  = 0.10f;
    inline constexpr float  PI  = 3.14159265f;
    inline constexpr float  SPEED_OF_SOUND = 343.0f;

    inline constexpr float  VOICE_LOW = 300.0f;
    inline constexpr float  VOICE_HIGH = 3400.0f;

    void extract_3channels(const uint8_t *rx_buf, float* ch0, float* ch1, float* ch2, int samples);
    void apply_window(float *signal, int n);
    int vad_detect(float *x, int n, float fs);
    float gcc_phat(float *x, float *y, int n, float fs);
    int estimate_angle_custom(float t_ab, float t_bc, float t_ac);
}
