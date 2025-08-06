#pragma once

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <signal.h>
#include <stdint.h>

#include <kissfft/kiss_fftr.h> //need -lkissfft-float for compile
#include <math.h> //need -lm for compile

namespace voice
{
    inline constexpr const char* SPI_DEV =       "/dev/jstdev";
    inline constexpr int SPI_SPEED =       10000000;
    inline constexpr int NUM_SAMPLES =     1024;
    inline constexpr int NUM_CHANNELS =    3;

    inline constexpr int TOTAL_SAMPLES   = (NUM_SAMPLES * NUM_CHANNELS);

    inline constexpr int TOTAL_BYTES     = (TOTAL_SAMPLES * 2);

    inline constexpr float FS = 24000.0f;
    inline constexpr float MIC_DIST = 0.10f;
    inline constexpr float PI = M_PI;
    inline constexpr float SPEED_OF_SOUND = 343.0f;

    inline constexpr float VOICE_LOW = 300.0f;
    inline constexpr float VOICE_HIGH = 3400.0f;

    inline constexpr int FILTER_NUM = 3;

    int median_filter(int* arr, int n);
    int get_sound_direction(uint8_t *rx_buf, float* ch1, float* ch2, float* ch3, int num, int fs);
}
