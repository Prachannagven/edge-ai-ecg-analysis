#ifndef ECG_PREPROCESS_H
#define ECG_PREPROCESS_H
#include <stdint.h>
/* raw is chronological [5000][II,I] in mV. Returns -1 for invalid/flat data. */
int ecg_preprocess(const double raw[5000][2], uint32_t packed[2500]);
#endif
