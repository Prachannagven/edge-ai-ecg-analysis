# ZedBoard reference ECG replay

This folder contains ten 10-second PTB-XL recordings in the exact input format
accepted by the host replay tool. There are five records in
`reference_arrythmia/` and five in `reference_good/`. The matching expected
outputs and file checksums are in [`samples_manifest.json`](samples_manifest.json).

## Before running

Copy the [tracked BOOT.BIN](../releases/zedboard/BOOT.BIN) with the QRS
startup fix to the root of a FAT32 SD card. Power-cycle the board in SD boot
mode and keep the USB-UART connection on J14.

Install host dependencies if needed:

```sh
training/.venv/bin/pip install -r rtl-implementation/cnn-inference/software/host/requirements.txt
```

Close any serial monitor. From the repository root, run one sample at a time;
replace `/dev/ttyACM0` if Linux assigned a different port:

```sh
training/.venv/bin/python \
  rtl-implementation/cnn-inference/software/host/replay.py \
  --port /dev/ttyACM0 \
  --input final_outputs/reference_arrythmia/reference_arrythmia_01_ecg00240.npy
```

For a `reference_good` sample, use its path instead, for example:

```sh
training/.venv/bin/python \
  rtl-implementation/cnn-inference/software/host/replay.py \
  --port /dev/ttyACM0 \
  --input final_outputs/reference_good/reference_good_01_ecg00009.npy
```

Each file is raw physical millivolts with shape `[5000, 2]`, column order
`Lead II, Lead I`, sampled at 500 Hz. The host streams it in real time for ten
seconds. Wait for the `INFERENCE RESULT` block.

## Reading the result

- **Arrhythmia screen** is the model's yes/no decision for its 12 trained
  rhythm labels. The printed model score and threshold are for this frozen
  model; the score is not a calibrated clinical probability.
- **Heart rate (QRS detector)** is the integer BPM estimated from Lead II. If
  the board says `unavailable`, it did not detect enough valid beats in that
  window; that is a failed reference run, not a zero BPM.
- **Condition scores** are listed by name (AFIB, AFLT, SVTAC, PSVT, SVARR,
  BIGU, TRIGU, STACH, SBRAD, SARRH, PAC, PVC). They are uncalibrated model
  scores, not probabilities or a diagnosis.

The expected yes/no decision for each recording and the QRS simulation BPM
are listed in `samples_manifest.json`. The FPGA QRS RTL was simulated on the
same preprocessed and quantized Lead-II samples for all ten cases. Its rates
were within 5 BPM of the WFDB XQRS reference for this curated set. To compare
against that reference, match the file name in the manifest. PTB-XL does not
provide beat-by-beat annotations for these records, so WFDB XQRS is an
algorithmic reference, not clinical ground truth.

The recordings are selected from PTB-XL fold 10 and were deliberately chosen
to give five positive model decisions on records carrying at least one target
arrhythmia code and five negative decisions on records carrying the NORM code
and none of the model's target codes. `reference_good` therefore means
“normal-code reference for this model,” not a claim that a person is healthy.
This curated smoke-test set does not estimate general model accuracy.

PTB-XL 1.0.3 is distributed under Creative Commons Attribution 4.0. Dataset
publication: Wagner et al., “PTB-XL, a large publicly available
electrocardiography dataset,” *Scientific Data* 7, 154 (2020),
https://doi.org/10.1038/s41597-020-0495-6.

This is a research prototype. Do not use its outputs for diagnosis, treatment,
or deciding whether someone should go to hospital.
