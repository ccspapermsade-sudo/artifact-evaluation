# artifact_evaluation
# System Requirements

The artifact was tested on Ubuntu Linux with an NVIDIA GPU.

Recommended environment:
- Ubuntu 20.04 or 22.04
- Python 3.8+
- NVIDIA GPU with CUDA support
- CUDA 11.x or 12.x
- PyTorch with CUDA enabled
- cuDNN compatible with the installed PyTorch/CUDA version

## Running Steps

This section summarizes the main steps used to reproduce the latency measurement.


### 1. Prepare nighttime benign and attacked data

Separate the nighttime data into six camera-view folders for both benign and attacked settings:

night_benign/
├── front/
├── front_left/
├── front_right/
├── back/
├── back_left/
└── back_right/

night_attack/
├── front/
├── front_left/
├── front_right/
├── back/
├── back_left/
└── back_right/

### 2. Overlay attack patterns

Overlay the generated attack pattern on the images in the night_attack/ directory. The benign nighttime images remain unchanged.

### 3. Run YOLOv5 + SORT on nighttime benign and attacked data

Run the YOLOv5 + SORT pipeline on both night_benign and night_attack:
Store the logs for the benign nighttime run and the attacked nighttime run separately.


