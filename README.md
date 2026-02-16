# MedSAM Image Segmentation and Color Analysis

This project uses MedSAM (Segment Anything in Medical Images) for image segmentation and performs color analysis on the segmented regions.

## Prerequisites

- Python 3.10 or higher
- conda (Anaconda or Miniconda)
- Git

## Installation Instructions

### 1. Create and Activate Virtual Environment

```bash
conda create -n medsam python=3.10 -y
conda activate medsam
```

### 2. Install PyTorch

Install PyTorch 2.0 or higher. Visit [PyTorch's official website](https://pytorch.org/get-started/locally/) for the appropriate command for your system.

For Windows with CUDA:
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

For CPU only:
```bash
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

### 3. Install MedSAM

Navigate to the MedSAM folder and install:
```bash
cd MedSAM
pip install -e .
cd ..
```

This will install all required dependencies including:
- matplotlib
- scikit-image
- SimpleITK
- nibabel
- tqdm
- scipy
- opencv-python
- monai

### 4. Download Model Checkpoint

Download the MedSAM model checkpoint from [Google Drive](https://drive.google.com/drive/folders/1ETWmi4AiniJeWOt6HAsYgTjYv_fkgzoN?usp=drive_link) and place it in:
```
work_dir/MedSAM/medsam_vit_b.pth
```

The checkpoint file should be named `medsam_vit_b.pth`.

## Usage

### Running the Color Analysis Script

The `imaging.py` script performs image segmentation using MedSAM and calculates color properties (RGB, Intensity, Saturation, and Hue).

```bash
python imaging.py
```

By default, the script processes `sample_green.png` with a predefined bounding box. To modify:

1. Edit the `image_name` variable in `imaging.py`
2. Adjust the `box` variable to define the region of interest `[x1, y1, x2, y2]`

### Output

The script will:
1. Create a segmented image (saved as `seg_<image_name>`)
2. Display average RGB values
3. Calculate and display:
   - **Intensity (I)**: Average brightness
   - **Saturation (S)**: Color purity
   - **Hue (H)**: True color (in degrees and radians)

### Example Output

```
Average RGB values: R=45.23, G=123.45, B=67.89
Intensity (I): 78.86
Saturation (S): 0.6342
Hue (H): 125.43 degrees (2.1887 radians)
```

## Project Structure

```
.
├── imaging.py              # Main color analysis script
├── MedSAM/                 # MedSAM repository
│   ├── MedSAM_Inference.py
│   └── work_dir/
│       └── MedSAM/
│           └── medsam_vit_b.pth
├── sample_*.png            # Sample input images
└── seg_sample_*.png        # Segmented output images
```

## Troubleshooting

### Import Errors
If you encounter import errors, ensure you're in the correct conda environment:
```bash
conda activate medsam
```

### Missing Dependencies
Install any missing packages:
```bash
pip install <package-name>
```

### CUDA Out of Memory
If using GPU and encountering memory errors, consider using CPU mode or reducing image size.

## References

- [MedSAM Official Repository](https://github.com/bowang-lab/MedSAM)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)

