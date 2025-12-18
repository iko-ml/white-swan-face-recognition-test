# Face Recognition Pipeline

GPU-accelerated face detection and recognition system for video processing.

**Sample Output:** Download the sample annotated video from Google Drive:
- https://drive.google.com/file/d/1Vy_YCG-P0n_wEKLhPlOLjJ5U8-PQ4ROz/view?usp=drive_link

**Video Files:** Large video files are not included in this repository. To run the pipeline:
- **Input video:** Download from Google Drive and place at `data/input/nimbus.mp4`
  - https://drive.google.com/file/d/1CM1IWUN59ZWml9MwgrvSHXz_9AirIiuU/view?usp=sharing

**Output Location:** Generated annotated videos are saved to `data/output/` directory.

## Quick Start

### Prerequisites

- **Python 3.11** (required)
  - Check: `python3.11 --version`
  - Install if needed:
    - **Arch Linux:** `yay -S python311` or `paru -S python311`
    - **Ubuntu/Debian:** `sudo apt install python3.11 python3.11-venv`
    - **macOS:** `brew install python@3.11`
- **Video file** (required)
  - Place at `data/input/nimbus.mp4`

### Run the Pipeline

```bash
chmod +x run.sh  # Make script executable (first time only)
./run.sh
```

Choose **Option 1: Full pipeline** - This will:
1. Set up environment (create venv + install requirements)
2. Build embeddings from pre-shipped training data
3. Detect faces in video
4. Recognize faces and create annotated video

### View Results

```bash
# Output video location
ls -lh data/output/nimbus_annotated.mp4
```

The annotated video will have:
- **Green boxes** = Identified characters (with name labels)
- **Orange boxes** = Unknown faces (no labels)

### Individual Steps (Optional)

```bash
./run.sh
# Option 0: Setup environment only
# Option 2: Build embeddings only
# Option 3: Detect faces only (Pass 1)
# Option 4: Recognize faces only (Pass 2)
```

## Codebase Structure

```
white-swan-data-technical-round/
│
├── run.sh                                    # Main entry point - interactive menu
├── config.yaml                               # Configuration (thresholds, paths, settings)
├── requirements.txt                          # Python dependencies
│
├── scripts/                                   # Main pipeline code
│   ├── 1_detect_faces.py                     # Pass 1: Face detection
│   ├── 2_recognize_faces.py                  # Pass 2: Face recognition & video annotation
│   └── 3_build_embeddings.py                 # Create embeddings from training images
│
└── data/                                     # All data files
    ├── input/                                 # Source videos (place your video here)
    │   └── nimbus.mp4                         # Default input video
    ├── output/                                # Annotated videos (results appear here)
    │   └── nimbus_annotated.mp4              # Generated output video
    ├── cache/                                 # Intermediate files (regenerable)
    │   └── detected_faces/                    # Face crops from Pass 1
    │       ├── face_000000.jpg
    │       ├── face_000001.jpg
    │       ├── ...
    │       └── metadata.pkl                   # Face locations per frame
    ├── models/                                # ML models and embeddings
    │   └── embeddings.pkl                     # Character embeddings (generated)
    └── training-data/                         # Pre-shipped labeled training faces
        ├── harry_potter/                      # Reference images (comes with codebase)
        ├── ron_weasley/
        ├── hermione_granger/
        ├── prof_mcgonagall/
        └── prof_severus_snape/
```

## Configuration

All settings are in `config.yaml`:

- **Detection:** `confidence_threshold`, `process_every_n_frames`
- **Recognition:** `similarity_threshold`, `process_every_n_frames`
- **Optimization:** `batch_size`, `temporal_smoothing_frames`, `align_faces`, etc.

Edit `config.yaml` to adjust behavior without modifying code.

## Troubleshooting

**Error: "Python 3.11 required"**
- Install Python 3.11 (see Prerequisites above)

**Error: "Video not found"**
- Place video at `data/input/nimbus.mp4`

**Error: "No embeddings.pkl found"**
- Run Option 1 (Full pipeline) - it builds embeddings automatically
- Or run Option 2 (Build embeddings) manually

**Low identification rate**
- Normal for first run
- Can improve by adjusting `similarity_threshold` in `config.yaml`

**GPU not detected**
- Pipeline works on CPU (slower but functional)
- Check `nvidia-smi` to verify GPU availability
- Ensure NVIDIA drivers are installed
