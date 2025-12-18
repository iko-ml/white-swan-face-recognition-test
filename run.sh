#!/bin/bash

# Face Recognition Pipeline - Main orchestration script

set -e

# Load paths from config.yaml (with fallbacks matching config.yaml defaults)
EMBEDDINGS_PATH=$(python3 -c "import yaml; config = yaml.safe_load(open('config.yaml')); print(config['paths']['embeddings'])" 2>/dev/null || echo "data/models/embeddings.pkl")
DETECTED_FACES_DIR=$(python3 -c "import yaml; config = yaml.safe_load(open('config.yaml')); print(config['paths']['detected_faces'])" 2>/dev/null || echo "data/cache/detected_faces")
OUTPUT_DIR=$(python3 -c "import yaml; config = yaml.safe_load(open('config.yaml')); print(config['paths']['output'])" 2>/dev/null || echo "data/output")
TRAINING_DATA_DIR=$(python3 -c "import yaml; config = yaml.safe_load(open('config.yaml')); print(config['paths']['training_data'])" 2>/dev/null || echo "data/training-data")
DEFAULT_VIDEO=$(python3 -c "import yaml; config = yaml.safe_load(open('config.yaml')); print(config['paths']['default_video'])" 2>/dev/null || echo "data/input/nimbus.mp4")

# Header is now shown in menu

# Function to set CUDA library paths
setup_cuda_paths() {
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PIP_CUDA_RUNTIME="${PROJECT_ROOT}/venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib"
    PIP_CUDNN="${PROJECT_ROOT}/venv/lib/python3.11/site-packages/nvidia/cudnn/lib"
    
    if [ -d "$PIP_CUDA_RUNTIME" ] && [ -d "$PIP_CUDNN" ]; then
        export LD_LIBRARY_PATH="${PIP_CUDA_RUNTIME}:${PIP_CUDNN}:${LD_LIBRARY_PATH}"
    fi
}

# Function to setup venv and install requirements
setup_venv() {
    echo "Setting up virtual environment..."
    
    if [ -d "venv" ]; then
        echo "✓ Virtual environment already exists"
    else
        echo "Creating virtual environment..."
        PYTHON_CMD=""
        if command -v python3.11 &> /dev/null; then
            PYTHON_CMD="python3.11"
            echo "✓ Using Python 3.11"
        else
            echo "❌ Python 3.11 required"
            echo "   Found: $(python3 --version 2>/dev/null || echo 'not found')"
            echo ""
            echo "To install Python 3.11:"
            echo "  Arch Linux: yay -S python311  # or: paru -S python311"
            echo "  Ubuntu/Debian: sudo apt install python3.11 python3.11-venv"
            echo "  macOS: brew install python@3.11"
            exit 1
        fi
        
        $PYTHON_CMD -m venv venv
        source venv/bin/activate
        
        echo "Installing requirements..."
        pip install --upgrade pip > /dev/null 2>&1
        pip install -r requirements.txt
        echo "✅ Environment setup complete"
    fi
}

# Function to build embeddings
build_embeddings() {
    if [ ! -d "$TRAINING_DATA_DIR" ] || [ -z "$(ls -A "$TRAINING_DATA_DIR" 2>/dev/null)" ]; then
        echo "❌ No training data found in $TRAINING_DATA_DIR/"
        echo "   Training data should come pre-shipped with the codebase."
        return 1
    fi
    
    if [ -f "$EMBEDDINGS_PATH" ]; then
        echo "✓ Embeddings already exist: $EMBEDDINGS_PATH"
        echo "   (Skipping - delete to rebuild)"
        return 0
    fi
    
    echo "Building embeddings from training data..."
    setup_cuda_paths
    python scripts/3_build_embeddings.py
    if [ $? -ne 0 ]; then
        echo "❌ Failed to build embeddings"
        return 1
    fi
    echo "✅ Embeddings created: $EMBEDDINGS_PATH"
}

# Function to detect faces
detect_faces() {
    VIDEO="$1"
    if [ -z "$VIDEO" ]; then
        VIDEO="$DEFAULT_VIDEO"
    fi
    
    if [ ! -f "$VIDEO" ]; then
        echo "❌ Video not found: $VIDEO"
        echo "   Please provide video path or place at: $DEFAULT_VIDEO"
        return 1
    fi
    
    echo "Detecting faces in video: $VIDEO"
    setup_cuda_paths
    python scripts/1_detect_faces.py "$VIDEO"
    if [ $? -ne 0 ]; then
        echo "❌ Failed to detect faces"
        return 1
    fi
    echo "✅ Face detection complete: $DETECTED_FACES_DIR"
}

# Function to recognize faces
recognize_faces() {
    VIDEO="$1"
    if [ -z "$VIDEO" ]; then
        VIDEO="$DEFAULT_VIDEO"
    fi
    
    if [ ! -f "$VIDEO" ]; then
        echo "❌ Video not found: $VIDEO"
        echo "   Please provide video path or place at: $DEFAULT_VIDEO"
        return 1
    fi
    
    if [ ! -d "$DETECTED_FACES_DIR" ] || [ ! -f "$DETECTED_FACES_DIR/metadata.pkl" ]; then
        echo "❌ No detected faces found. Run detection first (Option 3)."
        return 1
    fi
    
    if [ ! -f "$EMBEDDINGS_PATH" ]; then
        echo "❌ No embeddings found. Run build embeddings first (Option 2)."
        return 1
    fi
    
    echo "Recognizing faces and annotating video: $VIDEO"
    setup_cuda_paths
    python scripts/2_recognize_faces.py "$VIDEO"
    if [ $? -ne 0 ]; then
        echo "❌ Failed to recognize faces"
        return 1
    fi
    
    VIDEO_NAME=$(basename "$VIDEO" .mp4)
    OUTPUT_VIDEO="$OUTPUT_DIR/${VIDEO_NAME}_annotated.mp4"
    echo "✅ Recognition complete: $OUTPUT_VIDEO"
}


# Main menu
show_menu() {
    echo "======================================================"
    echo "  Face Recognition Pipeline"
    echo "======================================================"
    echo ""
    echo "QUICK START:"
    echo "  1. Full pipeline (Recommended - does everything)"
    echo "     → Setup → Build embeddings → Detect → Recognize"
    echo ""
    echo "SETUP:"
    echo "  0. Setup environment (create venv + install requirements)"
    echo ""
    echo "INDIVIDUAL STEPS:"
    echo "  2. Build embeddings (from pre-shipped training data)"
    echo "  3. Detect faces (Pass 1: Extract faces from video)"
    echo "  4. Recognize faces (Pass 2: Identify and annotate video)"
    echo ""
    echo "  q. Quit"
    echo ""
    read -p "Enter choice: " choice
    echo ""
}

# Main loop
while true; do
    show_menu
    
    case "$choice" in
        0)
            setup_venv
            ;;
        1)
            echo "======================================================"
            echo "  Full Pipeline"
            echo "======================================================"
            echo ""
            
            # Step 0: Setup environment
            setup_venv
            source venv/bin/activate
            echo ""
            
            # Step 1: Build embeddings
            build_embeddings
            echo ""
            
            # Step 2: Detect faces
            detect_faces
            echo ""
            
            # Step 3: Recognize faces
            recognize_faces
            echo ""
            
            echo "======================================================"
            echo "  Pipeline Complete!"
            echo "======================================================"
            echo ""
            VIDEO_NAME=$(basename "$DEFAULT_VIDEO" .mp4)
            echo "✅ Check results:"
            echo "  - Annotated video: $OUTPUT_DIR/${VIDEO_NAME}_annotated.mp4"
            echo ""
            ;;
        2)
            source venv/bin/activate 2>/dev/null || { echo "❌ Virtual environment not found. Run option 0 first."; continue; }
            build_embeddings
            ;;
        3)
            source venv/bin/activate 2>/dev/null || { echo "❌ Virtual environment not found. Run option 0 first."; continue; }
            detect_faces
            ;;
        4)
            source venv/bin/activate 2>/dev/null || { echo "❌ Virtual environment not found. Run option 0 first."; continue; }
            recognize_faces
            ;;
        q|Q)
            echo "Goodbye!"
            exit 0
            ;;
        *)
            echo "Invalid choice. Please try again."
            ;;
    esac
    
    echo ""
    read -p "Press Enter to continue..."
    echo ""
done
