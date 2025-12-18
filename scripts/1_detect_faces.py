#!/usr/bin/env python3

import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import cv2
import pickle
import traceback
import yaml
from pathlib import Path
from tqdm import tqdm
from deepface import DeepFace

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
except:
    gpus = []


def load_config():
    project_root = Path(__file__).parent.parent
    config_file = project_root / 'config.yaml'
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    config.setdefault('paths', {})
    config.setdefault('detection', {})
    config['paths'].setdefault('detected_faces', 'data/cache/detected_faces')
    config['paths'].setdefault('default_video', 'data/input/nimbus.mp4')
    return config


def detect_faces(frame, confidence_threshold):
    try:
        face_objs = DeepFace.extract_faces(
            img_path=frame,
            detector_backend='retinaface',
            enforce_detection=False,
            align=False
        )
        
        faces = []
        if not isinstance(face_objs, list):
            face_objs = [face_objs]
        
        for face_obj in face_objs:
            if face_obj.get('confidence', 0) > confidence_threshold:
                facial_area = face_obj.get('facial_area', {})
                faces.append({
                    'x': facial_area.get('x', 0),
                    'y': facial_area.get('y', 0),
                    'w': facial_area.get('w', 0),
                    'h': facial_area.get('h', 0),
                    'confidence': face_obj.get('confidence', 0)
                })
        
        return faces
    
    except Exception:
        return []


def extract_faces_from_video(video_path, output_dir=None):
    config = load_config()
    process_every_n_frames = config['detection']['process_every_n_frames']
    confidence_threshold = config['detection']['confidence_threshold']
    output_dir = output_dir or config['paths']['detected_faces']
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📹 Loading video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps:.2f} fps, {total_frames} frames")
    device = "GPU" if gpus else "CPU"
    print(f"\n🔍 Detecting faces ({device})...")
    
    metadata = {
        'video_info': {'fps': fps, 'width': width, 'height': height, 'total_frames': total_frames},
        'detections': {}
    }
    
    frame_num = 0
    face_id = 0
    total_faces = 0
    
    with tqdm(total=total_frames, desc="Detecting", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_num % process_every_n_frames == 0:
                faces = detect_faces(frame, confidence_threshold=confidence_threshold)
                frame_faces = []
                for face_box in faces:
                    x, y, w, h = face_box['x'], face_box['y'], face_box['w'], face_box['h']
                    face_path = output_path / f"face_{face_id:06d}.jpg"
                    cv2.imwrite(str(face_path), frame[y:y+h, x:x+w], [cv2.IMWRITE_JPEG_QUALITY, 85])
                    frame_faces.append({'face_id': face_id, 'bbox': face_box, 'path': str(face_path)})
                    face_id += 1
                    total_faces += 1
                if frame_faces:
                    metadata['detections'][frame_num] = frame_faces
            
            frame_num += 1
            pbar.update(1)
            pbar.set_postfix({'faces': total_faces})
    
    cap.release()
    
    metadata_path = output_path / 'metadata.pkl'
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\n✅ Detection complete! Total faces: {total_faces}")
    return metadata


def main():
    print("="*60)
    device = "GPU" if gpus else "CPU"
    print(f"Pass 1: Face Detection ({device})")
    print("="*60)
    
    config = load_config()
    video_path = sys.argv[1] if len(sys.argv) > 1 else config['paths']['default_video']
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return 1
    
    try:
        extract_faces_from_video(video_path)
        print("\n✅ Ready for Pass 2 (Recognition)")
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
