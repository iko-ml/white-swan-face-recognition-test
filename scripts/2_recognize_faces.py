#!/usr/bin/env python3

import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import cv2
import pickle
import numpy as np
import tensorflow as tf
import yaml
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from deepface import DeepFace

try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU detected: {len(gpus)} device(s) available")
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
    config.setdefault('recognition', {})
    config['recognition'].setdefault('optimization', {})
    return config


def apply_temporal_smoothing(identifications, smoothing_frames, frame_skip, similarity_threshold, bbox_overlap_threshold, vote_threshold_multiplier):
    if smoothing_frames <= 0:
        return identifications
    frame_nums = sorted(identifications.keys())
    smoothed = {}
    for frame_num in frame_nums:
        frame_results = []
        for result in identifications[frame_num]:
            bbox = result['bbox']
            current_label = result['label']
            current_sim = result['similarity']
            
            votes = {}
            vote_counts = {}
            
            for lookback in range(smoothing_frames + 1):
                check_frame = frame_num - (lookback * frame_skip)
                if check_frame < 0:
                    continue
                nearest_frame = None
                min_diff = float('inf')
                for fn in frame_nums:
                    if fn <= check_frame:
                        diff = check_frame - fn
                        if diff < min_diff:
                            min_diff = diff
                            nearest_frame = fn
                
                if nearest_frame is None or nearest_frame not in identifications:
                    continue
                
                weight = 1.0 / (lookback + 1)
                
                for nearby_result in identifications[nearest_frame]:
                    nearby_bbox = nearby_result['bbox']
                    bbox_overlap = calculate_bbox_overlap(bbox, nearby_bbox)
                    if bbox_overlap > bbox_overlap_threshold:
                        label = nearby_result['label']
                        similarity = nearby_result['similarity']
                        
                        if label:
                            if label not in votes:
                                votes[label] = 0.0
                                vote_counts[label] = 0.0
                            votes[label] += similarity * weight * bbox_overlap
                            vote_counts[label] += weight * bbox_overlap
            
            if votes and current_label:
                if current_label not in votes:
                    votes[current_label] = 0.0
                    vote_counts[current_label] = 0.0
                votes[current_label] += current_sim * 2.0
                vote_counts[current_label] += 2.0
                
                avg_similarities = {label: votes[label] / vote_counts[label] if vote_counts[label] > 0 else 0 
                                   for label in votes.keys()}
                
                best_label = max(avg_similarities.items(), key=lambda x: x[1])[0]
                smoothed_sim = avg_similarities[best_label]
                
                if smoothed_sim >= similarity_threshold and votes[best_label] > current_sim * vote_threshold_multiplier:
                    smoothed_label = best_label
                else:
                    smoothed_label = current_label if current_sim >= similarity_threshold else None
                    smoothed_sim = current_sim
            elif current_label and current_sim >= similarity_threshold:
                smoothed_label = current_label
                smoothed_sim = current_sim
            else:
                smoothed_label = None
                smoothed_sim = current_sim
            
            frame_results.append({
                'bbox': bbox,
                'label': smoothed_label,
                'similarity': smoothed_sim
            })
        
        smoothed[frame_num] = frame_results
    
    return smoothed


def calculate_bbox_overlap(bbox1, bbox2):
    """Calculate overlap ratio between two bounding boxes."""
    x1, y1, w1, h1 = bbox1['x'], bbox1['y'], bbox1['w'], bbox1['h']
    x2, y2, w2, h2 = bbox2['x'], bbox2['y'], bbox2['w'], bbox2['h']
    
    left = max(x1, x2)
    right = min(x1 + w1, x2 + w2)
    top = max(y1, y2)
    bottom = min(y1 + h1, y2 + h2)
    
    if right <= left or bottom <= top:
        return 0.0
    
    intersection = (right - left) * (bottom - top)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def ensure_model_loaded():
    print("Loading Facenet512 model...")
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)
    try:
        DeepFace.represent(img_path=dummy, model_name='Facenet512', detector_backend='skip', enforce_detection=False)
        DeepFace.represent(img_path=[dummy] * 4, model_name='Facenet512', detector_backend='skip', enforce_detection=False)
    except:
        pass
    print("✓ Facenet512 loaded and warmed up")


def create_embedding(face_image, align=False):
    with tf.device('/CPU:0'):
        try:
            result = DeepFace.represent(
                img_path=face_image,
                model_name='Facenet512',
                detector_backend='skip',
                enforce_detection=False,
                align=align
            )
            
            if isinstance(result, list) and len(result) > 0:
                return np.array(result[0]['embedding'])
            else:
                return np.array(result['embedding'])
        
        except Exception as e:
            raise ValueError(f"Failed to create embedding: {e}")


def create_embeddings_batch(face_images, align=False):
    if not face_images:
        return []
    
    try:
        with tf.device('/CPU:0'):
            results = DeepFace.represent(
                img_path=face_images,
                model_name='Facenet512',
                detector_backend='skip',
                enforce_detection=False,
                align=align
            )
            
            embeddings = []
            if not isinstance(results, list):
                results = [results]
            
            for result in results:
                if isinstance(result, list) and len(result) > 0:
                    for r in result:
                        embeddings.append(np.array(r['embedding'] if isinstance(r, dict) and 'embedding' in r else r))
                elif isinstance(result, dict) and 'embedding' in result:
                    embeddings.append(np.array(result['embedding']))
                else:
                    embeddings.append(np.array(result))
            
            return embeddings
    
    except Exception as e:
        return [create_embedding(img, align=align) if img is not None else None for img in face_images]


def cosine_similarity_batch(query_embedding, known_embeddings_matrix):
    query = np.array(query_embedding).flatten()
    known = np.array(known_embeddings_matrix)
    
    query_norm = np.linalg.norm(query)
    if query_norm == 0:
        return np.zeros(known.shape[0])
    query_normalized = query / query_norm
    
    known_norms = np.linalg.norm(known, axis=1, keepdims=True)
    known_norms[known_norms == 0] = 1
    known_normalized = known / known_norms
    
    similarities = np.dot(known_normalized, query_normalized)
    
    similarities = np.clip(similarities, -1.0, 1.0)
    
    return similarities


def load_embeddings():
    config = load_config()
    embeddings_path = config['paths']['embeddings']
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    with open(embeddings_path, 'rb') as f:
        return pickle.load(f)
    

def draw_bounding_box(frame, face_box, label=None, similarity=None):
    x, y, w, h = face_box['x'], face_box['y'], face_box['w'], face_box['h']
    color = (0, 255, 0) if label else (0, 165, 255)
    
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    if label:
        label_text = f"{label} ({similarity:.2f})" if similarity else label
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), color, -1)
        cv2.putText(frame, label_text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def annotate_video_with_recognition(video_path, detections_dir=None):
    config = load_config()
    similarity_threshold = config['recognition']['similarity_threshold']
    process_every_n_frames = config['recognition']['process_every_n_frames']
    
    opt = config['recognition']['optimization']
    batch_size = opt['batch_size']
    temporal_smoothing = opt['temporal_smoothing_frames']
    align_faces = opt['align_faces']
    detections_dir = detections_dir or config['paths']['detected_faces']
    detections_path = Path(detections_dir)
    metadata_path = detections_path / 'metadata.pkl'
    
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found. Run pass 1 first.")
    
    print("\n📂 Loading detection metadata...")
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    print("\n🧠 Loading embeddings...")
    known_embeddings = load_embeddings()
    print(f"✓ Loaded {len(known_embeddings)} characters")
    
    device = "GPU" if gpus else "CPU"
    print(f"\n🔧 Loading recognition model ({device})...")
    ensure_model_loaded()
    
    print("\n🎯 Identifying faces...")
    print(f"   Batch size: {batch_size}, Alignment: {align_faces}, Temporal smoothing: {temporal_smoothing} frames")
    
    known_names = list(known_embeddings.keys())
    known_embeddings_matrix = np.array([known_embeddings[name] for name in known_names])
    
    face_paths = []
    face_to_frame_map = {}
    
    for frame_num, frame_faces in metadata['detections'].items():
        for face_info in frame_faces:
            face_path = face_info['path']
            if not face_path.startswith('data/'):
                face_path = str(Path(config['paths']['detected_faces']) / face_path)
            face_paths.append(face_path)
            face_to_frame_map[len(face_paths) - 1] = (frame_num, face_info)
    
    print(f"   Processing {len(face_paths)} faces in batches of {batch_size}...")
    
    def load_face_batch(paths):
        with ThreadPoolExecutor(max_workers=8) as executor:
            images = list(executor.map(lambda p: cv2.imread(p), paths))
        return [img for img in images if img is not None and img.size > 0]
    
    all_identifications = {}
    total_identified = 0
    
    for batch_start in tqdm(range(0, len(face_paths), batch_size), desc="Recognizing"):
        batch_end = min(batch_start + batch_size, len(face_paths))
        batch_paths = face_paths[batch_start:batch_end]
        batch_faces = load_face_batch(batch_paths)
        
        try:
            batch_embeddings = create_embeddings_batch(batch_faces, align=align_faces)
        except:
            batch_embeddings = [create_embedding(img, align=align_faces) for img in batch_faces]
        
        for i, embedding in enumerate(batch_embeddings):
            if embedding is None or i >= len(batch_faces):
                continue
            
            face_idx = batch_start + i
            if face_idx >= len(face_paths):
                continue
            frame_num, face_info = face_to_frame_map[face_idx]
            
            similarities = cosine_similarity_batch(embedding, known_embeddings_matrix)
            best_idx = np.argmax(similarities)
            best_similarity = float(similarities[best_idx])
            best_match = known_names[best_idx] if best_similarity >= similarity_threshold else None
            
            if best_match:
                total_identified += 1
            if frame_num not in all_identifications:
                all_identifications[frame_num] = []
            all_identifications[frame_num].append({'bbox': face_info['bbox'], 'label': best_match, 'similarity': best_similarity})
    
    if temporal_smoothing > 0:
        bbox_overlap_threshold = opt.get('bbox_overlap_threshold', 0.3)
        vote_threshold_multiplier = opt.get('vote_threshold_multiplier', 0.6)
        identifications = apply_temporal_smoothing(all_identifications, temporal_smoothing, process_every_n_frames, similarity_threshold, bbox_overlap_threshold, vote_threshold_multiplier)
        print(f"\n🔄 Applying temporal smoothing ({temporal_smoothing} frames)...")
    else:
        identifications = all_identifications
    
    total_faces = len([f for faces in metadata['detections'].values() for f in faces])
    print(f"\n✓ Identified {total_identified}/{total_faces} faces ({total_identified/total_faces*100:.1f}%)")
    
    print("\n🎬 Creating annotated video...")
    cap = cv2.VideoCapture(video_path)
    
    video_info = metadata['video_info']
    output_dir = config['paths']['output']
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = f"{output_dir}/{Path(video_path).stem}_annotated.mp4"
    
    for codec in ['mp4v', 'XVID', 'MJPG']:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(output_path, fourcc, video_info['fps'], (video_info['width'], video_info['height']))
        if out.isOpened():
            break
        out.release() if out else None
    if not out or not out.isOpened():
        raise RuntimeError("Failed to initialize video writer")
    
    frame_num = 0
    cache = {}
    
    with tqdm(total=video_info['total_frames'], desc="Annotating", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_num in identifications:
                cache = identifications[frame_num]
            elif frame_num % process_every_n_frames == 0:
                nearest = (frame_num // process_every_n_frames) * process_every_n_frames
                cache = identifications.get(nearest, [])
            
            for result in cache:
                draw_bounding_box(frame, result['bbox'], result['label'], result['similarity'])
            
            out.write(frame)
            frame_num += 1
            pbar.update(1)
    
    cap.release()
    out.release()
    print(f"\n✅ Complete! Output: {output_path}")


def main():
    print("="*60)
    device = "GPU" if gpus else "CPU"
    print(f"Pass 2: Face Recognition ({device})")
    print("="*60)
    
    config = load_config()
    video_path = sys.argv[1] if len(sys.argv) > 1 else config['paths']['default_video']
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return 1
    
    try:
        annotate_video_with_recognition(video_path)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
