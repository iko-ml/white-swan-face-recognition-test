#!/usr/bin/env python3

import os
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import sys
import cv2
import pickle
import numpy as np
import yaml
from pathlib import Path
from deepface import DeepFace


def ensure_model_loaded():
    print("Loading Facenet512 model...")
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)
    try:
        DeepFace.represent(
            img_path=dummy,
            model_name='Facenet512',
            detector_backend='skip',
            enforce_detection=False
        )
    except:
        pass
    print("✓ Facenet512 loaded")


def create_embedding(face_image, align=False):
    """Create 512-dimensional embedding for a face image."""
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


def create_embeddings_from_images(images_dir=None, align=False):
    images_path = Path(images_dir)
    
    if not images_path.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    
    ensure_model_loaded()
    
    embeddings = {}
    
    for character_dir in images_path.iterdir():
        if not character_dir.is_dir():
            continue
        
        character_name = character_dir.name.replace('_', ' ')
        print(f"Processing {character_name}...")
        
        character_embeddings = []
        
        for img_file in character_dir.glob('*'):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                try:
                    img = cv2.imread(str(img_file))
                    if img is not None:
                        embedding = create_embedding(img, align=align)
                        character_embeddings.append(embedding)
                        print(f"  ✓ {img_file.name}")
                except Exception as e:
                    print(f"  ✗ Failed on {img_file.name}: {e}")
        
        if character_embeddings:
            avg_embedding = np.mean(character_embeddings, axis=0)
            embeddings[character_name] = avg_embedding.tolist()
            print(f"  Created embedding from {len(character_embeddings)} images\n")
    
    return embeddings


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        project_root = Path(__file__).parent.parent
        config_file = project_root / 'config.yaml'
    else:
        config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    config.setdefault('paths', {})
    config.setdefault('recognition', {})
    config['recognition'].setdefault('optimization', {})
    config['paths'].setdefault('embeddings', 'data/models/embeddings.pkl')
    config['paths'].setdefault('training_data', 'data/training-data')
    return config


def save_embeddings(embeddings):
    config = load_config()
    output_path = config['paths']['embeddings']
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(embeddings, f)
    print(f"✓ Saved embeddings to {output_path}")


def main():
    print("="*60)
    print("Build Face Embeddings from Training Data")
    print("="*60)
    config = load_config()
    images_dir = sys.argv[1] if len(sys.argv) > 1 else config['paths']['training_data']
    align_faces = config['recognition']['optimization'].get('align_faces', False)
    
    try:
        embeddings = create_embeddings_from_images(images_dir or config['paths']['training_data'], align=align_faces)
        
        if not embeddings:
            print("❌ No embeddings created!")
            return 1
        
        print(f"\n✅ Created embeddings for {len(embeddings)} characters:")
        for name in embeddings.keys():
            print(f"   - {name}")
        
        save_embeddings(embeddings)
        print("\n✅ Ready to process video with character recognition!")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\nPlease create the data/training-data directory and add character images.")
        return 1
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
