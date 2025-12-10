#!/usr/bin/env python3

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple
import argparse
from tqdm import tqdm
import urllib.request

"""
# Default: detects person, dog, cat, bird, horse, etc.
python rank_yolo_focus.py groups.json

# Custom subjects only
python rank_yolo_focus.py groups.json --subjects dog cat

# Specify model directory
python rank_yolo_focus.py groups.json --model-dir ./my_yolo_models
"""


class YOLOSubjectFocusRanker:
    
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
        'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]
    
    SUBJECT_CLASSES = {'person', 'dog', 'cat', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'}
    
    def __init__(self, model_dir: str = 'yolo_models', subject_classes: List[str] = None):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        if subject_classes:
            self.subject_classes = set(subject_classes)
        else:
            self.subject_classes = self.SUBJECT_CLASSES
        
        self.net = self.load_yolo()
    
    def download_yolo_files(self):
        print("Downloading YOLO files (this may take a few minutes)...")
        
        files = {
            'yolov3.weights': 'https://pjreddie.com/media/files/yolov3.weights',
            'yolov3.cfg': 'https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg',
            'coco.names': 'https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names'
        }
        
        for filename, url in files.items():
            filepath = self.model_dir / filename
            if not filepath.exists():
                print(f"Downloading {filename}...")
                urllib.request.urlretrieve(url, filepath)
                print(f"✓ {filename}")
        
        print("✓ All YOLO files downloaded")
    
    def load_yolo(self):
        weights_path = self.model_dir / 'yolov3.weights'
        config_path = self.model_dir / 'yolov3.cfg'
        
        if not weights_path.exists() or not config_path.exists():
            self.download_yolo_files()
        
        print("Loading YOLO model...")
        net = cv2.dnn.readNetFromDarknet(str(config_path), str(weights_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("✓ YOLO loaded")
        
        return net
    
    def detect_subjects(self, image: np.ndarray) -> List[Dict]:
        height, width = image.shape[:2]
        
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        
        layer_names = self.net.getLayerNames()
        output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        outputs = self.net.forward(output_layers)
        
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > 0.5:
                    class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else ""
                    
                    if class_name in self.subject_classes:
                        center_x = int(detection[0] * width)
                        center_y = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)
        
        if not boxes:
            return []
        
        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        results = []
        for i in indices.flatten():
            class_name = self.COCO_CLASSES[class_ids[i]]
            results.append({
                'box': tuple(boxes[i]),
                'class': class_name,
                'confidence': confidences[i]
            })
        
        return results
    
    def variance_of_laplacian(self, image: np.ndarray, roi: Tuple[int, int, int, int] = None) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if roi is not None:
            x, y, w, h = roi
            x = max(0, x)
            y = max(0, y)
            w = min(w, gray.shape[1] - x)
            h = min(h, gray.shape[0] - y)
            gray = gray[y:y+h, x:x+w]
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return laplacian.var()
    
    def get_focus_score(self, image_path: str) -> Dict:
        try:
            image = cv2.imread(image_path)
            if image is None:
                return {'error': 'Could not read image'}
            
            subjects = self.detect_subjects(image)
            
            if not subjects:
                overall_focus = self.variance_of_laplacian(image)
                return {
                    'path': image_path,
                    'subject_detected': False,
                    'overall_focus': round(overall_focus, 2),
                    'subject_focus': None
                }
            
            subject_scores = []
            for subject in subjects:
                score = self.variance_of_laplacian(image, subject['box'])
                subject_scores.append(score)
            
            avg_subject_focus = np.mean(subject_scores)
            overall_focus = self.variance_of_laplacian(image)
            
            return {
                'path': image_path,
                'subject_detected': True,
                'num_subjects': len(subjects),
                'subjects': [{'class': s['class'], 'confidence': round(s['confidence'], 2)} for s in subjects],
                'subject_focus': round(avg_subject_focus, 2),
                'overall_focus': round(overall_focus, 2)
            }
            
        except Exception as e:
            return {'path': image_path, 'error': str(e)}
    
    def rank_group(self, image_paths: List[str]) -> List[Dict]:
        results = []
        
        for img_path in image_paths:
            result = self.get_focus_score(img_path)
            
            if 'error' in result:
                continue
            
            focus_score = result.get('subject_focus') or result.get('overall_focus', 0)
            result['focus_score'] = focus_score
            results.append(result)
        
        results.sort(key=lambda x: x['focus_score'], reverse=True)
        
        for i, result in enumerate(results):
            result['rank'] = i + 1
        
        return results
    
    def rank_all_groups(self, groups_data: Dict) -> Dict:
        ranked_groups = []
        
        for group in tqdm(groups_data['groups'], desc="Ranking groups"):
            ranked_images = self.rank_group(group['images'])
            
            if not ranked_images:
                continue
            
            ranked_groups.append({
                'group_id': group['group_id'],
                'size': len(ranked_images),
                'images': ranked_images,
                'best_image': ranked_images[0]['path'],
                'best_focus_score': ranked_images[0]['focus_score']
            })
        
        singletons_ranked = []
        if groups_data.get('singletons'):
            for img_path in tqdm(groups_data['singletons'], desc="Processing singletons"):
                result = self.get_focus_score(img_path)
                if 'error' not in result:
                    focus_score = result.get('subject_focus') or result.get('overall_focus', 0)
                    result['focus_score'] = focus_score
                    singletons_ranked.append(result)
        
        return {
            'ranked_groups': ranked_groups,
            'singletons': singletons_ranked,
            'stats': groups_data.get('stats', {})
        }


def main():
    parser = argparse.ArgumentParser(description='Rank photos by subject focus using YOLO')
    parser.add_argument('groups_json', type=str, help='JSON file from group_photos.py')
    parser.add_argument('--output', type=str, default='ranked_focus.json', 
                       help='Output JSON file with rankings')
    parser.add_argument('--subjects', nargs='+', 
                       help='Subject classes to detect (e.g., person dog cat)')
    parser.add_argument('--model-dir', type=str, default='yolo_models',
                       help='Directory for YOLO model files')
    
    args = parser.parse_args()
    
    with open(args.groups_json, 'r') as f:
        groups_data = json.load(f)
    
    ranker = YOLOSubjectFocusRanker(model_dir=args.model_dir, subject_classes=args.subjects)
    results = ranker.rank_all_groups(groups_data)
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    print(f"\nSummary:")
    print(f"  Ranked {len(results['ranked_groups'])} groups")
    print(f"  Processed {len(results['singletons'])} singletons")
    
    if results['ranked_groups']:
        print(f"\nExample (Group {results['ranked_groups'][0]['group_id']}):")
        for img in results['ranked_groups'][0]['images'][:3]:
            subject_info = ""
            if img.get('subject_detected'):
                subjects = [f"{s['class']}({s['confidence']})" for s in img.get('subjects', [])]
                subject_info = f"Detected: {', '.join(subjects)}"
            else:
                subject_info = "No subject detected"
            
            print(f"  Rank {img['rank']}: {Path(img['path']).name}")
            print(f"    Focus: {img['focus_score']} | {subject_info}")


if __name__ == '__main__':
    main()