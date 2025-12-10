#!/usr/bin/env python3

import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple
import argparse
from tqdm import tqdm

"""
python rank_focus.py groups.json
python rank_focus.py groups.json --output ranked.json
"""

class FocusRanker:
    
    def __init__(self, roi_margin: float = 0.1):
        self.roi_margin = roi_margin
    
    def variance_of_laplacian(self, image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return laplacian.var()
    
    def get_focus_score(self, image_path: str) -> float:
        try:
            image = cv2.imread(image_path)
            if image is None:
                return 0.0
            return self.variance_of_laplacian(image)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return 0.0
    
    def rank_group(self, image_paths: List[str]) -> List[Dict]:
        results = []
        
        for img_path in image_paths:
            focus_score = self.get_focus_score(img_path)
            results.append({
                'path': img_path,
                'focus_score': round(focus_score, 2)
            })
        
        results.sort(key=lambda x: x['focus_score'], reverse=True)
        
        for i, result in enumerate(results):
            result['rank'] = i + 1
        
        return results
    
    def rank_all_groups(self, groups_data: Dict) -> Dict:
        ranked_groups = []
        
        for group in tqdm(groups_data['groups'], desc="Ranking groups"):
            ranked_images = self.rank_group(group['images'])
            
            ranked_groups.append({
                'group_id': group['group_id'],
                'size': group['size'],
                'images': ranked_images,
                'best_image': ranked_images[0]['path'],
                'best_focus_score': ranked_images[0]['focus_score']
            })
        
        singletons_ranked = []
        if groups_data.get('singletons'):
            for img_path in tqdm(groups_data['singletons'], desc="Processing singletons"):
                focus_score = self.get_focus_score(img_path)
                singletons_ranked.append({
                    'path': img_path,
                    'focus_score': round(focus_score, 2)
                })
        
        return {
            'ranked_groups': ranked_groups,
            'singletons': singletons_ranked,
            'stats': groups_data.get('stats', {})
        }


def main():
    parser = argparse.ArgumentParser(description='Rank photos by sharpness within groups')
    parser.add_argument('groups_json', type=str, help='JSON file from group_photos.py')
    parser.add_argument('--output', type=str, default='ranked_groups.json', 
                       help='Output JSON file with rankings')
    
    args = parser.parse_args()
    
    with open(args.groups_json, 'r') as f:
        groups_data = json.load(f)
    
    ranker = FocusRanker()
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
            print(f"  Rank {img['rank']}: {Path(img['path']).name} (score: {img['focus_score']})")


if __name__ == '__main__':
    main()