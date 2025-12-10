#!/usr/bin/env python3

import json
import shutil
from pathlib import Path
import argparse

"""
# Auto-generate folder name
python extract_best.py ranked_yolo_focus.json

# Custom folder name
python extract_best.py ranked_yolo_focus.json --output my_best_photos
"""

def extract_best_photos(ranked_json: str, output_dir: str = None):
    with open(ranked_json, 'r') as f:
        data = json.load(f)
    
    if output_dir is None:
        base_name = Path(ranked_json).stem.replace('ranked_', '').replace('_focus', '')
        output_dir = f"{base_name}_focused"
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    print(f"Extracting best photos to: {output_path}\n")
    
    copied_count = 0
    
    for group in data['ranked_groups']:
        best_image_path = group['best_image']
        best_score = group['best_focus_score']
        
        src = Path(best_image_path)
        if not src.exists():
            print(f"⚠ Skipping {src.name} (file not found)")
            continue
        
        dst = output_path / src.name
        shutil.copy2(src, dst)
        copied_count += 1
        
        print(f"✓ Group {group['group_id']}: {src.name} (focus: {best_score})")
    
    print(f"\n✓ Copied {copied_count} best photos to {output_path}")
    
    if data.get('singletons'):
        print(f"\nNote: {len(data['singletons'])} singleton photos not copied (no similar photos to compare)")


def main():
    parser = argparse.ArgumentParser(description='Extract best photos from ranking results')
    parser.add_argument('ranked_json', type=str, help='JSON file with rankings')
    parser.add_argument('--output', type=str, help='Output directory (default: auto-generated)')
    
    args = parser.parse_args()
    
    extract_best_photos(args.ranked_json, args.output)


if __name__ == '__main__':
    main()