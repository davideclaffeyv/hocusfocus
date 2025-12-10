#!/usr/bin/env python3

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import json
from typing import List, Dict, Tuple
from tqdm import tqdm

"""
python group_photos.py /path/to/photos
python group_photos.py /path/to/photos --threshold 0.10  # stricter grouping
python group_photos.py /path/to/photos --min-size 3      # groups need 3+ photos
python group_photos.py /path/to/photos --output my_groups.json
"""

class PhotoGrouper:
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    def __init__(self, similarity_threshold: float = 0.15, min_group_size: int = 2):
        self.similarity_threshold = similarity_threshold
        self.min_group_size = min_group_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def get_embedding(self, image_path: Path) -> np.ndarray:
        try:
            image = Image.open(image_path).convert('RGB')
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model(tensor).squeeze().cpu().numpy()
            
            return embedding / np.linalg.norm(embedding)
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None
    
    def get_all_embeddings(self, image_paths: List[Path]) -> Tuple[np.ndarray, List[Path]]:
        embeddings = []
        valid_paths = []
        
        for img_path in tqdm(image_paths, desc="Extracting embeddings"):
            embedding = self.get_embedding(img_path)
            if embedding is not None:
                embeddings.append(embedding)
                valid_paths.append(img_path)
        
        return np.array(embeddings), valid_paths
    
    def cluster_images(self, embeddings: np.ndarray) -> np.ndarray:
        similarity_matrix = cosine_similarity(embeddings)
        distance_matrix = 1 - similarity_matrix
        distance_matrix = np.clip(distance_matrix, 0, 2)
        
        clusterer = DBSCAN(
            eps=self.similarity_threshold,
            min_samples=self.min_group_size,
            metric='precomputed'
        )
        
        return clusterer.fit_predict(distance_matrix)
    
    def find_image_files(self, directory: Path) -> List[Path]:
        image_paths = set()
        for ext in self.IMAGE_EXTENSIONS:
            image_paths.update(directory.glob(f'*{ext}'))
            image_paths.update(directory.glob(f'*{ext.upper()}'))
        return sorted(image_paths)
    
    def group_photos(self, input_dir: Path) -> Dict:
        image_paths = self.find_image_files(input_dir)
        
        if not image_paths:
            return {'groups': [], 'singletons': [], 'stats': {}}
        
        print(f"Found {len(image_paths)} images")
        
        embeddings, valid_paths = self.get_all_embeddings(image_paths)
        
        if len(embeddings) == 0:
            return {'groups': [], 'singletons': [], 'stats': {}}
        
        labels = self.cluster_images(embeddings)
        
        groups = {}
        singletons = []
        
        for img_path, label in zip(valid_paths, labels):
            if label == -1:
                singletons.append(str(img_path))
            else:
                groups.setdefault(label, []).append(str(img_path))
        
        groups_list = [
            {'group_id': int(gid), 'size': len(imgs), 'images': imgs}
            for gid, imgs in groups.items()
        ]
        groups_list.sort(key=lambda x: x['size'], reverse=True)
        
        stats = {
            'total_images': len(valid_paths),
            'num_groups': len(groups_list),
            'num_singletons': len(singletons)
        }
        
        print(f"\nFound {stats['num_groups']} groups, {stats['num_singletons']} singletons")
        
        return {'groups': groups_list, 'singletons': singletons, 'stats': stats}


def main():
    parser = argparse.ArgumentParser(description='Group similar photos using deep learning')
    parser.add_argument('input_dir', type=str, help='Directory containing photos')
    parser.add_argument('--threshold', type=float, default=0.15, 
                       help='Similarity threshold (lower=stricter, default=0.15)')
    parser.add_argument('--min-size', type=int, default=2, help='Minimum group size')
    parser.add_argument('--output', type=str, default='groups.json', help='Output JSON file')
    
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    
    if not input_dir.exists():
        print(f"Error: Directory {input_dir} does not exist")
        return
    
    grouper = PhotoGrouper(args.threshold, args.min_size)
    results = grouper.group_photos(input_dir)
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {args.output}")


if __name__ == '__main__':
    main()