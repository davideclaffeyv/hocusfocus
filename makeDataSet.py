import cv2
import numpy as np
from pathlib import Path
import argparse
import random
import shutil

"""
python create_test_photos.py original_photos/ test_photos/
python create_test_photos.py original_photos/ test_photos/ --min-copies 3 --max-copies 7
"""

def add_blur(image: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def create_blurred_copies(input_dir: Path, output_dir: Path, min_copies: int = 5, max_copies: int = 10):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_dir.glob(f'*{ext}'))
        image_files.extend(input_dir.glob(f'*{ext.upper()}'))
    
    image_files = sorted(set(image_files))
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    print(f"Creating {min_copies}-{max_copies} blurred copies of each...\n")
    
    total_created = 0
    
    for img_path in image_files:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Skipping {img_path.name} (couldn't read)")
            continue
        
        num_copies = random.randint(min_copies, max_copies)
        stem = img_path.stem
        ext = img_path.suffix
        
        for i in range(num_copies):
            kernel_size = random.randint(1, 25)
            if kernel_size == 1:
                blurred_image = image.copy()
            else:
                blurred_image = add_blur(image, kernel_size)
            
            output_name = f"{stem}_copy{i+1:02d}{ext}"
            output_path = output_dir / output_name
            
            cv2.imwrite(str(output_path), blurred_image)
            total_created += 1
        
        print(f"Created {num_copies} copies of {img_path.name}")
    
    print(f"\nTotal: {total_created} images created in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Create blurred copies of photos for testing')
    parser.add_argument('input_dir', type=str, help='Directory with original photos')
    parser.add_argument('output_dir', type=str, help='Directory for blurred copies')
    parser.add_argument('--min-copies', type=int, default=5, help='Minimum copies per image')
    parser.add_argument('--max-copies', type=int, default=10, help='Maximum copies per image')
    
    args = parser.parse_args()
    
    create_blurred_copies(args.input_dir, args.output_dir, args.min_copies, args.max_copies)


if __name__ == '__main__':
    main()