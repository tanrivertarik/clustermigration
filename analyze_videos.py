"""
Video frame'lerini analiz et ve en uygun tespit parametrelerini bul.
"""

import cv2
import numpy as np
import os

VIDEO_DIR = "/Users/tanrivertarik/Downloads/it burak"
VIDEO_FILES = [
    "Tau 15 2.avi",
    "control 1.avi", 
    "control 2.avi",
    "cyto d 0.1 -2.avi",
    "cyto d0.1.avi",
    "tau 15.avi"
]

def analyze_frame(frame, video_name):
    """Frame'deki nesneleri analiz et ve istatistikler ver."""
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    print(f"\n{video_name}:")
    print(f"  Frame boyutu: {frame.shape}")
    print(f"  Gri değer aralığı: {gray.min()} - {gray.max()}")
    print(f"  Ortalama parlaklık: {gray.mean():.2f}")
    
    # Farklı threshold yöntemlerini dene
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otsu threshold
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Farklı alan eşikleri ile kontur sayısı
    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    areas = [cv2.contourArea(c) for c in contours]
    if areas:
        print(f"  Toplam kontur sayısı: {len(contours)}")
        print(f"  Alan aralığı: {min(areas):.0f} - {max(areas):.0f}")
        print(f"  Medyan alan: {np.median(areas):.0f}")
        
        # Alan dağılımı
        small = sum(1 for a in areas if a < 100)
        medium = sum(1 for a in areas if 100 <= a < 500)
        large = sum(1 for a in areas if 500 <= a < 2000)
        xlarge = sum(1 for a in areas if a >= 2000)
        print(f"  Alan dağılımı: <100: {small}, 100-500: {medium}, 500-2000: {large}, >2000: {xlarge}")
    else:
        print("  Kontur bulunamadı!")
    
    return areas

def main():
    all_areas = {}
    
    for video_file in VIDEO_FILES:
        video_path = os.path.join(VIDEO_DIR, video_file)
        
        if not os.path.exists(video_path):
            print(f"\nDosya bulunamadı: {video_path}")
            continue
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"\nVideo açılamadı: {video_path}")
            continue
        
        ret, frame = cap.read()
        if ret:
            areas = analyze_frame(frame, video_file)
            all_areas[video_file] = areas
            
            # İlk frame'i kaydet
            output_path = os.path.join(VIDEO_DIR, f"frame1_{video_file.replace('.avi', '.png')}")
            cv2.imwrite(output_path, frame)
            print(f"  İlk frame kaydedildi: {output_path}")
        
        cap.release()
    
    return all_areas

if __name__ == "__main__":
    main()
