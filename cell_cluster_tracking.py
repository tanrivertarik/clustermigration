"""
Hücre Kümesi (Cluster) Takip ve Göç Mesafesi Hesaplama
Her videodan rastgele seçilmiş 3 hücre kümesinin toplam göç mesafesini hesaplar.
"""

import cv2
import numpy as np
import pandas as pd
import os
import random
from collections import defaultdict

# Video dosyaları
VIDEO_DIR = "/Users/tanrivertarik/Downloads/it burak"
VIDEO_FILES = [
    "Tau 15 2.avi",
    "control 1.avi", 
    "control 2.avi",
    "cyto d 0.1 -2.avi",
    "cyto d0.1.avi",
    "tau 15.avi"
]

# Mikrometre dönüşümü için kalibrasyon değeri (piksel başına mikrometre)
# Bu değeri mikroskop kalibrasyonuna göre ayarlayın
PIXEL_TO_MICROMETER = 1.0  # Varsayılan değer, gerekirse değiştirin

def detect_cell_clusters(frame, min_area=500, max_area=50000):
    """
    Frame'de hücre kümelerini tespit et.
    Tek hücreler yerine cluster'ları bulmak için minimum alan filtresi uygula.
    """
    # Gri tonlamaya çevir
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    # Gürültü azaltma
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # Morfolojik işlemler - küçük gürültüleri temizle
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Konturları bul
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    clusters = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # Sadece cluster boyutundaki nesneleri al (tek hücreleri filtrele)
        if min_area < area < max_area:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                clusters.append({
                    'centroid': (cx, cy),
                    'area': area,
                    'contour': contour
                })
    
    return clusters

def match_clusters(prev_clusters, curr_clusters, max_distance=100):
    """
    Önceki frame'deki cluster'ları şimdiki frame ile eşleştir.
    En yakın merkez noktasına göre eşleştirme yap.
    """
    matches = {}
    used_curr = set()
    
    for i, prev in enumerate(prev_clusters):
        min_dist = float('inf')
        best_match = None
        
        for j, curr in enumerate(curr_clusters):
            if j in used_curr:
                continue
            
            dist = np.sqrt((prev['centroid'][0] - curr['centroid'][0])**2 + 
                          (prev['centroid'][1] - curr['centroid'][1])**2)
            
            if dist < min_dist and dist < max_distance:
                min_dist = dist
                best_match = j
        
        if best_match is not None:
            matches[i] = best_match
            used_curr.add(best_match)
    
    return matches

def track_clusters_in_video(video_path, num_clusters=3):
    """
    Video boyunca cluster'ları takip et ve toplam göç mesafesini hesapla.
    Rastgele 3 cluster seç ve baştan sona takip et.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Video açılamadı: {video_path}")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"\nVideo: {os.path.basename(video_path)}")
    print(f"  Toplam frame: {total_frames}, FPS: {fps:.2f}")
    
    # İlk frame'i oku ve cluster'ları tespit et
    ret, first_frame = cap.read()
    if not ret:
        print("  İlk frame okunamadı!")
        cap.release()
        return None
    
    initial_clusters = detect_cell_clusters(first_frame)
    print(f"  İlk frame'de tespit edilen cluster sayısı: {len(initial_clusters)}")
    
    if len(initial_clusters) < num_clusters:
        print(f"  UYARI: Yeterli cluster bulunamadı! ({len(initial_clusters)} < {num_clusters})")
        num_clusters = len(initial_clusters)
        if num_clusters == 0:
            cap.release()
            return None
    
    # Rastgele 3 cluster seç
    selected_indices = random.sample(range(len(initial_clusters)), num_clusters)
    tracked_clusters = {i: {'positions': [initial_clusters[idx]['centroid']], 
                           'total_distance': 0.0,
                           'initial_area': initial_clusters[idx]['area']}
                       for i, idx in enumerate(selected_indices)}
    
    prev_clusters = [initial_clusters[idx] for idx in selected_indices]
    
    # Video boyunca takip et
    frame_count = 1
    lost_frames = defaultdict(int)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        curr_clusters = detect_cell_clusters(frame)
        
        # Eşleştirme yap
        matches = match_clusters(prev_clusters, curr_clusters)
        
        new_prev_clusters = []
        for i in range(len(prev_clusters)):
            if i in matches:
                matched_idx = matches[i]
                curr_pos = curr_clusters[matched_idx]['centroid']
                prev_pos = tracked_clusters[i]['positions'][-1]
                
                # Mesafe hesapla
                dist = np.sqrt((curr_pos[0] - prev_pos[0])**2 + 
                              (curr_pos[1] - prev_pos[1])**2)
                
                tracked_clusters[i]['positions'].append(curr_pos)
                tracked_clusters[i]['total_distance'] += dist
                new_prev_clusters.append(curr_clusters[matched_idx])
            else:
                # Cluster kayboldu, son bilinen pozisyonu koru
                lost_frames[i] += 1
                new_prev_clusters.append(prev_clusters[i])
        
        prev_clusters = new_prev_clusters
        
        # İlerleme göster
        if frame_count % 100 == 0:
            print(f"  İşlenen frame: {frame_count}/{total_frames}")
    
    cap.release()
    
    # Sonuçları hazırla
    results = []
    for i, data in tracked_clusters.items():
        distance_um = data['total_distance'] * PIXEL_TO_MICROMETER
        results.append({
            'cluster_id': i + 1,
            'total_distance_pixels': data['total_distance'],
            'total_distance_um': distance_um,
            'num_positions': len(data['positions']),
            'lost_frames': lost_frames[i],
            'initial_area': data['initial_area']
        })
        print(f"  Cluster {i+1}: Toplam mesafe = {data['total_distance']:.2f} piksel "
              f"({distance_um:.2f} µm), Kayıp frame: {lost_frames[i]}")
    
    return results

def main():
    """
    Tüm videoları işle ve sonuçları raporla.
    """
    print("=" * 60)
    print("HÜCRE KÜMESİ (CLUSTER) GÖÇ MESAFESİ ANALİZİ")
    print("=" * 60)
    print(f"\nPixel -> Mikrometre dönüşüm faktörü: {PIXEL_TO_MICROMETER}")
    print("NOT: Bu değeri mikroskop kalibrasyonunuza göre ayarlayın!\n")
    
    all_results = {}
    
    for video_file in VIDEO_FILES:
        video_path = os.path.join(VIDEO_DIR, video_file)
        
        if not os.path.exists(video_path):
            print(f"\nDosya bulunamadı: {video_path}")
            continue
        
        results = track_clusters_in_video(video_path, num_clusters=3)
        if results:
            all_results[video_file] = results
    
    # Özet tablo oluştur
    print("\n" + "=" * 60)
    print("ÖZET TABLO")
    print("=" * 60)
    
    summary_data = []
    for video_name, results in all_results.items():
        for r in results:
            summary_data.append({
                'Video': video_name,
                'Cluster': r['cluster_id'],
                'Mesafe (piksel)': round(r['total_distance_pixels'], 2),
                'Mesafe (µm)': round(r['total_distance_um'], 2),
                'Takip Edilen Frame': r['num_positions'],
                'Kayıp Frame': r['lost_frames']
            })
    
    if summary_data:
        df = pd.DataFrame(summary_data)
        print(df.to_string(index=False))
        
        # CSV olarak kaydet
        output_path = os.path.join(VIDEO_DIR, "cluster_migration_results.csv")
        df.to_csv(output_path, index=False)
        print(f"\nSonuçlar kaydedildi: {output_path}")
    
    return all_results

if __name__ == "__main__":
    # Tekrarlanabilirlik için seed ayarla (isteğe bağlı)
    random.seed(42)
    results = main()
