"""
Hücre Kümesi (Cluster) Takip ve Göç Mesafesi Hesaplama - Güncellenmiş Versiyon
Her videodan rastgele seçilmiş 5 hücre kümesinin toplam göç mesafesini hesaplar.
Metadata'dan alınan gerçek kalibrasyon değerleri kullanılır.
"""

import cv2
import numpy as np
import pandas as pd
import os
import random
from collections import defaultdict

# Video dosyaları - YENİ KLASÖR
VIDEO_DIR = "/Users/tanrivertarik/Downloads/it burak/it burak"
VIDEO_FILES = [
    "control 1.avi",
    "control 2.avi",
    "cyto d 0.1 -2.avi",
    "cyto d0.1.avi",
    "cyto d 1.avi",
    "cyto d 1-2.avi",
    "noca 0,1.avi",
    "noca 0,1-2.avi",
    "noca 0,5.avi",
    "noca 0,5-2.avi",
    "tau 5.avi",
    "tau 5-2.avi",
    "tau 15.avi",
    "Tau 15 2.avi"
]

# Mikrometre dönüşümü için kalibrasyon değeri (piksel başına mikrometre)
# METADATA'DAN ALINAN GERÇEK DEĞER:
# DimensionDescription: Length="1281.71 µm", NumberOfElements="1392", Voxel="0.921"
# Objektif: HC PL FLUOTAR 10x/0.30 DRY
PIXEL_TO_MICROMETER = 0.921  # Metadata'dan alınan gerçek değer (µm/piksel)

# Zaman parametreleri (Metadata'dan)
# Length="16h00m0,350 s", NumberOfElements="97", Voxel="10m0,004 s"
TOTAL_HOURS = 16  # Toplam görüntüleme süresi (saat)
TOTAL_FRAMES = 97  # Toplam fotoğraf sayısı
HOURS_PER_FRAME = TOTAL_HOURS / TOTAL_FRAMES  # Her frame arası süre (saat) ≈ 10 dakika

# Cluster boyut filtresi (10 µm'den büyük çaplı cluster'lar)
# 10 µm çap = 10 / 0.921 ≈ 10.9 piksel çap
# Minimum alan = π × (5.4)² ≈ 92 piksel²
MIN_CLUSTER_DIAMETER_UM = 10  # Minimum cluster çapı (µm)
MIN_CLUSTER_RADIUS_PX = (MIN_CLUSTER_DIAMETER_UM / 2) / PIXEL_TO_MICROMETER  # piksel cinsinden yarıçap
MIN_CLUSTER_AREA_PX = np.pi * (MIN_CLUSTER_RADIUS_PX ** 2)  # piksel² cinsinden minimum alan

def detect_cell_clusters(frame, min_area=None, max_area=100000):
    """
    Frame'de hücre kümelerini tespit et.
    Sadece 10 µm'den büyük çaplı cluster'ları seç (tek hücreleri filtrele).
    """
    if min_area is None:
        min_area = MIN_CLUSTER_AREA_PX  # 10 µm çap eşiği
    
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()
    
    # Gürültü azaltma
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Otsu threshold - daha iyi adaptasyon
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morfolojik işlemler
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Konturları bul
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    clusters = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # Sadece 10 µm'den büyük çaplı cluster'ları al
        # Tek hücreleri ve arka planı filtrele
        if min_area < area < max_area:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # Eşdeğer çap hesapla (µm cinsinden)
                equivalent_diameter_px = 2 * np.sqrt(area / np.pi)
                equivalent_diameter_um = equivalent_diameter_px * PIXEL_TO_MICROMETER
                
                # Aspect ratio ve circularity kontrolü
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                else:
                    circularity = 0
                
                clusters.append({
                    'centroid': (cx, cy),
                    'area': area,
                    'diameter_um': equivalent_diameter_um,
                    'contour': contour,
                    'circularity': circularity
                })
    
    # Alana göre sırala (büyükten küçüğe) - cluster'lar genelde daha büyük
    clusters.sort(key=lambda x: x['area'], reverse=True)
    
    return clusters

def match_clusters(prev_clusters, curr_clusters, max_distance=150):
    """
    Önceki frame'deki cluster'ları şimdiki frame ile eşleştir.
    Hem mesafe hem de alan benzerliğini kullan.
    """
    matches = {}
    used_curr = set()
    
    for i, prev in enumerate(prev_clusters):
        min_score = float('inf')
        best_match = None
        
        for j, curr in enumerate(curr_clusters):
            if j in used_curr:
                continue
            
            # Mesafe skoru
            dist = np.sqrt((prev['centroid'][0] - curr['centroid'][0])**2 + 
                          (prev['centroid'][1] - curr['centroid'][1])**2)
            
            if dist > max_distance:
                continue
            
            # Alan benzerlik skoru (0-1 arası, 1 en benzer)
            area_ratio = min(prev['area'], curr['area']) / max(prev['area'], curr['area'])
            
            # Kombinasyon skor (düşük daha iyi)
            score = dist * (2 - area_ratio)
            
            if score < min_score:
                min_score = score
                best_match = j
        
        if best_match is not None:
            matches[i] = best_match
            used_curr.add(best_match)
    
    return matches

def track_clusters_in_video(video_path, num_clusters=5):
    """
    Video boyunca cluster'ları takip et ve toplam göç mesafesini hesapla.
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Video açılamadı: {video_path}")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    video_name = os.path.basename(video_path)
    print(f"\n{'='*60}")
    print(f"Video: {video_name}")
    print(f"Toplam frame: {total_frames}, FPS: {fps:.2f}")
    
    # İlk frame'i oku ve cluster'ları tespit et
    ret, first_frame = cap.read()
    if not ret:
        print("  İlk frame okunamadı!")
        cap.release()
        return None
    
    initial_clusters = detect_cell_clusters(first_frame)
    print(f"İlk frame'de tespit edilen cluster sayısı (≥{MIN_CLUSTER_DIAMETER_UM} µm çap): {len(initial_clusters)}")
    
    if len(initial_clusters) == 0:
        print("UYARI: Hiç cluster bulunamadı! (10 µm'den büyük)")
        cap.release()
        return None
    
    # En fazla num_clusters kadar seç
    actual_num = min(num_clusters, len(initial_clusters))
    
    # Büyük cluster'lardan rastgele seç (zaten 10 µm üstü filtrelenmiş)
    top_n = min(10, len(initial_clusters))
    selected_indices = random.sample(range(top_n), min(actual_num, top_n))
    
    print(f"Takip edilecek cluster sayısı: {actual_num}")
    print(f"Seçilen cluster çapları (µm): {[round(initial_clusters[i]['diameter_um'], 1) for i in selected_indices]}")
    
    tracked_clusters = {i: {'positions': [initial_clusters[idx]['centroid']], 
                           'total_distance': 0.0,
                           'initial_area': initial_clusters[idx]['area'],
                           'initial_diameter_um': initial_clusters[idx]['diameter_um'],
                           'areas': [initial_clusters[idx]['area']],
                           'diameters': [initial_clusters[idx]['diameter_um']]}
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
                tracked_clusters[i]['areas'].append(curr_clusters[matched_idx]['area'])
                tracked_clusters[i]['diameters'].append(curr_clusters[matched_idx]['diameter_um'])
                new_prev_clusters.append(curr_clusters[matched_idx])
            else:
                # Cluster kayboldu, son bilinen pozisyonu koru
                lost_frames[i] += 1
                new_prev_clusters.append(prev_clusters[i])
        
        prev_clusters = new_prev_clusters
    
    cap.release()
    
    # Sonuçları hazırla
    results = []
    print(f"\n--- Sonuçlar ---")
    for i, data in tracked_clusters.items():
        # Distance: Toplam kat edilen mesafe (tüm adımların toplamı)
        distance_px = data['total_distance']
        distance_um = distance_px * PIXEL_TO_MICROMETER
        
        # Displacement: Başlangıç-bitiş arası net yer değiştirme
        start_pos = data['positions'][0]
        end_pos = data['positions'][-1]
        displacement_px = np.sqrt((end_pos[0] - start_pos[0])**2 + 
                                   (end_pos[1] - start_pos[1])**2)
        displacement_um = displacement_px * PIXEL_TO_MICROMETER
        
        avg_area = np.mean(data['areas'])
        avg_diameter = np.mean(data['diameters'])
        
        # Migration hızları (µm/saat)
        distance_speed = distance_um / TOTAL_HOURS  # Toplam mesafe / süre
        displacement_speed = displacement_um / TOTAL_HOURS  # Net yer değiştirme / süre
        
        # Directionality ratio (düzlük oranı): displacement/distance
        # 1'e yakınsa düz hareket, 0'a yakınsa rastgele hareket
        directionality = displacement_um / distance_um if distance_um > 0 else 0
        
        results.append({
            'cluster_id': i + 1,
            'distance_pixels': distance_px,
            'distance_um': distance_um,
            'displacement_pixels': displacement_px,
            'displacement_um': displacement_um,
            'distance_speed_um_per_hour': distance_speed,
            'displacement_speed_um_per_hour': displacement_speed,
            'directionality': directionality,
            'num_positions': len(data['positions']),
            'lost_frames': lost_frames[i],
            'initial_diameter_um': data['initial_diameter_um'],
            'avg_diameter_um': avg_diameter,
            'initial_area': data['initial_area'],
            'avg_area': avg_area,
            'tracking_success_rate': (len(data['positions']) / total_frames) * 100
        })
        
        print(f"Cluster {i+1}:")
        print(f"  - Çap: {data['initial_diameter_um']:.1f} µm (başlangıç), {avg_diameter:.1f} µm (ortalama)")
        print(f"  - Distance (toplam): {distance_um:.2f} µm ({distance_speed:.2f} µm/saat)")
        print(f"  - Displacement (net): {displacement_um:.2f} µm ({displacement_speed:.2f} µm/saat)")
        print(f"  - Directionality: {directionality:.3f}")
        print(f"  - Başarılı takip: {len(data['positions'])}/{total_frames} frame ({(len(data['positions'])/total_frames)*100:.1f}%)")
    
    return results

def main():
    """
    Tüm videoları işle ve sonuçları raporla.
    """
    print("=" * 70)
    print("HÜCRE KÜMESİ (CLUSTER) GÖÇ MESAFESİ ANALİZİ")
    print("=" * 70)
    print(f"\nParametreler:")
    print(f"  - Pixel -> Mikrometre: {PIXEL_TO_MICROMETER} µm/piksel")
    print(f"  - Minimum cluster çapı: {MIN_CLUSTER_DIAMETER_UM} µm")
    print(f"  - Toplam süre: {TOTAL_HOURS} saat")
    print(f"  - Toplam frame: {TOTAL_FRAMES}")
    print(f"  - Frame aralığı: {TOTAL_HOURS * 60 / TOTAL_FRAMES:.1f} dakika")
    
    all_results = {}
    
    for video_file in VIDEO_FILES:
        video_path = os.path.join(VIDEO_DIR, video_file)
        
        if not os.path.exists(video_path):
            print(f"\nDosya bulunamadı: {video_path}")
            continue
        
        results = track_clusters_in_video(video_path, num_clusters=5)
        if results:
            all_results[video_file] = results
    
    # Özet tablo oluştur
    print("\n" + "=" * 70)
    print("ÖZET TABLO - TÜM VİDEOLAR")
    print("=" * 70)
    
    summary_data = []
    for video_name, results in all_results.items():
        for r in results:
            summary_data.append({
                'Video': video_name.replace('.avi', ''),
                'Cluster': r['cluster_id'],
                'Çap (µm)': round(r['avg_diameter_um'], 1),
                'Distance (µm)': round(r['distance_um'], 2),
                'Displacement (µm)': round(r['displacement_um'], 2),
                'Dist. Hız (µm/h)': round(r['distance_speed_um_per_hour'], 2),
                'Disp. Hız (µm/h)': round(r['displacement_speed_um_per_hour'], 2),
                'Directionality': round(r['directionality'], 3),
                'Takip (%)': round(r['tracking_success_rate'], 1)
            })
    
    if summary_data:
        df = pd.DataFrame(summary_data)
        print(df.to_string(index=False))
        
        # Sadece %90 üstü takip başarısı olanları filtrele
        print("\n" + "-" * 70)
        print("FİLTRELENMİŞ SONUÇLAR (Takip ≥ 90%)")
        print("-" * 70)
        
        df_filtered = df[df['Takip (%)'] >= 90]
        if len(df_filtered) > 0:
            print(df_filtered.to_string(index=False))
            
            # Video bazında ortalama hesapla (filtrelenmiş)
            print("\n" + "-" * 70)
            print("VİDEO BAZINDA ORTALAMA (Sadece ≥90% takip başarılı cluster'lar)")
            print("-" * 70)
            
            video_avgs = df_filtered.groupby('Video').agg({
                'Distance (µm)': ['mean', 'std'],
                'Displacement (µm)': ['mean', 'std'],
                'Dist. Hız (µm/h)': ['mean', 'std'],
                'Disp. Hız (µm/h)': ['mean', 'std'],
                'Directionality': ['mean', 'std']
            }).round(2)
            print(video_avgs.to_string())
        else:
            print("Hiçbir cluster %90 üstü takip başarısına ulaşamadı!")
        
        # CSV olarak kaydet
        output_path = os.path.join(VIDEO_DIR, "cluster_migration_results.csv")
        df.to_csv(output_path, index=False)
        print(f"\nTüm sonuçlar kaydedildi: {output_path}")
        
        # Filtrelenmiş sonuçları da kaydet
        filtered_output_path = os.path.join(VIDEO_DIR, "cluster_migration_filtered.csv")
        df_filtered.to_csv(filtered_output_path, index=False)
        print(f"Filtrelenmiş sonuçlar kaydedildi: {filtered_output_path}")
    
    return all_results

if __name__ == "__main__":
    # Tekrarlanabilirlik için seed ayarla
    random.seed(42)
    results = main()
