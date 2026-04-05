# -*- coding: utf-8 -*-
from ultralytics import YOLO
import cv2
import cvzone

# 1. MODEL VE VİDEO YÜKLEME
model = YOLO("yolov8n.pt") 

# Videonun ismini klasördeki gerçek adına göre (trafik.mp4.mp4) güncelledim
cap = cv2.VideoCapture("trafik.mp4") 

# Sayılan araçların orijinal ID'lerini tutmak için liste
sayac_listesi = [] 

print("--- Program Baslatildi (Cikmak icin 'q' tusuna basin) ---")

while True:
    success, img = cap.read()
    if not success: 
        print("Video bitti veya dosya bulunamadi.")
        break

    # 2. NESNE TAKİBİ VE GÜVEN FİLTRESİ
    # conf=0.5 -> %50'den az emin olduğu nesnelere ID vermez, böylece saçma sayılar azalır
    results = model.track(img, persist=True, classes=[2, 5, 7], conf=0.5)
    
    # 3. SAYMA ÇİZGİSİ (YUKARI TAŞINDI VE UZATILDI)
    # y=300 yaparak yukarı aldık, x aralığını 50-1200 yaparak uzattık
    cv2.line(img, (50, 300), (1200, 300), (0, 0, 255), 5)

    for r in results:
        boxes = r.boxes
        if boxes.id is not None:
            for box in boxes:
                # Koordinatlar
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # YOLO'nun verdiği karmaşık orijinal ID
                orijinal_id = int(box.id[0])
                
                # Aracın merkez noktası
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # 4. SAYMA MANTIĞI VE SIRALI NUMARALANDIRMA
                # Araç 300 piksellik çizgiden geçerse (290-310 aralığı güvenlidir)
                if 290 < cy < 310: 
                    if orijinal_id not in sayac_listesi:
                        sayac_listesi.append(orijinal_id)

                # EKİ GÜZELLİK: Ekranda orijinal ID yerine listedeki sırasını gösterelim
                if orijinal_id in sayac_listesi:
                    # Listede kaçıncı sıradaysa o numarayı ver (+1 ekliyoruz çünkü liste 0'dan başlar)
                    ekran_no = sayac_listesi.index(orijinal_id) + 1
                    renk = (0, 255, 0) # Sayılanlar yeşil kutu olsun
                else:
                    ekran_no = "..." # Henüz sayılmayanlar
                    renk = (255, 0, 255) # Sayılmayanlar mor kalsın
                
                # Görselleri çiz
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1), l=9, rt=2, colorR=renk)
                cvzone.putTextRect(img, f'Arac #{ekran_no}', (x1, y1 - 10), 
                                   scale=1, thickness=1, offset=3, colorR=renk)

    # 5. TOPLAM SAYACI
    cvzone.putTextRect(img, f'Toplam Arac: {len(sayac_listesi)}', (50, 50), scale=2, offset=10)
    
    cv2.imshow("YOLOv8 Arac Sayma Projesi", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 6. TEMİZLİK
cap.release()
cv2.destroyAllWindows()
print("--- Program Guvenli Sekilde Kapatildi ---")