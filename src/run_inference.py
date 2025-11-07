import cv2
import argparse
from ultralytics import YOLO
from collections import defaultdict
import numpy as np

try:
    from settings import (
        COUNTING_LINE_Y,
        SRC_POINTS,
        DST_POINTS,
        PERSPECTIVE_MATRIX,
        TRAINED_MODEL_PATH,
        VIDEO_INPUT_PATH
    )
except ImportError:
    print("Error: Gagal mengimpor 'settings.py'.")
    print("Pastikan file 'settings.py' ada di folder 'src/' dan berisi semua konstanta yang diperlukan.")
    exit()

def main(video_path, model_path):
    """
    Fungsi utama untuk menjalankan inferensi.
    """
    
    # Inisialisasi Model dan Video
    print(f"Memuat model dari: {model_path}")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error memuat model YOLO: {e}")
        return

    print(f"Membuka video dari: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video {video_path}")
        return

    # Dapatkan info video (FPS)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Peringatan: Tidak bisa mendapatkan FPS. Menggunakan nilai default 25.")
        fps = 25
        
    print(f"Video FPS: {fps}")

    # Inisialisasi Variabel Pelacakan
    track_history = defaultdict(list)
    
    # Set untuk menyimpan ID yang sudah dihitung
    counted_ids = set()
    
    # Cek matriks perspektif
    if PERSPECTIVE_MATRIX is None:
        print("Peringatan: Matriks Perspektif (M) tidak valid.")
        print("Estimasi kecepatan akan dinonaktifkan.")
        speed_estimation_enabled = False
    else:
        print("Matriks Perspektif berhasil dimuat. Estimasi kecepatan diaktifkan.")
        speed_estimation_enabled = True

    # Looping Video
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Video selesai atau frame tidak bisa dibaca.")
            break

        # Gambar garis hitung (Counting Line)
        cv2.line(frame, (0, COUNTING_LINE_Y), (frame.shape[1], COUNTING_LINE_Y), (0, 255, 0), 2)
        
        # Gambar area kalibrasi
        if speed_estimation_enabled:
            # Ubah tipe data SRC_POINTS ke int32 untuk polyline
            src_points_int = np.int32(SRC_POINTS.reshape(-1, 1, 2))
            cv2.polylines(frame, [src_points_int], isClosed=True, color=(0, 0, 255), thickness=2)

        # Jalankan Pelacakan (Tracking)
        try:
            results = model.track(frame, persist=True)
        except Exception as e:
            print(f"Error selama pelacakan: {e}")
            continue

        # Proses Hasil Pelacakan
        if results[0].boxes and results[0].boxes.id is not None:
            # Dapatkan kotak dan ID pelacakan
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            annotated_frame = results[0].plot()

            # Loop setiap objek yang terdeteksi
            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                centroid_x = int((x1 + x2) / 2)
                centroid_y = int(y2)

                # --- LOGIKA COUNTING ---
                if centroid_y > COUNTING_LINE_Y and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    print(f"Objek {track_id} terhitung! Total: {len(counted_ids)}")
                    cv2.circle(annotated_frame, (centroid_x, centroid_y), 8, (0, 255, 0), -1)

                # --- LOGIKA SPEED DETECTION ---
                if speed_estimation_enabled:
                    current_time_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    
                    track = track_history[track_id]
                    track.append((centroid_x, centroid_y, current_time_sec))
                    
                    if len(track) > 30: # Simpan 30 frame terakhir
                        track.pop(0)

                    # Hitung kecepatan jika history sudah cukup
                    if len(track) > 1:
                        # Ambil posisi saat ini dan sebelumnya
                        pos_baru = track[-1]
                        pos_lama = track[-2] # Ambil 1 frame sebelumnya

                        # Ubah posisi piksel (centroid_x, centroid_y) ke posisi dunia nyata (meter)
                        pos_baru_pixel = np.array([[[pos_baru[0], pos_baru[1]]]], dtype=np.float32)
                        pos_lama_pixel = np.array([[[pos_lama[0], pos_lama[1]]]], dtype=np.float32)

                        pos_baru_nyata = cv2.perspectiveTransform(pos_baru_pixel, PERSPECTIVE_MATRIX)[0][0]
                        pos_lama_nyata = cv2.perspectiveTransform(pos_lama_pixel, PERSPECTIVE_MATRIX)[0][0]

                        # Hitung jarak di dunia nyata (hanya sumbu Y)
                        jarak_nyata_meter = abs(pos_baru_nyata[1] - pos_lama_nyata[1])
                        waktu_detik = pos_baru[2] - pos_lama[2]

                        if waktu_detik > 0:
                            kecepatan_mps = jarak_nyata_meter / waktu_detik # meter per detik
                            kecepatan_kph = kecepatan_mps * 3.6 # kilometer per jam
                            
                            # Tampilkan kecepatan di frame
                            cv2.putText(
                                annotated_frame,
                                f"{kecepatan_kph:.1f} KPH",
                                (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 255), # Kuning
                                2
                            )
        else:
            annotated_frame = frame

        # Tampilkan total hitungan di layar
        cv2.putText(
            annotated_frame,
            f"Total Terhitung: {len(counted_ids)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )
        
        # Tampilkan frame
        cv2.imshow("YOLOv8 Inference - Tracking, Counting & Speed", annotated_frame)

        # Keluar jika tombol 'q' ditekan
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"Inferensi selesai. Total kendaraan terhitung: {len(counted_ids)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Skrip Inferensi YOLOv8 untuk Tracking, Counting, dan Speed")
    
    parser.add_argument(
        '--source', 
        type=str, 
        default=VIDEO_INPUT_PATH, 
        help="Path ke file video input."
    )
    parser.add_argument(
        '--weights', 
        type=str, 
        default=TRAINED_MODEL_PATH, 
        help="Path ke file model .pt yang sudah dilatih."
    )
    
    args = parser.parse_args()
    
    main(video_path=args.source, model_path=args.weights)