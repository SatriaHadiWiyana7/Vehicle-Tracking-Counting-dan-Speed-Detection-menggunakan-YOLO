import cv2
import numpy as np
import settings

# List global untuk menyimpan 4 titik yang diklik
points = []

def click_event_handler(event, x, y, flags, params):
    """
    Fungsi callback untuk menangani klik mouse.
    """
    global points, frame_copy
    
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        
        cv2.circle(frame_copy, (x, y), 5, (0, 255, 0), -1)
        
        cv2.putText(frame_copy, str(len(points)), (x+10, y-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        print(f"Titik {len(points)} ditambahkan: [{x}, {y}]")
        cv2.imshow("Kalibrasi - Klik 4 Titik", frame_copy)

        # Jika sudah 4 titik, cetak hasilnya
        if len(points) == 4:
            print("\n--- Kalibrasi Selesai ---")
            print("Salin baris berikut dan tempel ke 'SRC_POINTS' di file 'settings.py':\n")
            output_array = np.float32(points)
            print(f"SRC_POINTS = np.float32({output_array.tolist()})")
            
            print("\nAnda bisa menutup jendela ini sekarang (tekan 'q').")

def main():
    global frame_copy # variabel global
    
    print("--- Alat Bantu Kalibrasi ---")
    print(f"Membuka video dari: {settings.VIDEO_INPUT_PATH}")
    
    cap = cv2.VideoCapture(settings.VIDEO_INPUT_PATH)
    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video {settings.VIDEO_INPUT_PATH}")
        return

    # Baca frame pertama
    success, frame = cap.read()
    if not success:
        print("Error: Gagal membaca frame dari video.")
        cap.release()
        return
    
    cap.release()
    frame_copy = frame.copy()

    cv2.namedWindow("Kalibrasi - Klik 4 Titik")
    cv2.setMouseCallback("Kalibrasi - Klik 4 Titik", click_event_handler)
    
    print("\n--- Instruksi ---")
    print("Silakan klik 4 titik di jendela yang muncul.")
    print("Urutan: 1. Kiri-Atas, 2. Kanan-Atas, 3. Kiri-Bawah, 4. Kanan-Bawah")
    print("Tekan 'r' untuk mereset (mengulang).")
    print("Tekan 'q' untuk keluar.")

    while True:
        cv2.imshow("Kalibrasi - Klik 4 Titik", frame_copy)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            points.clear()
            frame_copy = frame.copy()
            print("\nTitik direset. Silakan ulangi dari awal.")
            cv2.imshow("Kalibrasi - Klik 4 Titik", frame_copy)
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()