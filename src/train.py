import argparse
from ultralytics import YOLO

def main(args):
    """
    Fungsi utama untuk melatih model YOLO.
    """
    print("Memulai proses training...")
    
    # Load model pre-trained
    try:
        model = YOLO(args.model)
        print(f"Berhasil memuat base model: {args.model}")
    except Exception as e:
        print(f"Error memuat base model: {e}")
        return

    # Mulai Training
    try:
        print(f"Menggunakan file konfigurasi data: {args.config}")
        results = model.train(
            data=args.config,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            name=args.name,
            project="../runs/detect"
        )
        print("Training selesai.")
        
        # Validasi model setelah training
        print("Menjalankan validasi...")
        results = model.val()
        print("Validasi selesai.")
        
        print("\nModel terbaik Anda disimpan di:")
        print(f"../runs/detect/{args.name}/weights/best.pt")
        print("\nJangan lupa salin file 'best.pt' ke folder '/trained_models/'")

    except Exception as e:
        print(f"Error selama training: {e}")

if __name__ == "__main__":
    # Setup argparse untuk menerima argumen dari command line
    parser = argparse.ArgumentParser(description="Skrip Training YOLOv8")
    
    parser.add_argument(
        '--config', 
        type=str, 
        default='../config/dataset.yaml', 
        help="Path ke file data.yaml."
    )
    parser.add_argument(
        '--model', 
        type=str, 
        default='yolov8n.pt', 
        help="Model dasar yang digunakan (misal: yolov8n.pt, yolov8s.pt)."
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=50, 
        help="Jumlah epoch training."
    )
    parser.add_argument(
        '--batch', 
        type=int, 
        default=8, 
        help="Ukuran batch (sesuaikan dengan VRAM GPU Anda)."
    )
    parser.add_argument(
        '--imgsz', 
        type=int, 
        default=640, 
        help="Ukuran gambar input."
    )
    parser.add_argument(
        '--name', 
        type=str, 
        default='vehicle_detector_run', 
        help="Nama folder hasil training di 'runs/detect/'."
    )
    
    args = parser.parse_args()
    main(args)