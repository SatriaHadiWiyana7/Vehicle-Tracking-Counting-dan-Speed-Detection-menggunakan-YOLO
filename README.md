# VeloTrack: Sistem Pelacakan, Penghitungan, dan Estimasi Kecepatan Kendaraan

Ini adalah proyek Visi Komputer *end-to-end* yang menggunakan **YOLOv8** dan **OpenCV** untuk menganalisis video lalu lintas. Sistem ini tidak hanya mendeteksi kendaraan, tetapi juga melacaknya secara individual untuk melakukan dua fungsi utama: menghitung jumlah kendaraan dan mengestimasi kecepatannya secara *real-time*.

---

## ✨ Fitur Utama

* **🎯 Deteksi & Pelacakan Objek:** Menggunakan model YOLOv8 yang telah dilatih khusus untuk mendeteksi kendaraan. Setiap kendaraan yang terdeteksi diberi ID unik yang persisten selama terlihat di layar.
* **📊 Penghitungan Kendaraan:** Secara otomatis menghitung setiap kendaraan yang melewati "garis hitung" virtual yang telah ditentukan dalam video.
* **⚡ Estimasi Kecepatan:** Mengukur kecepatan kendaraan (dalam KPH) menggunakan kalibrasi *Perspective Transform*. Sistem memetakan pergerakan piksel di layar 2D ke pergerakan meter di dunia nyata 3D.

---

## 🛠️ Teknologi yang Digunakan

* **Python 3.10+**
* **Ultralytics YOLOv8:** Framework utama untuk deteksi dan pelacakan objek.
* **OpenCV:** Digunakan untuk semua pemrosesan video, penggambaran (bounding box, teks), dan kalkulasi *Perspective Transform* untuk kalibrasi.
* **NumPy:** Untuk operasi numerik dan matriks yang efisien, terutama untuk kalibrasi.
* **Jupyter Notebook:** Digunakan untuk eksplorasi data dan sebagai alat bantu interaktif untuk kalibrasi.

---

## 🚀 Instalasi dan Setup

Ikuti langkah-langkah ini untuk menjalankan proyek di komputer lokal Anda.

### 1. Clone Repositori
Pertama, dapatkan salinan proyek ini ke mesin Anda.
```bash
git clone [https://github.com/NAMA_ANDA/NAMA_REPO_ANDA.git](https://github.com/SatriaHadiWiyana7/Vehicle-Tracking-Counting-dan-Speed-Detection-menggunakan-YOLO.git)
cd NAMA_REPO_ANDA

# Buat venv (hanya perlu melakukan ini sekali)
python -m venv venv

# Aktifkan venv (Lakukan ini setiap kali Anda membuka terminal baru)
# Di Windows (CMD / Powershell):
.\venv\Scripts\activate

# Di macOS / Linux (Bash):
source venv/bin/activate

#Install Semua Dependensi
pip install -r requirements.txt

# Jalankan Alat Kalibrasi
python src/calibration_tool.py

# Jalankan Training
python src/train.py