import numpy as np
import cv2

# --- Path Konfigurasi ---
CONFIG_DATASET_PATH = "../config/dataset.yaml"
TRAINED_MODEL_PATH = "../trained_models/vehicle_detector_v1_best.pt"
VIDEO_INPUT_PATH = "../data/input_media/sample_video_1.mp4"

# --- Konfigurasi Garis Hitung ---
COUNTING_LINE_Y = 400

# --- Konfigurasi Estimasi Kecepatan (KALIBRASI) ---
SRC_POINTS = np.float32([
    [580, 460], 
    [700, 460], 
    [200, 700],
    [900, 700]
])

# Ini adalah 4 titik di dunia nyata
LANE_WIDTH_METERS = 3.7
VIEW_LENGTH_METERS = 10 

DST_POINTS = np.float32([
    [0, 0],
    [LANE_WIDTH_METERS, 0],
    [0, VIEW_LENGTH_METERS],
    [LANE_WIDTH_METERS, VIEW_LENGTH_METERS]
])

try:
    PERSPECTIVE_MATRIX = cv2.getPerspectiveTransform(SRC_POINTS, DST_POINTS)
except Exception as e:
    print(f"Peringatan: Gagal menghitung matriks perspektif. Error: {e}")
    print("Pastikan 4 titik di SRC_POINTS tidak kolinier (dalam satu garis lurus).")
    PERSPECTIVE_MATRIX = None