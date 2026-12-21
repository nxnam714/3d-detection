# 3D Object Detection trên nuScenes — Đồ Án / Thực Tập 6 Tín Chỉ (HCMUT)

Kho mã nguồn thực hiện đề tài **Phát hiện vật thể 3D (3D Object Detection)** trên bộ dữ liệu **nuScenes**, được thiết kế bám sát 3 trụ cột kiến thức (**Linear Algebra**, **Image & Point Cloud Processing**, **Deep Learning**) và tối ưu hóa chuyên biệt cho hạ tầng **Google One / Google AI Pro (5 TB Drive + ~200 Colab Compute Units)**.

---

## 1. Cấu trúc Thư mục

```text
.
├── configs/
│   └── experiment_matrix.yaml             # Ma trận thực nghiệm 3 mô hình & 3 Ablation studies
├── src/
│   ├── geometry/
│   │   ├── transforms.py                  # Linear Algebra: Quaternion -> SO(3), ma trận đồng nhất SE(3), bù Ego-motion đa khung (Multi-sweep)
│   │   └── projection.py                  # Phép chiếu 3D->2D Camera, tạo 8 đỉnh 3D Box, cập nhật ma trận nội K' = A_aug * K khi biến đổi ảnh
│   ├── visualization/
│   │   └── render_360.py                  # Ghép khung hình 6 Cameras 360° + Bản đồ Bird's-Eye View (BEV) + Vector vận tốc & Xuất video .mp4
│   └── data_utils/
│       ├── fast_tar_packer.py             # Đóng gói dữ liệu .tar không nén trên 5 TB Drive để bung ra SSD /content/ của Colab trong ~3 phút
│       └── scene_weather_split.py         # Tách tập Validation theo điều kiện Ngày / Đêm / Mưa phục vụ phân tích chuyên sâu Tuần 3-4
├── scripts/
│   └── demo_week1_mini.py                 # CLI chạy kiểm chứng toàn bộ toán học tọa độ & xuất ảnh 360° trên nuScenes v1.0-mini
├── notebooks/
│   ├── 01_Data_Prep_5TB_Drive_CPU.ipynb   # [Colab CPU ~1 CCU] Tải nuScenes về 5 TB Drive, đóng gói fast .tar & tạo file .pkl
│   ├── 02_Week1_Geometry_EDA_Mini.ipynb   # [Local / Free T4] Minh họa từng bước Linear Algebra, Multi-sweep LiDAR & Image Processing
│   └── 03_Train_Eval_MMDet3D_Pro.ipynb    # [Colab L4/A100] Bung .tar ra SSD, train FP16, lưu checkpoint sang Drive, tự động runtime.unassign()
└── tests/
    └── test_geometry_and_projection.py    # Unit tests kiểm chứng độ chính xác toán học của SE(3), Quaternion, Multi-sweep & Phép chiếu 3D->2D
```

---

## 2. Quy trình Phối hợp Máy Local $\leftrightarrow$ 5 TB Google Drive $\leftrightarrow$ Colab Pro

1. **Phát triển & Kiểm thử Toán học tại Máy Local (Tốn 0 CCU):**
   ```bash
   pip install -r requirements.txt
   pytest tests/ -v
   ```
   Sau khi tải `v1.0-mini` (~4 GB) vào `./data/nuscenes`, chạy ngay script trực quan hóa 6 góc Camera + BEV:
   ```bash
   python3 scripts/demo_week1_mini.py --dataroot ./data/nuscenes --version v1.0-mini --out-dir ./outputs/week1
   ```
2. **Chuẩn bị Dữ liệu 100% `v1.0-trainval` trên Colab CPU (`notebooks/01_Data_Prep_5TB_Drive_CPU.ipynb`):**
   - Luôn chọn **CPU Runtime** (~0.07–0.1 CCU/giờ) khi tải dữ liệu, đóng gói `.tar` và sinh `infos.pkl`.
   - Đóng gói sẵn thành 2 file `.tar` không nén (`nuscenes_lidar_full.tar` ~85 GB và `nuscenes_multimodal_keyframes.tar` ~75 GB) trên 5 TB Drive để mỗi phiên GPU chỉ mất **~3 phút** copy/bung thẳng vào ổ cứng SSD NVMe `/content/` của máy ảo Colab.
3. **Huấn luyện với Background Execution (`notebooks/03_Train_Eval_MMDet3D_Pro.ipynb`):**
   - Dùng **L4 GPU** cho `PointPillars` & Ablation studies; dùng **A100 GPU** cho `CenterPoint` / `BEVFusion`.
   - Mọi phiên train đều lưu checkpoint mỗi epoch trực tiếp về `/content/drive/MyDrive/HCMUT_3DDet/work_dirs/` và gọi `runtime.unassign()` ngay ở dòng cuối cùng để bảo vệ tối đa ngân sách 200 CCUs.
