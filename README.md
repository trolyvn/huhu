# EcomInsight – Hệ thống Phân tích & Mô phỏng Giải pháp Giảm Trả hàng TMĐT

Ứng dụng Web phân tích dữ liệu và mô phỏng ra quyết định hoàn chỉnh trên **Streamlit**, tích hợp xuyên suốt toàn bộ quy trình từ làm sạch 7 bảng giao dịch gốc đến chẩn đoán nguyên nhân, phân cụm máy học (K-Means), hệ luật giải pháp tự động, mô phỏng độ nhạy tài chính và đóng gói JSON chuẩn Schema cho trợ lý AI.

---

## 1. Cấu trúc 7 trang chức năng trên Web (`streamlit_app.py`)

| STT | Trang trên ứng dụng | Nội dung cốt lõi |
| :-: | :--- | :--- |
| **1** | **Tổng quan hệ thống & Dữ liệu** *(Phần 3)* | KPI toàn hệ thống (**1.600** đơn đã giao, **409** ca trả – **25,6%**, tổng tiền hoàn **415,1 triệu VNĐ**), xu hướng đơn giao & tỷ lệ trả theo tháng, quy trình làm sạch 7 bảng CSV gốc và tải dữ liệu sạch. |
| **2** | **4.1 Tỷ lệ trả hàng đa chiều** | Phân tích tỷ lệ trả theo 5 chiều: Phương thức thanh toán, Ngành hàng, Kênh bán, Vùng miền, Tỉnh/Thành phố (áp dụng ngưỡng tin cậy `≥ 30 đơn`). |
| **3** | **4.2 Nhóm nguyên nhân & Ngành hàng** | Quy đổi 7 lý do gốc về 4 nhóm nguyên nhân (**A, B, C, D**) gắn với bộ phận phụ trách; đối chiếu `% số ca` và `% tiền hoàn`; biểu đồ cột chồng 100% & ma trận nhiệt cơ cấu ngành hàng. |
| **4** | **4.3 Phân cụm ca trả hàng (K-Means)** | K-Means trên 8 đặc trưng (chuẩn hóa z-score + one-hot), tự động chọn `k = 4` tối ưu theo hệ số Silhouette, nhận diện Cụm 2 rủi ro tiền hoàn cao (8,6% số ca nhưng 27,7% tiền hoàn). |
| **5** | **5.1 Hệ luật giải pháp tự động** | Hệ 4 luật tự động gán giải pháp **Chính** (`≥ 40%`), **Phụ** (`30–<40%`) và **Theo luật COD** (chênh lệch `≥ 5 điểm %`), xếp hạng ưu tiên theo tiền hoàn và xuất câu đề xuất kèm KPI. |
| **6** | **5.2–5.3 Mô phỏng tài chính & Độ nhạy COD** | Mô phỏng *"Nếu... thì..."*: (1) Tiền hoàn tiết kiệm theo nhóm nguyên nhân `TK = R × e`; (2) Độ nhạy lợi ích ròng khi chuyển đơn COD sang trả trước `s × u` kèm chi phí lan tỏa `q` và khoảng tin cậy **Bootstrap 90%**. |
| **7** | **5.4 Lộ trình ưu tiên & Gói JSON AI** | Lộ trình hành động 3 đợt, danh sách **Điểm nóng** (`Vùng × Ngành × Nhóm ≥ 10 ca`) và kiểm định trực tiếp `JSON Schema` (`PASS`) để tải `ecominsight_ket_qua.json` / `ecominsight_ai.json`. |

> **Tính năng mở rộng:** Thanh bên (Sidebar) cho phép tải lên 2 tệp `orders_delivered_clean.csv` và `returns_clean.csv` mới để tự động tính toán lại toàn bộ 7 trang theo thời gian thực.

---

## 2. Cấu trúc thư mục dự án

```text
EcomInsight/
├── streamlit_app.py                  # Điểm vào chính (Entrypoint) cho Streamlit Cloud
├── data_loader.py                    # Bộ nạp, kiểm tra và cache dữ liệu dùng chung
├── p1_tong_quan.py                   # Trang 1: Tổng quan hệ thống & Dữ liệu
├── p2_ty_le_tra_hang.py              # Trang 2: 4.1 Tỷ lệ trả hàng đa chiều
├── p3_nguyen_nhan.py                 # Trang 3: 4.2 Nhóm nguyên nhân & Ngành hàng
├── p4_phan_cum.py                    # Trang 4: 4.3 Phân cụm K-Means
├── p5_giai_phap.py                   # Trang 5: 5.1 Hệ luật giải pháp tự động
├── p6_mo_phong.py                    # Trang 6: 5.2–5.3 Mô phỏng tài chính & Độ nhạy COD
├── p7_uu_tien_json.py                # Trang 7: 5.4 Lộ trình ưu tiên & Gói JSON AI
├── requirements.txt                  # Danh sách thư viện triển khai Cloud
├── .streamlit/
│   └── config.toml                   # Cấu hình giao diện Sáng/Tối chuyên nghiệp (tùy chọn)
├── lam_sach_phan_tich.py             # Pipeline Phần 3 & 4.1–4.2
├── ecominsight_phan_cum_luat.py      # Pipeline Phần 4.3 & 5.1
├── mo_phong.py                       # Pipeline Phần 5.2–5.4 & JSON Schema
├── Tong_hop.py                       # Script chạy lại toàn bộ pipeline & kiểm thử
├── test_phan_cum.py                  # Kiểm thử đối chiếu số liệu Phần 4.3 & 5.1
├── test_mo_phong.py                  # Kiểm thử đối chiếu số liệu Phần 5.2–5.4
├── test_streamlit_app.py             # Kiểm thử tự động toàn bộ 7 trang Web (AppTest)
└── *.csv / *.json                    # 7 bảng dữ liệu gốc, bảng sạch & kết quả chuẩn
```

---

## 3. Hướng dẫn chạy trên máy cá nhân (Local)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tùy chọn) Chạy lại toàn bộ pipeline xử lý dữ liệu và kiểm thử đối chiếu
python Tong_hop.py
python test_streamlit_app.py

# 3. Khởi chạy ứng dụng Web hoàn chỉnh
streamlit run streamlit_app.py
```

---

## 4. Hướng dẫn đưa lên GitHub và triển khai lên Streamlit Community Cloud

### Bước 1: Đưa thư mục này lên GitHub
Mở Terminal (hoặc PowerShell) ngay tại thư mục `EcomInsight` và chạy:

```bash
git init
git add .
git commit -m "Initial commit: Ung dung Web EcomInsight hoan chinh tren Streamlit"
git branch -M main
git remote add origin https://github.com/<TEN_GITHUB_CUA_BAN>/<TEN_REPO>.git
git push -u origin main
```

### Bước 2: Triển khai miễn phí lên Streamlit Community Cloud
1. Truy cập https://share.streamlit.io và đăng nhập bằng tài khoản **GitHub**.
2. Nhấn nút **Create app** (hoặc **New app**) → chọn **Yup, I have an app**.
3. Điền thông tin kết nối:
   - **Repository**: `<TEN_GITHUB_CUA_BAN>/<TEN_REPO>`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
4. Nhấn **Deploy!**. Streamlit Cloud sẽ tự động đọc `requirements.txt`, cấu hình `.streamlit/config.toml` và xuất bản trang Web công khai sau khoảng 1–2 phút.
