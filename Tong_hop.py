import subprocess
import sys

def run_cmd(cmd, desc):
    print(f"\n{'='*60}")
    print(f"ĐANG CHẠY: {desc}")
    print(f"Lệnh: {' '.join(cmd)}")
    print(f"{'='*60}")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"\n[LỖI] Dừng chương trình tại bước: {desc}")
        sys.exit(res.returncode)

if __name__ == "__main__":
    py = sys.executable

    # 1. Làm sạch & Phân tích 4.1 - 4.2 (Diễm + Triều Ân)
    run_cmd([py, "lam_sach_phan_tich.py"], "PHẦN 3 & 4.1-4.2: Làm sạch 7 bảng & Phân tích nguyên nhân")

    # 2. Phân cụm K-Means & Luật giải pháp 4.3 - 5.1 (Tường Vy) - xuất thẳng ra thư mục hiện tại (.)
    run_cmd([py, "ecominsight_phan_cum_luat.py", "--data", ".", "--out", "."], "PHẦN 4.3 & 5.1: Phân cụm K-Means & Hệ luật giải pháp")

    # 3. Kiểm thử đối chiếu Phần 4.3 - 5.1
    run_cmd([py, "test_phan_cum.py"], "KIỂM THỬ 1: Đối chiếu kết quả phân cụm & luật giải pháp")

    # 4. Mô phỏng tài chính, độ nhạy COD & Đóng gói JSON 5.2 - 5.4 (Kim Khuê)
    run_cmd([py, "mo_phong.py"], "PHẦN 5.2 - 5.4: Mô phỏng tiết kiệm, COD & Kiểm định JSON Schema")

    # 5. Kiểm thử đối chiếu Phần 5.2 - 5.4
    run_cmd([py, "test_mo_phong.py"], "KIỂM THỬ 2: Đối chiếu kết quả mô phỏng")

    print("\n" + "*"*60)
    print("THÀNH CÔNG 100%! TOÀN BỘ PIPELINE ECOMINSIGHT ĐÃ CHẠY XONG & PASS KIỂM THỬ.")
    print("File JSON chuẩn bàn giao cho AI: ecominsight_ket_qua.json")
    print("Để mở giao diện Web demo cho thầy, chạy lệnh: streamlit run web_mo_phong.py")
    print("*"*60)