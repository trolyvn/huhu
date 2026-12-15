"""Kiểm thử tự động toàn bộ 7 trang của ứng dụng Web EcomInsight bằng Streamlit AppTest."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest

PAGES = [
    ("Trang 1 - Tổng quan", None),
    ("Trang 2 - Tỷ lệ trả hàng", "p2_ty_le_tra_hang.py"),
    ("Trang 3 - Nguyên nhân", "p3_nguyen_nhan.py"),
    ("Trang 4 - Phân cụm K-Means", "p4_phan_cum.py"),
    ("Trang 5 - Luật giải pháp", "p5_giai_phap.py"),
    ("Trang 6 - Mô phỏng tài chính", "p6_mo_phong.py"),
    ("Trang 7 - Lộ trình & JSON", "p7_uu_tien_json.py"),
]


def main() -> None:
    at = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    assert not at.exception, f"Lỗi tại Trang 1: {at.exception}"
    assert len(at.metric) >= 4, "Trang 1 phải hiển thị tối thiểu 4 thẻ KPI tổng quan"
    print("[PASS] Trang 1 - Tổng quan hệ thống & Dữ liệu")

    for ten, path in PAGES[1:]:
        at.switch_page(path).run()
        assert not at.exception, f"Lỗi tại {ten}: {at.exception}"
        print(f"[PASS] {ten}")

    print("\nTẤT CẢ 7 TRANG STREAMLIT ĐỀU CHẠY THÀNH CÔNG, KHÔNG CÓ LỖI!")


if __name__ == "__main__":
    main()
