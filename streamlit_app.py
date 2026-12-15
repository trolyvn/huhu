"""EcomInsight – Hệ thống phân tích nguyên nhân, phân cụm và mô phỏng giải pháp giảm trả hàng TMĐT.

Điểm vào chính cho triển khai GitHub & Streamlit Community Cloud:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from data_loader import fmt_int, fmt_pct, fmt_trieu, get_active_data

st.set_page_config(
    page_title="EcomInsight – Phân tích & Mô phỏng Trả hàng TMĐT",
    page_icon=":material/analytics:",
    layout="wide",
)

if "uploaded_don_bytes" not in st.session_state:
    st.session_state.uploaded_don_bytes = None
if "uploaded_tra_bytes" not in st.session_state:
    st.session_state.uploaded_tra_bytes = None

pages = {
    "Tổng quan & Dữ liệu": [
        st.Page(
            "p1_tong_quan.py",
            title="Tổng quan hệ thống & Dữ liệu",
            icon=":material/dashboard:",
            url_path="tong-quan",
            help=(
                "Bức tranh toàn cảnh 1.600 đơn giao và 409 ca trả hàng, xu hướng theo tháng "
                "và quy trình làm sạch từ 7 bảng dữ liệu gốc."
            ),
        ),
    ],
    "Phân tích & Chẩn đoán (Phần 4)": [
        st.Page(
            "p2_ty_le_tra_hang.py",
            title="4.1 Tỷ lệ trả hàng đa chiều",
            icon=":material/analytics:",
            url_path="ty-le-tra-hang",
            help=(
                "So sánh tỷ lệ trả hàng theo phương thức thanh toán, ngành hàng, kênh bán, "
                "vùng miền và tỉnh/thành phố (áp dụng ngưỡng tin cậy tối thiểu 30 đơn)."
            ),
        ),
        st.Page(
            "p3_nguyen_nhan.py",
            title="4.2 Nhóm nguyên nhân & Ngành hàng",
            icon=":material/pie_chart:",
            url_path="nguyen-nhan-tra-hang",
            help=(
                "Quy đổi 7 lý do trả hàng về 4 nhóm nguyên nhân gốc rễ (A, B, C, D), đối chiếu "
                "tỷ trọng số ca so với tiền hoàn và cơ cấu theo từng ngành hàng."
            ),
        ),
        st.Page(
            "p4_phan_cum.py",
            title="4.3 Phân cụm ca trả hàng (K-Means)",
            icon=":material/hub:",
            url_path="phan-cum-kmeans",
            help=(
                "Phân cụm K-Means trên 8 đặc trưng, chọn số cụm tối ưu theo hệ số Silhouette "
                "và nhận diện cụm rủi ro tiền hoàn cao."
            ),
        ),
    ],
    "Giải pháp & Mô phỏng (Phần 5)": [
        st.Page(
            "p5_giai_phap.py",
            title="5.1 Hệ luật giải pháp tự động",
            icon=":material/lightbulb:",
            url_path="luat-giai-phap",
            help=(
                "Hệ 4 luật tự động gán giải pháp Chính, Phụ và Luật COD cho từng ngành hàng, "
                "xếp hạng theo tiền hoàn và sinh câu đề xuất kèm KPI."
            ),
        ),
        st.Page(
            "p6_mo_phong.py",
            title="5.2–5.3 Mô phỏng tài chính & Độ nhạy COD",
            icon=":material/calculate:",
            url_path="mo-phong-tai-chinh",
            help=(
                "Mô phỏng 'Nếu... thì...' ước tính tiền hoàn tiết kiệm theo nhóm nguyên nhân "
                "và phân tích độ nhạy chuyển đổi COD sang trả trước kèm Bootstrap 90%."
            ),
        ),
        st.Page(
            "p7_uu_tien_json.py",
            title="5.4 Lộ trình ưu tiên & Gói JSON AI",
            icon=":material/rocket_launch:",
            url_path="lo-trinh-va-json",
            help=(
                "Xếp thứ tự ưu tiên triển khai 3 đợt, nhận diện điểm nóng Vùng × Ngành × Nhóm "
                "và kiểm định/tải gói JSON chuẩn Schema bàn giao cho hệ thống AI."
            ),
        ),
    ],
}

page = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    try:
        data_bundle, is_custom = get_active_data()
        don_df = data_bundle["don"]
        ca_df = data_bundle["ca_mp"]
        so_don = len(don_df)
        so_ca = len(ca_df)
        ty_le = so_ca / max(so_don, 1) * 100
        tong_hoan = float(ca_df["refund_amount_clean"].sum())

        with st.container(border=True):
            st.markdown("**Nguồn dữ liệu đang dùng**")
            if is_custom:
                st.caption(":material/upload_file: Bộ CSV tùy chỉnh do người dùng tải lên")
            else:
                st.caption(":material/verified: Bộ dữ liệu chuẩn EcomInsight")
            st.caption(
                f"**{fmt_int(so_don)}** đơn giao · **{fmt_int(so_ca)}** ca trả "
                f"(**{fmt_pct(ty_le)}**) · **{fmt_trieu(tong_hoan)}** VNĐ"
            )

        with st.expander("Đổi bộ dữ liệu CSV", icon=":material/upload_file:"):
            st.caption("Tải lên 2 tệp sạch cùng cấu trúc để chạy lại toàn bộ 7 trang:")
            f_don = st.file_uploader("1. orders_delivered_clean.csv", type="csv", key="up_don")
            f_tra = st.file_uploader("2. returns_clean.csv", type="csv", key="up_tra")
            if f_don is not None and f_tra is not None:
                if st.button("Áp dụng dữ liệu tải lên", type="primary", icon=":material/check_circle:", width="stretch"):
                    st.session_state.uploaded_don_bytes = f_don.getvalue()
                    st.session_state.uploaded_tra_bytes = f_tra.getvalue()
                    st.rerun()
            if is_custom:
                if st.button("Khôi phục dữ liệu mặc định", icon=":material/refresh:", width="stretch"):
                    st.session_state.uploaded_don_bytes = None
                    st.session_state.uploaded_tra_bytes = None
                    st.rerun()
    except Exception as exc:
        st.error(f"Lỗi nạp dữ liệu: {exc}", title="Không thể đọc dữ liệu")
        if st.button("Khôi phục dữ liệu mặc định", icon=":material/refresh:", width="stretch"):
            st.session_state.uploaded_don_bytes = None
            st.session_state.uploaded_tra_bytes = None
            st.rerun()
        st.stop()

st.title(page.title, icon=page.icon)
page.run()
