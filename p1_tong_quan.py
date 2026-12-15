"""Trang 1 – Tổng quan hệ thống & Quy trình làm sạch 7 bảng dữ liệu gốc (Phần 3)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data_loader import (
    fmt_int,
    fmt_num,
    fmt_pct,
    fmt_trieu,
    get_active_data,
    get_raw_tables_info,
    read_raw_table_preview,
)

st.caption(
    "Tổng hợp bức tranh trả hàng toàn hệ thống, xu hướng biến động theo tháng và quy trình "
    "làm sạch – đối soát từ 7 bảng dữ liệu giao dịch gốc."
)

bundle, is_custom = get_active_data()
don = bundle["don"]
tra = bundle["tra"]
ca_mp = bundle["ca_mp"]

so_don = len(don)
so_ca = len(ca_mp)
ty_le_tra = so_ca / max(so_don, 1) * 100
tong_hoan = float(ca_mp["refund_amount_clean"].sum())
hoan_tb_ca = tong_hoan / max(so_ca, 1)
don_cod = int((don["payment_method"].astype(str).str.upper() == "COD").sum())
ty_le_cod = don_cod / max(so_don, 1) * 100
doanh_thu_giao = float(don["gia_tri_don"].sum())
ty_le_hoan_dt = tong_hoan / max(doanh_thu_giao, 1) * 100

# --- Hàng KPI tổng quan ---
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Đơn hàng đã giao",
    fmt_int(so_don),
    f"COD chiếm {fmt_pct(ty_le_cod)}",
    delta_color="off",
    border=True,
)
k2.metric(
    "Số ca trả hàng hợp lệ",
    fmt_int(so_ca),
    f"Tỷ lệ trả {fmt_pct(ty_le_tra)}",
    delta_color="inverse",
    border=True,
)
k3.metric(
    "Tổng giá trị tiền hoàn",
    f"{fmt_trieu(tong_hoan)} VNĐ",
    f"{fmt_pct(ty_le_hoan_dt)} giá trị đơn giao",
    delta_color="inverse",
    border=True,
)
k4.metric(
    "Tiền hoàn trung bình / ca",
    f"{fmt_num(hoan_tb_ca / 1e3, 0)} nghìn ₫",
    f"Trên {don['category'].nunique()} ngành hàng",
    delta_color="off",
    border=True,
)

# --- Biểu đồ xu hướng tháng & Tóm tắt 4 nhóm nguyên nhân ---
col_left, col_right = st.columns([3, 2])

with col_left:
    with st.container(border=True):
        st.subheader("Diễn biến đơn giao và tỷ lệ trả theo tháng")
        if "thang_dat" in don.columns and don["thang_dat"].notna().any():
            theo_thang = (
                don.groupby("thang_dat", as_index=False)
                .agg(
                    so_don_giao=("order_id", "count"),
                    so_don_tra=("is_returned", "sum"),
                )
                .sort_values("thang_dat")
            )
            theo_thang["ty_le_tra_pct"] = (
                theo_thang["so_don_tra"] / theo_thang["so_don_giao"] * 100
            ).round(1)

            base_m = alt.Chart(theo_thang).encode(
                x=alt.X("thang_dat:N", title="Tháng đặt hàng", axis=alt.Axis(labelAngle=-45))
            )
            bars = base_m.mark_bar(opacity=0.85, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                y=alt.Y("so_don_giao:Q", title="Số đơn đã giao"),
                tooltip=[
                    alt.Tooltip("thang_dat:N", title="Tháng"),
                    alt.Tooltip("so_don_giao:Q", title="Số đơn giao", format=","),
                    alt.Tooltip("so_don_tra:Q", title="Số ca trả", format=","),
                    alt.Tooltip("ty_le_tra_pct:Q", title="Tỷ lệ trả (%)", format=".1f"),
                ],
            )
            line = base_m.mark_line(color="#DC2626", strokeWidth=2.5, point=True).encode(
                y=alt.Y("ty_le_tra_pct:Q", title="Tỷ lệ trả (%)"),
                tooltip=[
                    alt.Tooltip("thang_dat:N", title="Tháng"),
                    alt.Tooltip("ty_le_tra_pct:Q", title="Tỷ lệ trả (%)", format=".1f"),
                ],
            )
            chart_m = alt.layer(bars, line).resolve_scale(y="independent").properties(height=310)
            st.altair_chart(
                chart_m,
                alt="Biểu đồ kết hợp số đơn đã giao và tỷ lệ trả hàng theo từng tháng",
            )
        else:
            st.info("Bộ dữ liệu hiện tại không có trường ngày đặt hàng để vẽ xu hướng tháng.", title="Thiếu cột thời gian")

with col_right:
    with st.container(border=True):
        st.subheader("Cơ cấu tiền hoàn theo 4 nhóm nguyên nhân")
        nhom_sum = (
            ca_mp.groupby("nhom_day_du", as_index=False)
            .agg(
                so_ca=("order_id", "count"),
                tien_hoan_trieu=("refund_amount_clean", lambda s: round(float(s.sum()) / 1e6, 1)),
            )
            .sort_values("tien_hoan_trieu", ascending=False)
        )
        nhom_sum["ty_trong_tien"] = (
            nhom_sum["tien_hoan_trieu"] / max(nhom_sum["tien_hoan_trieu"].sum(), 1e-9) * 100
        ).round(1)

        chart_nhom = (
            alt.Chart(nhom_sum)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("tien_hoan_trieu:Q", title="Tiền hoàn (triệu VNĐ)"),
                y=alt.Y("nhom_day_du:N", sort="-x", title=None),
                color=alt.Color("nhom_day_du:N", legend=None),
                tooltip=[
                    alt.Tooltip("nhom_day_du:N", title="Nhóm nguyên nhân"),
                    alt.Tooltip("so_ca:Q", title="Số ca trả", format=","),
                    alt.Tooltip("tien_hoan_trieu:Q", title="Tiền hoàn (triệu VNĐ)", format=".1f"),
                    alt.Tooltip("ty_trong_tien:Q", title="Tỷ trọng tiền (%)", format=".1f"),
                ],
            )
            .properties(height=310)
        )
        st.altair_chart(
            chart_nhom,
            alt="Tiền hoàn theo 4 nhóm nguyên nhân, cao nhất là nhóm C Chất lượng và vận chuyển",
        )

# --- Quy trình làm sạch dữ liệu (Phần 3) ---
with st.container(border=True):
    st.subheader("Quy trình làm sạch và ghép nối 7 bảng dữ liệu gốc (Phần 3)")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("**:material/filter_alt: 1. Khử trùng & chuẩn hóa bảng trả hàng**")
        st.caption(
            "Từ 2.000 dòng `returns.csv` thô: chuẩn hóa thời gian `return_date`, sắp xếp theo thời điểm "
            "trả sớm nhất và loại bỏ bản ghi trùng `order_id`, giữ lại 409 đơn trả duy nhất."
        )
    with s2:
        st.markdown("**:material/calculate: 2. Đối soát số lượng & tiền hoàn thực**")
        st.caption(
            "Giới hạn số lượng trả không vượt số lượng đặt (`min(return_quantity, quantity)`) và tính lại "
            "`refund_amount_clean` theo đơn giá thực thu sau khi trừ chiết khấu `discount_amount`."
        )
    with s3:
        st.markdown("**:material/verified: 3. Ghép nối 7 bảng & lọc đơn đã giao**")
        st.caption(
            "Kết nối `orders`, `order_items`, `products`, `customers`, `geography`, `shipments`, `returns` "
            "và lọc các đơn đã giao thực tế (`1.600` đơn), gán cờ `is_returned` đồng nhất."
        )

    raw_info = get_raw_tables_info()
    st.dataframe(
        raw_info,
        hide_index=True,
        column_config={
            "Số dòng": st.column_config.NumberColumn("Số dòng", format="%d"),
            "Số cột": st.column_config.NumberColumn("Số cột", format="%d"),
        },
        alt="Danh sách 7 bảng dữ liệu gốc của hệ thống EcomInsight",
    )

# --- Xem trước & tải dữ liệu sạch ---
with st.container(border=True):
    st.subheader("Tra cứu và tải xuống dữ liệu")
    chon_bang = st.segmented_control(
        "Chọn bảng dữ liệu cần xem trước (50 dòng đầu)",
        options=[
            "Đơn đã giao sạch (1.600 dòng)",
            "Ca trả hàng sạch (409 dòng)",
            "7 bảng gốc",
        ],
        default="Đơn đã giao sạch (1.600 dòng)",
        key="p1_table_choice",
    )

    if chon_bang == "Ca trả hàng sạch (409 dòng)":
        st.dataframe(tra.head(50), hide_index=True, alt="Xem trước 50 dòng đầu bảng ca trả hàng đã làm sạch")
    elif chon_bang == "7 bảng gốc":
        ten_goc = st.selectbox(
            "Chọn tệp CSV gốc",
            options=[r["Tên tệp"] for _, r in raw_info.iterrows()],
            key="p1_raw_file",
        )
        df_prev = read_raw_table_preview(ten_goc, 50)
        st.dataframe(df_prev, hide_index=True, alt=f"Xem trước 50 dòng đầu tệp {ten_goc}")
    else:
        st.dataframe(don.head(50), hide_index=True, alt="Xem trước 50 dòng đầu bảng đơn hàng đã giao sạch")

    d1, d2 = st.columns(2)
    d1.download_button(
        "Tải orders_delivered_clean.csv",
        data=don.to_csv(index=False).encode("utf-8-sig"),
        file_name="orders_delivered_clean.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    d2.download_button(
        "Tải returns_clean.csv",
        data=tra.to_csv(index=False).encode("utf-8-sig"),
        file_name="returns_clean.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
