"""Trang 2 – Phân tích tỷ lệ trả hàng đa chiều (Phần 4.1)."""
from __future__ import annotations

import altair as alt
import streamlit as st

from data_loader import fmt_int, fmt_pct, get_active_data, phan_tich_ty_le_tra

st.caption(
    "Đối chiếu tỷ lệ trả hàng theo 5 chiều vận hành (Thanh toán, Ngành hàng, Kênh bán, Vùng miền, "
    "Tỉnh/Thành phố). Chỉ kết luận trên các nhóm có tối thiểu 30 đơn giao để đảm bảo độ tin cậy thống kê."
)

bundle, _ = get_active_data()
don = bundle["don"]

CHIEU_PHAN_TICH = {
    "Phương thức thanh toán": "payment_method",
    "Ngành hàng": "category",
    "Kênh bán hàng": "order_source",
    "Vùng miền": "region",
    "Tỉnh / Thành phố": "city_geo",
}

# --- Bộ lọc phạm vi ---
with st.container(border=True):
    f1, f2, f3 = st.columns([2, 2, 1])
    vung_chon = f1.multiselect(
        "Lọc theo vùng miền",
        options=sorted(don["region"].dropna().unique()),
        default=sorted(don["region"].dropna().unique()),
        key="p2_regions",
    )
    nganh_chon = f2.multiselect(
        "Lọc theo ngành hàng",
        options=sorted(don["category"].dropna().unique()),
        default=sorted(don["category"].dropna().unique()),
        key="p2_categories",
    )
    min_don = f3.number_input(
        "Ngưỡng đơn tối thiểu",
        min_value=1,
        max_value=200,
        value=30,
        step=5,
        help="Mặc định 30 đơn theo thuyết minh mục 4.1 để tránh sai lệch mẫu nhỏ.",
        key="p2_min_orders",
    )

df_loc = don[don["region"].isin(vung_chon) & don["category"].isin(nganh_chon)].copy()

if df_loc.empty:
    st.warning("Không có đơn hàng nào khớp với bộ lọc hiện tại. Vui lòng chọn ít nhất một vùng và một ngành hàng.", title="Phạm vi rỗng")
    st.stop()

so_don_loc = len(df_loc)
so_tra_loc = int(df_loc["is_returned"].sum())
ty_le_tb = so_tra_loc / max(so_don_loc, 1) * 100

cod_mask = df_loc["payment_method"].astype(str).str.upper() == "COD"
p_cod = df_loc.loc[cod_mask, "is_returned"].mean() * 100 if cod_mask.any() else 0.0
p_tt = df_loc.loc[~cod_mask, "is_returned"].mean() * 100 if (~cod_mask).any() else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Số đơn giao (trong bộ lọc)", fmt_int(so_don_loc), border=True)
m2.metric("Số đơn bị trả", fmt_int(so_tra_loc), f"Tỷ lệ chung {fmt_pct(ty_le_tb)}", delta_color="inverse", border=True)
m3.metric("Tỷ lệ trả đơn COD", fmt_pct(p_cod), f"Cao hơn trả trước {fmt_pct(p_cod - p_tt)}", delta_color="inverse", border=True)
m4.metric("Tỷ lệ trả đơn trả trước", fmt_pct(p_tt), "MoMo, VNPay, ZaloPay, Thẻ, CK", delta_color="off", border=True)

# --- Chọn chiều phân tích chính ---
chieu_ten = st.segmented_control(
    "Chiều phân tích chi tiết",
    options=list(CHIEU_PHAN_TICH.keys()),
    default="Phương thức thanh toán",
    key="p2_dimension",
) or "Phương thức thanh toán"

col_key = CHIEU_PHAN_TICH[chieu_ten]
bang_kq = phan_tich_ty_le_tra(df_loc, col_key, min_don=int(min_don))

if bang_kq.empty:
    st.warning(
        f"Không có nhóm nào thuộc chiều '{chieu_ten}' đạt từ {min_don} đơn giao trở lên trong phạm vi lọc.",
        title="Không đủ cỡ mẫu",
    )
else:
    cao_nhat = bang_kq.iloc[0]
    thap_nhat = bang_kq.iloc[-1]
    st.info(
        f"Trong chiều **{chieu_ten}** (ngưỡng ≥ {min_don} đơn), nhóm có tỷ lệ trả cao nhất là "
        f"**{cao_nhat['nhom_phan_tich']}** (**{fmt_pct(cao_nhat['ty_le_tra_pct'])}**, "
        f"{fmt_int(cao_nhat['so_don_tra'])}/{fmt_int(cao_nhat['so_don_giao'])} đơn) và thấp nhất là "
        f"**{thap_nhat['nhom_phan_tich']}** (**{fmt_pct(thap_nhat['ty_le_tra_pct'])}**).",
        title="Điểm nhấn chẩn đoán 4.1",
        icon=":material/analytics:",
    )

    c_chart, c_table = st.columns([3, 2])

    with c_chart:
        with st.container(border=True):
            st.subheader(f"Tỷ lệ trả hàng theo {chieu_ten.lower()}")
            bars = (
                alt.Chart(bang_kq)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("ty_le_tra_pct:Q", title="Tỷ lệ trả hàng (%)"),
                    y=alt.Y("nhom_phan_tich:N", sort="-x", title=chieu_ten),
                    tooltip=[
                        alt.Tooltip("nhom_phan_tich:N", title=chieu_ten),
                        alt.Tooltip("so_don_giao:Q", title="Số đơn giao", format=","),
                        alt.Tooltip("so_don_tra:Q", title="Số đơn trả", format=","),
                        alt.Tooltip("ty_le_tra_pct:Q", title="Tỷ lệ trả (%)", format=".1f"),
                    ],
                )
            )
            rule = (
                alt.Chart(bang_kq)
                .mark_rule(color="#DC2626", strokeDash=[5, 4], strokeWidth=2)
                .encode(x=alt.datum(round(ty_le_tb, 1)))
            )
            chart_41 = (bars + rule).properties(height=max(260, len(bang_kq) * 36))
            st.altair_chart(
                chart_41,
                alt=f"Biểu đồ tỷ lệ trả hàng theo {chieu_ten.lower()} kèm đường trung bình toàn phạm vi",
            )
            st.caption(f"Đường nét đứt đỏ biểu thị mức tỷ lệ trả trung bình của phạm vi đang lọc ({fmt_pct(ty_le_tb)}).")

    with c_table:
        with st.container(border=True):
            st.subheader("Bảng thống kê chi tiết")
            st.dataframe(
                bang_kq,
                hide_index=True,
                column_config={
                    "nhom_phan_tich": st.column_config.TextColumn(chieu_ten),
                    "so_don_giao": st.column_config.NumberColumn("Số đơn giao", format="%d"),
                    "so_don_tra": st.column_config.NumberColumn("Số đơn trả", format="%d"),
                    "ty_le_tra_pct": st.column_config.ProgressColumn(
                        "Tỷ lệ trả (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=50,
                    ),
                },
                alt=f"Bảng số đơn giao, số đơn trả và tỷ lệ trả theo {chieu_ten.lower()}",
            )
            st.download_button(
                f"Tải CSV ({chieu_ten})",
                data=bang_kq.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"kq_4_1_{col_key}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

# --- Bức tranh tổng hợp nhanh 4 chiều cốt lõi ---
with st.container(border=True):
    st.subheader("So sánh nhanh Top rủi ro trả hàng ở các chiều còn lại")
    g1, g2 = st.columns(2)
    b_nganh = phan_tich_ty_le_tra(df_loc, "category", min_don=int(min_don))
    b_kenh = phan_tich_ty_le_tra(df_loc, "order_source", min_don=int(min_don))

    with g1:
        st.markdown("**Theo ngành hàng**")
        if not b_nganh.empty:
            st.bar_chart(
                b_nganh,
                x="nhom_phan_tich",
                y="ty_le_tra_pct",
                x_label="Ngành hàng",
                y_label="Tỷ lệ trả (%)",
                horizontal=True,
                sort="-ty_le_tra_pct",
                alt="Tỷ lệ trả hàng theo từng ngành hàng",
            )
    with g2:
        st.markdown("**Theo kênh bán hàng**")
        if not b_kenh.empty:
            st.bar_chart(
                b_kenh,
                x="nhom_phan_tich",
                y="ty_le_tra_pct",
                x_label="Kênh bán",
                y_label="Tỷ lệ trả (%)",
                horizontal=True,
                sort="-ty_le_tra_pct",
                alt="Tỷ lệ trả hàng theo từng kênh bán hàng",
            )
