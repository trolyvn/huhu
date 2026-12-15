"""Trang 4 – Phân cụm các ca trả hàng bằng K-Means (Phần 4.3)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import ecominsight_phan_cum_luat as ev
from data_loader import fmt_int, fmt_num, fmt_pct, get_active_data


@st.cache_data(show_spinner="Đang chạy K-Means và tính hệ số Silhouette...")
def chay_phan_cum_cached(returns_df: pd.DataFrame, k: int | None) -> dict:
    return ev.phan_cum(returns_df, k=k)


st.caption(
    "Phân cụm K-Means trên 8 đặc trưng (nhóm nguyên nhân, ngành hàng, kênh bán, vùng, thanh toán, "
    "số lượng trả, tiền hoàn và số ngày đến khi trả) để khoanh vùng chân dung nhóm ca trả rủi ro cao."
)

bundle, _ = get_active_data()
returns_ev = bundle["returns_ev"]

mac_dinh = chay_phan_cum_cached(returns_ev, None)
k_tot = int(mac_dinh["k_toi_uu"])

with st.container(border=True):
    c_slider, c_m1, c_m2, c_m3 = st.columns([2, 1, 1, 1])
    k_chon = c_slider.slider(
        "Số cụm k (K-Means)",
        min_value=ev.K_MIN,
        max_value=ev.K_MAX,
        value=k_tot,
        help=f"Hệ số Silhouette đạt đỉnh tại k = {k_tot}.",
        key="p4_k_slider",
    )
    kq = mac_dinh if k_chon == k_tot else chay_phan_cum_cached(returns_ev, k_chon)
    c_m1.metric("Tổng số ca phân cụm", fmt_int(len(returns_ev)), border=True)
    c_m2.metric("k tối ưu (Silhouette)", str(k_tot), border=True)
    c_m3.metric(
        f"Silhouette tại k = {k_chon}",
        fmt_num(kq["silhouette_k_dung"], 3),
        border=True,
    )

if k_chon != k_tot:
    st.warning(
        f"Bạn đang thử nghiệm với k = {k_chon}, khác với số cụm tối ưu theo hệ số Silhouette (k = {k_tot}).",
        title="Đang xem cấu hình cụm tùy chỉnh",
    )

hs = kq["ho_so_cum"]
top_cum = hs.loc[hs["tien_hoan_tb_nghin"].idxmax()]
st.info(
    f"**Cụm {int(top_cum['cum'])} ({top_cum['ten_cum']})** chỉ chiếm **{fmt_pct(top_cum['ty_le_ca'] * 100)}** "
    f"số ca trả nhưng chiếm tới **{fmt_pct(top_cum['ty_le_tien_hoan'] * 100)}** tổng tiền hoàn "
    f"(trung bình **{fmt_int(top_cum['tien_hoan_tb_nghin'])} nghìn ₫/ca**, nhóm nguyên nhân chính: "
    f"**{top_cum['nhom_chinh']} – {ev.NHOM_TEN[top_cum['nhom_chinh']]}**).",
    title="Cụm trọng điểm cần ưu tiên kiểm soát",
    icon=":material/hub:",
)

# --- Hai biểu đồ: Silhouette theo k & % Số ca vs % Tiền hoàn ---
g1, g2 = st.columns(2)

with g1:
    with st.container(border=True):
        st.subheader("Hệ số Silhouette theo số cụm k")
        sil_df = kq["silhouette_theo_k"].copy()
        sil_df["k_str"] = sil_df["k"].astype(str)
        line_sil = (
            alt.Chart(sil_df)
            .mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=2.5)
            .encode(
                x=alt.X("k:O", title="Số cụm k", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(
                    "silhouette:Q",
                    title="Hệ số Silhouette",
                    scale=alt.Scale(zero=False),
                ),
                tooltip=[
                    alt.Tooltip("k:Q", title="Số cụm k"),
                    alt.Tooltip("silhouette:Q", title="Silhouette", format=".4f"),
                    alt.Tooltip("duoc_chon:N", title="Tối ưu"),
                ],
            )
        )
        opt_point = (
            alt.Chart(sil_df[sil_df["duoc_chon"]])
            .mark_point(size=180, color="#DC2626", filled=True)
            .encode(x="k:O", y="silhouette:Q")
        )
        st.altair_chart(
            (line_sil + opt_point).properties(height=300),
            alt=f"Biểu đồ hệ số Silhouette theo k từ 3 đến 8, đạt cực đại tại k bằng {k_tot}",
        )

with g2:
    with st.container(border=True):
        st.subheader("So sánh % số ca và % tiền hoàn từng cụm")
        hs_plot = pd.DataFrame(
            {
                "Cụm": [f"Cụm {int(c)}" for c in hs["cum"]],
                "Tên cụm": hs["ten_cum"],
                "% Số ca": (hs["ty_le_ca"] * 100).round(1),
                "% Tiền hoàn": (hs["ty_le_tien_hoan"] * 100).round(1),
            }
        ).melt(id_vars=["Cụm", "Tên cụm"], var_name="Chỉ số", value_name="Tỷ trọng (%)")

        chart_cum = (
            alt.Chart(hs_plot)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Cụm:N", title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Chỉ số:N",
                y=alt.Y("Tỷ trọng (%):Q", title="Tỷ trọng (%)"),
                color=alt.Color("Chỉ số:N", title="Chỉ số"),
                tooltip=[
                    alt.Tooltip("Cụm:N", title="Cụm"),
                    alt.Tooltip("Tên cụm:N", title="Đặc trưng"),
                    alt.Tooltip("Chỉ số:N", title="Chỉ số"),
                    alt.Tooltip("Tỷ trọng (%):Q", title="Giá trị (%)", format=".1f"),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(
            chart_cum,
            alt="Biểu đồ cột ghép so sánh phần trăm số ca trả với phần trăm tiền hoàn giữa các cụm",
        )

# --- Bảng hồ sơ cụm ---
with st.container(border=True):
    st.subheader("Hồ sơ chi tiết các cụm (xếp theo tổng tiền hoàn giảm dần)")
    bang_hs = pd.DataFrame(
        {
            "Cụm": hs["cum"],
            "Tên cụm": hs["ten_cum"],
            "Số ca": hs["so_ca"],
            "% ca": (hs["ty_le_ca"] * 100).round(1),
            "Tiền hoàn (triệu)": hs["tien_hoan_trieu"].round(1),
            "% tiền hoàn": (hs["ty_le_tien_hoan"] * 100).round(1),
            "TB/ca (nghìn ₫)": hs["tien_hoan_tb_nghin"].round(0),
            "Ngày trả TB": hs["ngay_tra_tb"].round(1),
            "SL trả TB": hs["sl_tra_tb"].round(2),
            "Nhóm chính": (
                hs["nhom_chinh"]
                + " ("
                + (hs["ty_le_nhom_chinh"] * 100).round(0).astype(int).astype(str)
                + "%)"
            ),
            "Ngành nổi bật": (
                hs["nganh_noi_bat"]
                + " ("
                + (hs["ty_le_nganh_noi_bat"] * 100).round(0).astype(int).astype(str)
                + "%)"
            ),
            "% COD": (hs["ty_le_cod"] * 100).round(0),
        }
    )
    st.dataframe(
        bang_hs,
        hide_index=True,
        column_config={
            "Tiền hoàn (triệu)": st.column_config.NumberColumn("Tiền hoàn (triệu)", format="%.1f"),
            "% ca": st.column_config.NumberColumn("% ca", format="%.1f%%"),
            "% tiền hoàn": st.column_config.NumberColumn("% tiền hoàn", format="%.1f%%"),
            "TB/ca (nghìn ₫)": st.column_config.NumberColumn("TB/ca (nghìn ₫)", format="%.0f"),
            "% COD": st.column_config.NumberColumn("% COD", format="%.0f%%"),
        },
        alt="Bảng hồ sơ đặc trưng các cụm ca trả hàng xếp theo tiền hoàn giảm dần",
    )
    st.caption(
        "Lưu ý phương pháp: Các cụm K-Means giúp nhận diện chân dung nhóm đơn rủi ro cao; "
        "việc gán giải pháp nghiệp vụ ở Phần 5.1 dựa trực tiếp trên nhóm nguyên nhân và luật COD."
    )

# --- Tra cứu danh sách ca trả đã gán cụm ---
with st.container(border=True):
    st.subheader("Tra cứu danh sách ca trả hàng theo cụm")
    ds_cum_all = sorted(kq["gan_cum"]["cum"].unique())
    chon_cum = st.pills(
        "Lọc theo cụm",
        options=ds_cum_all,
        default=ds_cum_all,
        selection_mode="multi",
        format_func=lambda c: f"Cụm {c}",
        key="p4_cluster_filter",
    )
    ds_loc = kq["gan_cum"][kq["gan_cum"]["cum"].isin(chon_cum or ds_cum_all)]
    st.dataframe(
        ds_loc,
        hide_index=True,
        column_config={
            "refund_amount": st.column_config.NumberColumn("Tiền hoàn (VNĐ)", format="%,.0f"),
            "days_to_return": st.column_config.NumberColumn("Số ngày trả", format="%.0f"),
        },
        alt="Danh sách chi tiết từng ca trả hàng kèm nhãn cụm K-Means",
    )
    st.download_button(
        "Tải CSV ca trả đã gán cụm",
        data=ds_loc.to_csv(index=False).encode("utf-8-sig"),
        file_name="kq_4_3_ca_tra_gan_cum.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
