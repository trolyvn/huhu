"""Trang 3 – Phân tích 4 nhóm nguyên nhân trả hàng & Cơ cấu theo ngành hàng (Phần 4.2)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data_loader import fmt_int, fmt_num, fmt_pct, fmt_trieu, get_active_data

st.caption(
    "Gom 7 lý do trả hàng chi tiết vào 4 nhóm nguyên nhân gốc rễ (A, B, C, D) gắn với từng bộ phận "
    "chịu trách nhiệm, đối chiếu sự bất cân xứng giữa số ca trả và quy mô tiền hoàn."
)

bundle, _ = get_active_data()
ca_mp = bundle["ca_mp"]

vung_opts = ["Cả nước"] + sorted(ca_mp["region"].dropna().unique())
vung_chon = st.segmented_control(
    "Phạm vi vùng miền",
    options=vung_opts,
    default="Cả nước",
    key="p3_region",
) or "Cả nước"

df = ca_mp if vung_chon == "Cả nước" else ca_mp[ca_mp["region"] == vung_chon].copy()

tong_ca = len(df)
tong_tien_trieu = float(df["refund_amount_clean"].sum()) / 1e6

bang_4_nhom = (
    df.groupby(["nhom", "nhom_day_du", "bo_phan"], as_index=False)
    .agg(
        so_ca=("order_id", "count"),
        tien_hoan_raw=("refund_amount_clean", lambda s: float(s.sum()) / 1e6),
    )
)
bang_4_nhom["ty_trong_ca_pct"] = (bang_4_nhom["so_ca"] / max(tong_ca, 1) * 100).round(1)
bang_4_nhom["ty_trong_tien_pct"] = (bang_4_nhom["tien_hoan_raw"] / max(tong_tien_trieu, 1e-9) * 100).round(1)
bang_4_nhom["tien_hoan_trieu"] = bang_4_nhom["tien_hoan_raw"].round(1)
bang_4_nhom["tb_ca_nghin"] = (bang_4_nhom["tien_hoan_raw"] * 1e3 / bang_4_nhom["so_ca"].clip(lower=1)).round(0)
bang_4_nhom = bang_4_nhom.sort_values("tien_hoan_raw", ascending=False).reset_index(drop=True)

# --- 4 thẻ KPI cho 4 nhóm nguyên nhân ---
cols = st.columns(4)
for idx, (_, r) in enumerate(bang_4_nhom.iterrows()):
    with cols[idx % 4]:
        st.metric(
            r["nhom_day_du"],
            f"{fmt_num(r['tien_hoan_trieu'], 1)} triệu ₫",
            f"{fmt_pct(r['ty_trong_tien_pct'])} tiền hoàn · {fmt_int(r['so_ca'])} ca ({fmt_pct(r['ty_trong_ca_pct'])})",
            delta_color="off",
            border=True,
        )

if not bang_4_nhom.empty:
    top_tien = bang_4_nhom.iloc[0]
    top_ca = bang_4_nhom.loc[bang_4_nhom["so_ca"].idxmax()]
    st.info(
        f"**{top_ca['nhom_day_du']}** dẫn đầu về tần suất với **{fmt_int(top_ca['so_ca'])} ca** "
        f"({fmt_pct(top_ca['ty_trong_ca_pct'])}), nhưng **{top_tien['nhom_day_du']}** mới gây thiệt hại "
        f"tài chính lớn nhất với **{fmt_num(top_tien['tien_hoan_trieu'], 1)} triệu VNĐ** "
        f"(**{fmt_pct(top_tien['ty_trong_tien_pct'])}** tổng tiền hoàn).",
        title="Phát hiện cốt lõi Phần 4.2: Lệch pha giữa số ca và giá trị hoàn",
        icon=":material/pie_chart:",
    )

# --- Biểu đồ so sánh % Số ca vs % Tiền hoàn & Bảng 4 nhóm ---
c1, c2 = st.columns([1, 1])

with c1:
    with st.container(border=True):
        st.subheader("Đối chiếu % số ca trả và % tiền hoàn")
        df_melt = bang_4_nhom.melt(
            id_vars=["nhom_day_du", "bo_phan"],
            value_vars=["ty_trong_ca_pct", "ty_trong_tien_pct"],
            var_name="chi_so",
            value_name="ty_trong",
        )
        df_melt["Chỉ số"] = df_melt["chi_so"].map(
            {"ty_trong_ca_pct": "% Số ca trả", "ty_trong_tien_pct": "% Tiền hoàn"}
        )
        chart_cmp = (
            alt.Chart(df_melt)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("nhom_day_du:N", title="Nhóm nguyên nhân", axis=alt.Axis(labelAngle=0)),
                xOffset="Chỉ số:N",
                y=alt.Y("ty_trong:Q", title="Tỷ trọng (%)"),
                color=alt.Color("Chỉ số:N", title="Chỉ số"),
                tooltip=[
                    alt.Tooltip("nhom_day_du:N", title="Nhóm"),
                    alt.Tooltip("bo_phan:N", title="Bộ phận phụ trách"),
                    alt.Tooltip("Chỉ số:N", title="Loại tỷ trọng"),
                    alt.Tooltip("ty_trong:Q", title="Giá trị (%)", format=".1f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(
            chart_cmp,
            alt="Biểu đồ cột ghép đối chiếu phần trăm số ca trả với phần trăm tiền hoàn của 4 nhóm A B C D",
        )

with c2:
    with st.container(border=True):
        st.subheader("Bảng tổng hợp 4 nhóm nguyên nhân & Bộ phận")
        st.dataframe(
            bang_4_nhom[
                [
                    "nhom_day_du",
                    "bo_phan",
                    "so_ca",
                    "tien_hoan_trieu",
                    "ty_trong_ca_pct",
                    "ty_trong_tien_pct",
                    "tb_ca_nghin",
                ]
            ],
            hide_index=True,
            column_config={
                "nhom_day_du": st.column_config.TextColumn("Nhóm nguyên nhân"),
                "bo_phan": st.column_config.TextColumn("Bộ phận phụ trách"),
                "so_ca": st.column_config.NumberColumn("Số ca", format="%d"),
                "tien_hoan_trieu": st.column_config.NumberColumn("Tiền hoàn (triệu)", format="%.1f"),
                "ty_trong_ca_pct": st.column_config.NumberColumn("% Ca", format="%.1f%%"),
                "ty_trong_tien_pct": st.column_config.NumberColumn("% Tiền", format="%.1f%%"),
                "tb_ca_nghin": st.column_config.NumberColumn("TB/ca (nghìn ₫)", format="%.0f"),
            },
            alt="Bảng tổng hợp số ca, tiền hoàn và bộ phận phụ trách của 4 nhóm nguyên nhân trả hàng",
        )
        st.download_button(
            "Tải bảng 4 nhóm nguyên nhân (CSV)",
            data=bang_4_nhom.to_csv(index=False).encode("utf-8-sig"),
            file_name="kq_4_2_4_nhom_nguyen_nhan.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

# --- Cơ cấu nhóm nguyên nhân theo ngành hàng ---
with st.container(border=True):
    st.subheader("Cơ cấu 4 nhóm nguyên nhân theo từng ngành hàng (%)")
    co_cau = (
        pd.crosstab(index=df["category"], columns=df["nhom_day_du"], normalize="index") * 100
    ).round(1)
    co_cau_long = co_cau.reset_index().melt(
        id_vars="category", var_name="nhom_day_du", value_name="ty_trong_pct"
    )

    kieu_hien_thi = st.segmented_control(
        "Chế độ xem cơ cấu ngành hàng",
        options=["Biểu đồ cột chồng 100%", "Ma trận nhiệt (Heatmap)", "Bảng số liệu (%)"],
        default="Biểu đồ cột chồng 100%",
        key="p3_cat_view",
    )

    if kieu_hien_thi == "Ma trận nhiệt (Heatmap)":
        base_hm = alt.Chart(co_cau_long).encode(
            x=alt.X("nhom_day_du:N", title="Nhóm nguyên nhân", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("category:N", title="Ngành hàng"),
        )
        rects = base_hm.mark_rect().encode(
            color=alt.Color("ty_trong_pct:Q", title="Tỷ trọng (%)"),
            tooltip=[
                alt.Tooltip("category:N", title="Ngành hàng"),
                alt.Tooltip("nhom_day_du:N", title="Nhóm nguyên nhân"),
                alt.Tooltip("ty_trong_pct:Q", title="Tỷ trọng (%)", format=".1f"),
            ],
        )
        labels = base_hm.mark_text(fontWeight="bold").encode(
            text=alt.Text("ty_trong_pct:Q", format=".1f"),
            color=alt.condition(alt.datum.ty_trong_pct > 45, alt.value("white"), alt.value("#0F172A")),
        )
        st.altair_chart(
            (rects + labels).properties(height=360),
            alt="Ma trận nhiệt tỷ trọng 4 nhóm nguyên nhân trả hàng theo 8 ngành hàng",
        )
    elif kieu_hien_thi == "Bảng số liệu (%)":
        st.dataframe(
            co_cau.reset_index().rename(columns={"category": "Ngành hàng"}),
            hide_index=True,
            alt="Bảng chéo tỷ trọng phần trăm 4 nhóm nguyên nhân theo từng ngành hàng",
        )
    else:
        chart_stack = (
            alt.Chart(co_cau_long)
            .mark_bar()
            .encode(
                x=alt.X("ty_trong_pct:Q", title="Tỷ trọng ca trả (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("category:N", title="Ngành hàng"),
                color=alt.Color("nhom_day_du:N", title="Nhóm nguyên nhân"),
                tooltip=[
                    alt.Tooltip("category:N", title="Ngành hàng"),
                    alt.Tooltip("nhom_day_du:N", title="Nhóm nguyên nhân"),
                    alt.Tooltip("ty_trong_pct:Q", title="Tỷ trọng (%)", format=".1f"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(
            chart_stack,
            alt="Biểu đồ cột ngang chồng 100 phần trăm cơ cấu nhóm nguyên nhân theo ngành hàng",
        )

# --- Bảng chi tiết 7 lý do gốc ---
with st.container(border=True):
    st.subheader("Chi tiết 7 lý do trả hàng gốc")
    bang_7_ly_do = (
        df.groupby(["return_reason", "nhom_day_du", "bo_phan"], as_index=False)
        .agg(
            so_ca=("order_id", "count"),
            tien_hoan_trieu=("refund_amount_clean", lambda s: round(float(s.sum()) / 1e6, 1)),
        )
        .sort_values("tien_hoan_trieu", ascending=False)
    )
    bang_7_ly_do["ty_trong_ca_pct"] = (bang_7_ly_do["so_ca"] / max(tong_ca, 1) * 100).round(1)
    st.dataframe(
        bang_7_ly_do,
        hide_index=True,
        column_config={
            "return_reason": st.column_config.TextColumn("Lý do trả hàng gốc"),
            "nhom_day_du": st.column_config.TextColumn("Nhóm nguyên nhân"),
            "bo_phan": st.column_config.TextColumn("Bộ phận phụ trách"),
            "so_ca": st.column_config.NumberColumn("Số ca", format="%d"),
            "ty_trong_ca_pct": st.column_config.NumberColumn("Tỷ trọng ca (%)", format="%.1f%%"),
            "tien_hoan_trieu": st.column_config.NumberColumn("Tiền hoàn (triệu VNĐ)", format="%.1f"),
        },
        alt="Bảng thống kê chi tiết 7 lý do trả hàng gốc và ánh xạ sang 4 nhóm nguyên nhân",
    )
