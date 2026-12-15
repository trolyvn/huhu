"""Trang 5 – Hệ luật giải pháp tự động (Phần 5.1)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import ecominsight_phan_cum_luat as ev
from data_loader import fmt_int, fmt_num, fmt_pct, get_active_data

TAT_CA_NGANH = "Tất cả ngành hàng"


@st.cache_data(show_spinner=False)
def chay_luat_cached(
    returns_df: pd.DataFrame,
    delivered_df: pd.DataFrame,
    vung: str | None,
    cod_theo: str,
) -> pd.DataFrame:
    return ev.luat_giai_phap(returns_df, delivered_df, vung=vung, cod_theo=cod_theo)


st.caption(
    "Áp dụng hệ 4 luật tự động cho từng phân khúc (≥ 10 ca trả): Luật 1 phân loại Chính (≥ 40%) / Phụ (30–40%); "
    "Luật 2 kích hoạt nhóm D khi tỷ lệ trả COD cao hơn trả trước ≥ 5 điểm %; Luật 3 xếp hạng theo tiền hoàn; "
    "Luật 4 sinh câu đề xuất kèm số liệu và KPI."
)

bundle, _ = get_active_data()
returns_ev = bundle["returns_ev"]
delivered_ev = bundle["delivered_ev"]

# --- Bộ lọc phạm vi & chế độ luật COD ---
with st.container(border=True):
    f1, f2, f3 = st.columns([2, 1, 2])
    nganh_ds = [TAT_CA_NGANH] + sorted(returns_ev["category"].dropna().unique())
    vung_ds = ["Cả nước"] + sorted(returns_ev["region"].dropna().unique())
    nganh_chon = f1.selectbox("Ngành hàng", options=nganh_ds, key="p5_category")
    vung_chon = f2.selectbox("Vùng miền", options=vung_ds, key="p5_region")
    che_do_cod = f3.segmented_control(
        "Cách xét chênh lệch COD (Luật 2)",
        options=["Toàn hệ thống (chuẩn thuyết minh)", "Theo từng ngành hàng"],
        default="Toàn hệ thống (chuẩn thuyết minh)",
        key="p5_cod_mode",
    )

vung_val = None if vung_chon == "Cả nước" else vung_chon
cod_mode_key = "phan_khuc" if che_do_cod == "Theo từng ngành hàng" else "he_thong"

gp = chay_luat_cached(returns_ev, delivered_ev, vung_val, cod_mode_key)
cod_info = ev.ty_le_cod_va_tra_truoc(returns_ev, delivered_ev, vung=vung_val)

if gp.empty:
    st.warning("Không có phân khúc nào đạt tối thiểu 10 ca trả trong phạm vi đã chọn.", title="Chưa đủ ngưỡng sinh luật")
    st.stop()

if nganh_chon != TAT_CA_NGANH:
    gp = gp[gp["nganh_hang"] == nganh_chon]
    if gp.empty:
        st.warning(
            f"Ngành **{nganh_chon}** có dưới {ev.MIN_CASES_SEGMENT} ca trả trong phạm vi vùng **{vung_chon}**, "
            "nên hệ thống không sinh giải pháp tự động.",
            title="Dưới ngưỡng 10 ca trả",
        )
        st.stop()

so_chinh_phu = int(gp["loai"].isin(["Chính", "Phụ"]).sum())
so_cod = int((gp["loai"] == "Theo luật COD").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Tổng số giải pháp đề xuất",
    fmt_int(len(gp)),
    f"{so_chinh_phu} Chính/Phụ · {so_cod} Luật COD",
    delta_color="off",
    border=True,
)
m2.metric(
    "Tỷ lệ trả đơn COD",
    fmt_pct(cod_info["p_cod"]) if pd.notna(cod_info["p_cod"]) else "N/A",
    f"{fmt_int(cod_info['n_cod'])} đơn giao COD",
    delta_color="off",
    border=True,
)
m3.metric(
    "Tỷ lệ trả đơn trả trước",
    fmt_pct(cod_info["p_tt"]) if pd.notna(cod_info["p_tt"]) else "N/A",
    f"Chênh +{fmt_num(cod_info['chenh'], 1)} điểm % ở COD" if pd.notna(cod_info["chenh"]) else "",
    delta_color="inverse",
    border=True,
)
m4.metric(
    "Tiền hoàn nhóm Chính & Phụ",
    f"{fmt_num(gp.loc[gp['loai'].isin(['Chính', 'Phụ']), 'tien_hoan_nhom_trieu'].sum(), 1)} triệu ₫",
    "Xếp ưu tiên giảm dần theo thiệt hại",
    delta_color="off",
    border=True,
)

# --- Thư viện giải pháp chuẩn (Bảng 5.1) ---
with st.expander("Xem thư viện 4 nhóm giải pháp gốc (Bảng 5.1)", icon=":material/table_view:"):
    tv_df = pd.DataFrame(
        [
            {
                "Mã nhóm": k,
                "Nhóm nguyên nhân": ev.NHOM_TEN[k],
                "Bộ phận phụ trách": v["bo_phan"],
                "Giải pháp chuẩn": v["giai_phap"],
                "KPI theo dõi": v["kpi"],
            }
            for k, v in ev.THU_VIEN_GIAI_PHAP.items()
        ]
    )
    st.dataframe(tv_df, hide_index=True, alt="Thư viện 4 nhóm giải pháp chuẩn và KPI theo dõi")

# --- Danh sách thẻ đề xuất tự động ---
st.subheader("Danh sách câu đề xuất tự động (xếp theo thứ tự ưu tiên)")
BADGE_MAP = {
    "Chính": ":red-badge[:material/priority_high: Giải pháp Chính]",
    "Phụ": ":orange-badge[:material/flag: Giải pháp Phụ]",
    "Theo luật COD": ":blue-badge[:material/payments: Theo luật COD]",
}

for _, r in gp.iterrows():
    badge = BADGE_MAP.get(r["loai"], f":gray-badge[{r['loai']}]")
    with st.container(border=True):
        st.markdown(
            f"**Ưu tiên #{int(r['uu_tien'])}** · {badge} · "
            f":gray-badge[Bộ phận: {r['bo_phan']}] · "
            f":violet-badge[Nhóm {r['nhom']}: {fmt_num(r['tien_hoan_nhom_trieu'], 1)} triệu VNĐ]"
        )
        st.markdown(r["cau_de_xuat"])
        if r["ghi_chu"]:
            st.caption(f"Ghi chú: {r['ghi_chu']}")

# --- Bảng tổng hợp & Tải CSV ---
with st.container(border=True):
    st.subheader("Bảng tổng hợp giải pháp & KPI")
    bang_gp = pd.DataFrame(
        {
            "Ưu tiên": gp["uu_tien"],
            "Ngành hàng": gp["nganh_hang"],
            "Nhóm nguyên nhân": gp["nhom"] + ". " + gp["ten_nhom"],
            "Số ca nhóm": gp["so_ca_nhom"],
            "Tỷ trọng ca (%)": (gp["ty_trong_ca"] * 100).round(1),
            "Tiền hoàn nhóm (triệu)": gp["tien_hoan_nhom_trieu"].round(1),
            "Phân loại luật": gp["loai"],
            "Bộ phận": gp["bo_phan"],
            "Giải pháp hành động": gp["giai_phap"],
            "KPI theo dõi": gp["kpi"],
        }
    )
    st.dataframe(
        bang_gp,
        hide_index=True,
        column_config={
            "Tỷ trọng ca (%)": st.column_config.NumberColumn("Tỷ trọng ca (%)", format="%.1f%%"),
            "Tiền hoàn nhóm (triệu)": st.column_config.NumberColumn("Tiền hoàn (triệu)", format="%.1f"),
        },
        alt="Bảng chi tiết các giải pháp tự động xếp theo thứ tự ưu tiên tiền hoàn",
    )
    st.download_button(
        "Tải CSV giải pháp tự động",
        data=gp.to_csv(index=False).encode("utf-8-sig"),
        file_name="kq_5_1_giai_phap.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
