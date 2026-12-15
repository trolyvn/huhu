"""Trang 6 – Mô phỏng tài chính 'Nếu... thì...' & Phân tích độ nhạy COD (Phần 5.2 & 5.3)."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mo_phong as mp
import web_mo_phong as wmp
from data_loader import fmt_int, fmt_num, fmt_pct, fmt_trieu, get_active_data

st.caption(
    "Định lượng tác động tài chính trước khi triển khai: (1) Mô phỏng tiền hoàn tiết kiệm khi giảm tỷ lệ trả "
    "theo nhóm nguyên nhân và (2) Phân tích độ nhạy lợi ích ròng khi ưu đãi chuyển đơn COD sang trả trước."
)

bundle, _ = get_active_data()
don = bundle["don"]
ca_mp = bundle["ca_mp"]

# ============================================================================
# PHẦN 5.2 – MÔ PHỎNG 1: GIẢM CA TRẢ THEO NHÓM NGUYÊN NHÂN (TK = R x e)
# ============================================================================
with st.container(border=True):
    st.subheader("Mô phỏng 1 (Phần 5.2): Tiết kiệm tiền hoàn theo nhóm nguyên nhân")
    st.caption("Công thức: Tiết kiệm ước tính = Tiền hoàn trong phạm vi (R) × Hiệu quả giảm ca trả (e).")

    c1, c2, c3, c4 = st.columns([1, 1.3, 1.3, 1.4])
    vung_chon = c1.selectbox(
        "Vùng miền",
        options=["Tất cả"] + sorted(ca_mp["region"].dropna().unique()),
        key="p6_vung",
    )
    v_val = None if vung_chon == "Tất cả" else vung_chon

    nganh_chon = c2.selectbox(
        "Ngành hàng",
        options=["Tất cả"] + sorted(ca_mp["category"].dropna().unique()),
        key="p6_nganh",
    )
    n_val = None if nganh_chon == "Tất cả" else nganh_chon

    df_tinh_pool = ca_mp if v_val is None else ca_mp[ca_mp["region"] == v_val]
    tinh_chon = c3.selectbox(
        "Tỉnh / Thành phố",
        options=["Tất cả"] + sorted(df_tinh_pool["city_geo"].dropna().unique()),
        key="p6_tinh",
    )
    t_val = None if tinh_chon == "Tất cả" else tinh_chon

    e_pct = c4.slider(
        "Hiệu quả ngăn chặn ca trả e (%)",
        min_value=0,
        max_value=50,
        value=int(round(st.session_state.get("sim_e", 0.20) * 100)),
        step=5,
        key="p6_e_slider",
    )
    e_val = e_pct / 100.0
    st.session_state.sim_e = e_val
    st.session_state.sim_vung = v_val
    st.session_state.sim_nganh = n_val
    st.session_state.sim_tinh = t_val

    df_mp1 = pd.DataFrame([mp.mo_phong_nhom(ca_mp, k, e_val, v_val, n_val, t_val) for k in mp.THU_VIEN])
    df_mp1["Nhóm nguyên nhân"] = df_mp1["nhom"].map(lambda k: f"{k}. {mp.THU_VIEN[k][0]}")
    df_mp1["Bộ phận"] = df_mp1["nhom"].map(lambda k: mp.THU_VIEN[k][1])
    df_mp1["tiet_kiem_trieu"] = (df_mp1["tiet_kiem_vnd"] / 1e6).round(2)
    df_mp1["R_trieu"] = (df_mp1["R_vnd"] / 1e6).round(2)

    tong_r = float(df_mp1["R_vnd"].sum())
    tong_tk = float(df_mp1["tiet_kiem_vnd"].sum())
    tong_ca_tranh = float(df_mp1["ca_tranh_duoc"].sum())

    k1, k2, k3 = st.columns(3)
    k1.metric("Tiền hoàn hiện tại trong phạm vi (R)", f"{fmt_trieu(tong_r)} VNĐ", border=True)
    k2.metric(
        f"Tiết kiệm ước tính (e = {e_pct}%)",
        f"{fmt_trieu(tong_tk)} VNĐ",
        f"Giảm ~{fmt_num(tong_ca_tranh, 1)} ca trả",
        border=True,
    )
    k3.metric("Tổng số ca trả trong phạm vi", fmt_int(df_mp1["so_ca"].sum()), border=True)

    if df_mp1["canh_bao_mau_nho"].any():
        nhom_nho = ", ".join(df_mp1.loc[df_mp1["canh_bao_mau_nho"], "nhom"].tolist())
        st.warning(
            f"Các nhóm có dưới {mp.NGUONG_CA} ca trả trong phạm vi lọc ({nhom_nho}): "
            "cỡ mẫu nhỏ, chỉ nên tham khảo định hướng và chưa nên ra kết luận cứng.",
            title="Cảnh báo cỡ mẫu nhỏ",
        )

    col_bar, col_tbl = st.columns([3, 2])
    with col_bar:
        chart_mp1 = (
            alt.Chart(df_mp1)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("tiet_kiem_trieu:Q", title="Tiền hoàn tiết kiệm (triệu VNĐ)"),
                y=alt.Y("Nhóm nguyên nhân:N", sort="-x", title=None),
                color=alt.Color("Nhóm nguyên nhân:N", legend=None),
                tooltip=[
                    alt.Tooltip("Nhóm nguyên nhân:N", title="Nhóm"),
                    alt.Tooltip("Bộ phận:N", title="Bộ phận"),
                    alt.Tooltip("so_ca:Q", title="Số ca hiện tại", format=","),
                    alt.Tooltip("ca_tranh_duoc:Q", title="Ca tránh được", format=".1f"),
                    alt.Tooltip("R_trieu:Q", title="Tiền hoàn gốc (triệu)", format=".2f"),
                    alt.Tooltip("tiet_kiem_trieu:Q", title="Tiết kiệm (triệu)", format=".2f"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(
            chart_mp1,
            alt="Biểu đồ tiền hoàn tiết kiệm ước tính theo 4 nhóm nguyên nhân A B C D",
        )

    with col_tbl:
        st.dataframe(
            df_mp1[
                [
                    "Nhóm nguyên nhân",
                    "so_ca",
                    "R_trieu",
                    "ca_tranh_duoc",
                    "tiet_kiem_trieu",
                ]
            ],
            hide_index=True,
            column_config={
                "so_ca": st.column_config.NumberColumn("Số ca", format="%d"),
                "R_trieu": st.column_config.NumberColumn("Tiền hoàn (triệu)", format="%.1f"),
                "ca_tranh_duoc": st.column_config.NumberColumn("Ca giảm", format="%.1f"),
                "tiet_kiem_trieu": st.column_config.NumberColumn("Tiết kiệm (triệu)", format="%.2f"),
            },
            alt="Bảng kết quả mô phỏng tiết kiệm theo 4 nhóm nguyên nhân",
        )

# ============================================================================
# PHẦN 5.3 – MÔ PHỎNG 2: ĐỘ NHẠY CHUYỂN ĐỔI COD SANG TRẢ TRƯỚC
# ============================================================================
with st.container(border=True):
    st.subheader("Mô phỏng 2 (Phần 5.3): Độ nhạy chuyển đổi đơn COD sang trả trước")
    st.caption(
        "Công thức chuẩn: Lợi ích ròng = N_COD × s × [(p_COD − p_TT) × R_COD − u × V_COD] − Chi phí lan tỏa (q). "
        "Mặc định q = 0% khớp hoàn toàn thuyết minh; kéo q > 0% để kiểm tra kịch bản đơn vốn đã trả trước cũng nhận ưu đãi."
    )

    ts = mp.tham_so_cod(don, ca_mp)
    u_hoa_von = (ts["p_cod"] - ts["p_tt"]) * ts["R_cod_vnd"] / max(ts["V_cod_vnd"], 1e-9)

    s1, s2, s3 = st.columns(3)
    s_pct = s1.slider(
        "Tỷ lệ đơn COD chuyển sang trả trước s (%)",
        min_value=0,
        max_value=50,
        value=int(round(st.session_state.get("sim_s", 0.20) * 100)),
        step=5,
        key="p6_s_slider",
    )
    u_pct = s2.slider(
        "Mức ưu đãi trả trước u (% giá trị đơn)",
        min_value=0.0,
        max_value=10.0,
        value=float(round(st.session_state.get("sim_u", 0.025) * 100, 1)),
        step=0.5,
        key="p6_u_slider",
    )
    q_pct = s3.slider(
        "Tỷ lệ đơn vốn trả trước cũng hưởng ưu đãi q (%)",
        min_value=0,
        max_value=100,
        value=int(round(st.session_state.get("sim_q", 0.0) * 100)),
        step=10,
        help="q = 0%: chỉ ưu đãi cho khách chuyển từ COD sang trả trước. q = 100%: toàn bộ đơn trả trước đều nhận ưu đãi.",
        key="p6_q_slider",
    )

    s_val = s_pct / 100.0
    u_val = u_pct / 100.0
    q_val = q_pct / 100.0
    st.session_state.sim_s = s_val
    st.session_state.sim_u = u_val
    st.session_state.sim_q = q_val

    kq_cod = wmp.cod_thuc_te(don, ts, s_val, u_val, q_val)
    (ci_low, ci_high), xs_lai = wmp.khoang_tin_cay(don, s_val, u_val, q_val)
    tong_chi_phi_uu_dai = kq_cod["chi_phi_uu_dai_vnd"] + kq_cod["chi_phi_lan_vnd"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Tiền hoàn giảm được",
        f"{fmt_trieu(kq_cod['tien_hoan_giam_vnd'])} VNĐ",
        f"{fmt_int(kq_cod['don_chuyen'])} đơn chuyển · -{fmt_num(kq_cod['ca_tranh_duoc'], 1)} ca trả",
        delta_color="off",
        border=True,
    )
    m2.metric(
        "Tổng chi phí ưu đãi",
        f"{fmt_trieu(tong_chi_phi_uu_dai)} VNĐ",
        f"Lan tỏa q: {fmt_trieu(kq_cod['chi_phi_lan_vnd'])} VNĐ",
        delta_color="off",
        border=True,
    )
    m3.metric(
        "Lợi ích ròng thực tế",
        f"{fmt_trieu(kq_cod['loi_ich_thuc_vnd'])} VNĐ",
        "Có lãi" if kq_cod["loi_ich_thuc_vnd"] > 0 else "Hòa vốn / Lỗ",
        delta_color="normal" if kq_cod["loi_ich_thuc_vnd"] >= 0 else "inverse",
        border=True,
    )
    m4.metric(
        "Ngưỡng ưu đãi hòa vốn (q = 0%)",
        fmt_pct(u_hoa_von * 100, 2),
        f"Xác suất có lãi (Bootstrap): {fmt_pct(xs_lai * 100, 1)}",
        delta_color="off",
        border=True,
    )

    st.info(
        f"Với **s = {s_pct}%**, **u = {fmt_num(u_pct, 1)}%**, **q = {q_pct}%**: khoảng dao động Bootstrap 90% "
        f"(2.000 lần lấy mẫu lại) nằm từ **{fmt_trieu(ci_low)} VNĐ** đến **{fmt_trieu(ci_high)} VNĐ** "
        f"(tỷ lệ mô phỏng có lãi đạt **{fmt_pct(xs_lai * 100, 1)}**). "
        "Lưu ý: Chênh lệch tỷ lệ trả giữa COD và trả trước là quan sát thực nghiệm, chưa chứng minh quan hệ nhân quả hoàn toàn.",
        title="Đánh giá độ tin cậy thống kê (Bootstrap 90%)",
        icon=":material/calculate:",
    )

    # --- Ma trận nhiệt độ nhạy s x u ---
    st.markdown("**Ma trận độ nhạy lợi ích ròng theo tỷ lệ chuyển đổi (s) và mức ưu đãi (u) – Đơn vị: triệu VNĐ**")
    ds_s = [0.10, 0.20, 0.30, 0.40, 0.50]
    ds_u = [0.01, 0.02, 0.025, 0.03, 0.05, 0.08, 0.10]
    hm_rows = []
    for sv in ds_s:
        for uv in ds_u:
            val_tr = round(wmp.cod_thuc_te(don, ts, sv, uv, q_val)["loi_ich_thuc_vnd"] / 1e6, 1)
            hm_rows.append(
                {
                    "s_label": f"{int(sv * 100)}%",
                    "u_label": f"{uv * 100:.1f}%".replace(".0%", "%"),
                    "s_order": sv,
                    "u_order": uv,
                    "loi_ich_trieu": val_tr,
                }
            )
    hm_df = pd.DataFrame(hm_rows)
    max_abs = max(float(hm_df["loi_ich_trieu"].abs().max()), 1.0)
    hm_df["chu_trang"] = hm_df["loi_ich_trieu"].abs() > (max_abs * 0.55)

    base_cod = alt.Chart(hm_df).encode(
        x=alt.X(
            "u_label:N",
            sort=alt.EncodingSortField(field="u_order", order="ascending"),
            title="Mức ưu đãi trả trước u (% giá trị đơn)",
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y(
            "s_label:N",
            sort=alt.EncodingSortField(field="s_order", order="ascending"),
            title="Tỷ lệ chuyển đổi COD s (%)",
        ),
    )
    hm_rect = base_cod.mark_rect().encode(
        color=alt.Color(
            "loi_ich_trieu:Q",
            title="Triệu VNĐ",
            scale=alt.Scale(scheme="redblue", domain=[-max_abs, max_abs]),
        ),
        tooltip=[
            alt.Tooltip("s_label:N", title="Chuyển đổi COD (s)"),
            alt.Tooltip("u_label:N", title="Mức ưu đãi (u)"),
            alt.Tooltip("loi_ich_trieu:Q", title="Lợi ích ròng (triệu VNĐ)", format=".1f"),
        ],
    )
    hm_text = base_cod.mark_text(fontWeight="bold").encode(
        text=alt.Text("loi_ich_trieu:Q", format=".1f"),
        color=alt.condition(
            alt.datum.chu_trang,
            alt.value("white"),
            alt.value("#0F172A"),
        ),
    )
    st.altair_chart(
        (hm_rect + hm_text).properties(height=300),
        alt="Ma trận nhiệt lợi ích ròng triệu VNĐ theo tỷ lệ chuyển đổi COD và mức ưu đãi trả trước",
    )
