"""Trang 7 – Lộ trình ưu tiên triển khai, Điểm nóng & Xuất gói JSON chuẩn Schema cho AI (Phần 5.4)."""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st
from jsonschema import ValidationError, validate

import ecominsight_phan_cum_luat as ev
import mo_phong as mp
import web_mo_phong as wmp
from data_loader import fmt_int, fmt_num, fmt_pct, fmt_trieu, get_active_data


@st.cache_data(show_spinner="Đang tổng hợp gói dữ liệu JSON và kiểm định Schema...")
def build_validated_json_payload(
    don: pd.DataFrame,
    ca_mp: pd.DataFrame,
    returns_ev: pd.DataFrame,
    e_val: float,
    s_val: float,
    u_val: float,
) -> tuple[dict, bool, str]:
    """Tạo gói JSON chuẩn thuyết minh ngay từ dữ liệu đang kích hoạt và kiểm định theo JSON Schema."""
    ts = mp.tham_so_cod(don, ca_mp)
    u_hv = (ts["p_cod"] - ts["p_tt"]) * ts["R_cod_vnd"] / max(ts["V_cod_vnd"], 1e-9)

    mp1_df = mp.bang_5_2(ca_mp)
    mp2_list = [mp.mo_phong_cod(ts, s, u) for s in mp.TY_LE_CHUYEN for u in mp.MUC_UU_DAI]
    uu_tien_list = mp.thu_tu_uu_tien(ca_mp, ts, e=e_val, s=s_val, u=u_val)

    kq_cum = ev.phan_cum(returns_ev)
    ho_so_43 = ev.ho_so_dinh_dang_4_3(kq_cum["ho_so_cum"], kq_cum["gan_cum"])

    co_cau = (pd.crosstab(ca_mp["category"], ca_mp["nhom"], normalize="index") * 100).round(1)
    payload = {
        "meta": {
            "don_vi_tien": "VNĐ",
            "luu_y": [
                "Dữ liệu mô phỏng, chỉ minh họa phương pháp",
                "e, s, u là giả định do người dùng chọn",
                "Chênh lệch COD/trả trước là quan sát, chưa chứng minh nhân quả",
                "Kết quả hai mô phỏng không cộng thẳng",
            ],
        },
        "tong_quan": {
            "so_don_giao": int(len(don)),
            "so_ca_tra": int(len(ca_mp)),
            "ty_le_tra_pct": round(len(ca_mp) / max(len(don), 1) * 100, 1),
            "tien_hoan_vnd": round(float(ca_mp["refund_amount_clean"].sum())),
        },
        "phan_tich": {
            "ty_le_tra": {
                c: mp.ty_le_theo(don, c)
                for c in ["payment_method", "category", "order_source", "region"]
            },
            "nguyen_nhan_theo_nganh": co_cau.reset_index().to_dict("records"),
        },
        "ho_so_cum": ho_so_43.to_dict("records"),
        "giai_phap": mp.luat_giai_phap(don, ca_mp),
        "mo_phong_1": mp1_df.astype(object).where(mp1_df.notna(), None).to_dict("records"),
        "mo_phong_2": {
            "tham_so": {k: round(float(v), 4) for k, v in ts.items()},
            "u_hoa_von": round(float(u_hv), 4),
            "kich_ban": mp2_list,
        },
        "uu_tien": uu_tien_list,
    }
    try:
        validate(payload, mp.SCHEMA)
        return payload, True, "PASS – Khớp 100% với JSON Schema chuẩn (Draft 2020-12)"
    except ValidationError as err:
        return payload, False, str(err.message)


st.caption(
    "Tổng hợp lộ trình hành động 3 đợt theo hiệu quả tài chính, khoanh vùng các điểm nóng "
    "(Vùng × Ngành hàng × Nhóm nguyên nhân) và đóng gói tệp JSON đã kiểm định Schema để kết nối trợ lý AI."
)

bundle, _ = get_active_data()
don = bundle["don"]
ca_mp = bundle["ca_mp"]
returns_ev = bundle["returns_ev"]
ts = mp.tham_so_cod(don, ca_mp)

# --- Tùy chỉnh giả định kịch bản cho lộ trình 5.4 ---
with st.container(border=True):
    st.subheader("Tham số giả định cho lộ trình ưu tiên")
    p1, p2, p3, p4 = st.columns(4)
    e_pct = p1.slider(
        "Hiệu quả giảm trả nhóm nguyên nhân e (%)",
        min_value=5,
        max_value=50,
        value=int(round(st.session_state.get("sim_e", 0.20) * 100)),
        step=5,
        key="p7_e",
    )
    s_pct = p2.slider(
        "Tỷ lệ chuyển đổi COD s (%)",
        min_value=5,
        max_value=50,
        value=int(round(st.session_state.get("sim_s", 0.20) * 100)),
        step=5,
        key="p7_s",
    )
    u_pct = p3.slider(
        "Mức ưu đãi trả trước u (%)",
        min_value=0.0,
        max_value=10.0,
        value=float(round(st.session_state.get("sim_u", 0.025) * 100, 1)),
        step=0.5,
        key="p7_u",
    )
    q_pct = p4.slider(
        "Tỷ lệ lan tỏa đơn trả trước q (%)",
        min_value=0,
        max_value=100,
        value=int(round(st.session_state.get("sim_q", 0.0) * 100)),
        step=10,
        key="p7_q",
    )

e_val = e_pct / 100.0
s_val = s_pct / 100.0
u_val = u_pct / 100.0
q_val = q_pct / 100.0
st.session_state.sim_e = e_val
st.session_state.sim_s = s_val
st.session_state.sim_u = u_val
st.session_state.sim_q = q_val

# --- Phần 5.4: Lộ trình 3 đợt ưu tiên ---
uu_tien_ds = mp.thu_tu_uu_tien(ca_mp, ts, e=e_val, s=s_val, u=u_val)

with st.container(border=True):
    st.subheader("Thứ tự ưu tiên triển khai 3 đợt (Phần 5.4)")
    w_cols = st.columns(3)
    MAU_DOT = ["red", "orange", "blue"]
    for idx, item in enumerate(uu_tien_ds):
        with w_cols[idx % 3]:
            with st.container(border=True):
                st.badge(
                    f"Đợt ưu tiên #{item['thu_tu']} · Nhóm {item['nhom']}",
                    icon=":material/rocket_launch:",
                    color=MAU_DOT[idx % 3],
                )
                st.metric(
                    "Lợi ích ước tính",
                    f"{fmt_trieu(item['loi_ich_uoc_tinh_vnd'])} VNĐ",
                    item["gia_dinh"],
                    delta_color="off",
                )
                st.markdown(f"**Hành động:** {item['viec']}")
                if item["nganh"]:
                    st.caption("Ngành trọng tâm: " + ", ".join(item["nganh"]))
                else:
                    st.caption("Áp dụng toàn hệ thống cho đơn COD chuyển sang trả trước.")

    uu_tien_tbl = pd.DataFrame(
        [
            {
                "Thứ tự": x["thu_tu"],
                "Nhóm": x["nhom"],
                "Hành động triển khai": x["viec"],
                "Phạm vi ngành hàng": ", ".join(x["nganh"]) if x["nganh"] else "Toàn hệ thống (đơn COD)",
                "Tiền hoàn gốc (triệu)": round(x["tien_hoan_vnd"] / 1e6, 1) if x["tien_hoan_vnd"] else None,
                "Lợi ích ước tính (triệu)": round(x["loi_ich_uoc_tinh_vnd"] / 1e6, 2),
                "Giả định": x["gia_dinh"],
            }
            for x in uu_tien_ds
        ]
    )
    st.dataframe(
        uu_tien_tbl,
        hide_index=True,
        alt="Bảng lộ trình ưu tiên triển khai 3 đợt giải pháp giảm trả hàng",
    )
    st.caption(
        "Nguyên tắc bảo toàn tài chính: Không cộng gộp trực tiếp lợi ích của Đợt 3 (chuyển đổi COD) "
        "với Đợt 1 & Đợt 2 vì một phần đơn COD chuyển đổi nằm chồng lấn trong các ngành hàng đã can thiệp."
    )

# --- Điểm nóng Vùng x Ngành x Nhóm (có >= 10 ca) ---
nong_df = wmp.diem_nong(ca_mp, e_val).copy()
nong_df["diem_nong_nhan"] = (
    nong_df["region"] + " · " + nong_df["category"] + " (Nhóm " + nong_df["nhom"] + ")"
)
nong_df["tien_hoan_trieu"] = (nong_df["tien_hoan"] / 1e6).round(2)
nong_df["tiet_kiem_trieu"] = (nong_df["tiet_kiem"] / 1e6).round(2)

with st.container(border=True):
    st.subheader(f"Điểm nóng ưu tiên xử lý trước (tổ hợp Vùng × Ngành × Nhóm ≥ 10 ca, e = {e_pct}%)")
    if nong_df.empty:
        st.info("Không có tổ hợp Vùng × Ngành × Nhóm nào đạt từ 10 ca trở lên.", title="Không có điểm nóng")
    else:
        c_chart, c_data = st.columns([1, 1])
        with c_chart:
            top10_nong = nong_df.head(10)
            chart_nong = (
                alt.Chart(top10_nong)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("tiet_kiem_trieu:Q", title="Tiết kiệm ước tính (triệu VNĐ)"),
                    y=alt.Y("diem_nong_nhan:N", sort="-x", title=None),
                    color=alt.Color("nhom:N", title="Nhóm"),
                    tooltip=[
                        alt.Tooltip("region:N", title="Vùng"),
                        alt.Tooltip("category:N", title="Ngành hàng"),
                        alt.Tooltip("nhom:N", title="Nhóm nguyên nhân"),
                        alt.Tooltip("so_ca:Q", title="Số ca trả", format=","),
                        alt.Tooltip("tien_hoan_trieu:Q", title="Tiền hoàn gốc (triệu)", format=".2f"),
                        alt.Tooltip("tiet_kiem_trieu:Q", title="Tiết kiệm (triệu)", format=".2f"),
                        alt.Tooltip("giai_phap:N", title="Giải pháp"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(
                chart_nong,
                alt="Top 10 điểm nóng Vùng nhân Ngành nhân Nhóm có mức tiết kiệm ước tính cao nhất",
            )

        with c_data:
            st.dataframe(
                nong_df[
                    [
                        "region",
                        "category",
                        "nhom",
                        "so_ca",
                        "tien_hoan_trieu",
                        "tiet_kiem_trieu",
                        "giai_phap",
                    ]
                ],
                hide_index=True,
                column_config={
                    "region": st.column_config.TextColumn("Vùng"),
                    "category": st.column_config.TextColumn("Ngành hàng"),
                    "nhom": st.column_config.TextColumn("Nhóm"),
                    "so_ca": st.column_config.NumberColumn("Số ca", format="%d"),
                    "tien_hoan_trieu": st.column_config.NumberColumn("Tiền hoàn (triệu)", format="%.2f"),
                    "tiet_kiem_trieu": st.column_config.NumberColumn("Tiết kiệm (triệu)", format="%.2f"),
                    "giai_phap": st.column_config.TextColumn("Giải pháp trọng tâm"),
                },
                alt="Bảng danh sách các điểm nóng Vùng nhân Ngành nhân Nhóm nguyên nhân",
            )

# --- Kiểm định JSON Schema & Xuất gói JSON cho AI ---
payload_chuan, schema_ok, schema_msg = build_validated_json_payload(
    don, ca_mp, returns_ev, e_val, s_val, u_val
)

kq_cod_live = wmp.cod_thuc_te(don, ts, s_val, u_val, q_val)
(ci_low, ci_high), xs_lai = wmp.khoang_tin_cay(don, s_val, u_val, q_val)

payload_ai = dict(payload_chuan)
payload_ai["kich_ban_dang_chon"] = {
    "pham_vi_vung": st.session_state.get("sim_vung"),
    "nganh": st.session_state.get("sim_nganh"),
    "tinh": st.session_state.get("sim_tinh"),
    "e": e_val,
    "s": s_val,
    "u": u_val,
    "q": q_val,
    "cod_thuc_te": kq_cod_live,
    "khoang_bootstrap_90_vnd": [round(float(ci_low)), round(float(ci_high))],
    "xac_suat_co_lai": round(float(xs_lai), 4),
}
payload_ai["diem_nong"] = nong_df[
    ["region", "category", "nhom", "so_ca", "tien_hoan", "tiet_kiem", "giai_phap"]
].to_dict("records")

with st.container(border=True):
    st.subheader("Kiểm định JSON Schema & Bàn giao gói dữ liệu cho AI")
    if schema_ok:
        st.success(
            f"Trạng thái kiểm định: **{schema_msg}**. Gói dữ liệu gồm đầy đủ 8 khối bắt buộc "
            "(`meta`, `tong_quan`, `phan_tich`, `ho_so_cum`, `giai_phap`, `mo_phong_1`, `mo_phong_2`, `uu_tien`).",
            title="Kiểm định JSON Schema đạt chuẩn",
            icon=":material/check_circle:",
        )
    else:
        st.error(
            f"Phát hiện lỗi Schema: {schema_msg}",
            title="Kiểm định JSON Schema thất bại",
        )

    b1, b2, b3 = st.columns(3)
    b1.download_button(
        "Tải ecominsight_ket_qua.json (Chuẩn Schema)",
        data=json.dumps(payload_chuan, ensure_ascii=False, indent=2, allow_nan=False),
        file_name="ecominsight_ket_qua.json",
        mime="application/json",
        type="primary",
        icon=":material/download:",
        width="stretch",
    )
    b2.download_button(
        "Tải ecominsight_ai.json (Kèm kịch bản & Điểm nóng)",
        data=json.dumps(payload_ai, ensure_ascii=False, indent=2, allow_nan=False),
        file_name="ecominsight_ai.json",
        mime="application/json",
        icon=":material/rocket_launch:",
        width="stretch",
    )
    b3.download_button(
        "Tải ecominsight_schema.json",
        data=json.dumps(mp.SCHEMA, ensure_ascii=False, indent=2),
        file_name="ecominsight_schema.json",
        mime="application/json",
        icon=":material/verified:",
        width="stretch",
    )

    with st.expander("Xem trước cấu trúc gói JSON bàn giao cho AI", icon=":material/info:"):
        st.json(
            {
                "meta": payload_ai["meta"],
                "tong_quan": payload_ai["tong_quan"],
                "kich_ban_dang_chon": payload_ai["kich_ban_dang_chon"],
                "uu_tien": payload_ai["uu_tien"],
                "so_diem_nong": len(payload_ai["diem_nong"]),
                "so_giai_phap": len(payload_ai["giai_phap"]),
            }
        )
