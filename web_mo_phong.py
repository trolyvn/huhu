"""Phần của Kim Khuê (5.2 - 5.4) chạy trên web. Dùng chung logic với mo_phong.py.

pip install streamlit pandas numpy plotly jsonschema
streamlit run web_mo_phong.py
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import mo_phong as m


def cod_thuc_te(don, ts, s, u, q):
    """Mô phỏng 2 có tính q = tỷ lệ đơn vốn đã trả trước cũng được hưởng ưu đãi."""
    kq = m.mo_phong_cod(ts, s, u)
    tt = don[don["payment_method"] != "COD"]
    lan = len(tt) * q * u * tt["gia_tri_don"].mean() if s > 0 else 0
    kq["chi_phi_lan_vnd"] = round(lan)
    kq["loi_ich_thuc_vnd"] = round(kq["loi_ich_rong_vnd"] - lan)
    return kq


@st.cache_data
def khoang_tin_cay(don, s, u, q, lan_lap=2000, seed=42):
    """Bootstrap 90%: lấy mẫu lại đơn hàng để xem lợi ích dao động bao nhiêu."""
    rng = np.random.default_rng(seed)
    cod = don[don["payment_method"] == "COD"]
    tt = don[don["payment_method"] != "COD"]
    hoan = cod["refund_amount_clean"].fillna(0).to_numpy()
    tra = cod["is_returned"].to_numpy()
    gia = cod["gia_tri_don"].to_numpy()
    i = rng.integers(0, len(cod), (lan_lap, len(cod)))
    p_cod = tra[i].mean(axis=1)
    R = hoan[i].sum(axis=1) / np.maximum(tra[i].sum(axis=1), 1)
    p_tt = rng.binomial(len(tt), tt["is_returned"].mean(), lan_lap) / len(tt)
    loi = (len(cod) * s * (np.maximum(p_cod - p_tt, 0) * R - u * gia[i].mean(axis=1))
           - len(tt) * q * u * tt["gia_tri_don"].mean() * (s > 0))
    return np.percentile(loi, [5, 95]), float((loi > 0).mean())


def diem_nong(ca, e):
    """Vùng x ngành x nhóm nên làm trước; chỉ giữ tổ hợp đủ 10 ca."""
    g = (ca.groupby(["region", "category", "nhom"])["refund_amount_clean"]
         .agg(so_ca="size", tien_hoan="sum").reset_index())
    g = g[g["so_ca"] >= m.NGUONG_CA].copy()
    g["tiet_kiem"] = (g["tien_hoan"] * e).round()
    g["giai_phap"] = g["nhom"].map(lambda k: m.THU_VIEN[k][2])
    return g.sort_values("tiet_kiem", ascending=False)


def tr(x):
    return f"{x / 1e6:,.1f} triệu"


def main():
    st.set_page_config(page_title="EcomInsight: mô phỏng", layout="wide")
    st.title("Nếu làm thì tiết kiệm được bao nhiêu?")
    don, ca = st.cache_data(m.doc_du_lieu)()
    t1, t2, t3 = st.tabs(["Giảm theo nguyên nhân", "COD sang trả trước", "Ưu tiên và JSON"])

    with t1:
        c1, c2, c3 = st.columns(3)
        vung = c1.selectbox("Vùng", ["Tất cả"] + sorted(ca["region"].unique()))
        nganh = c2.selectbox("Ngành hàng", ["Tất cả"] + sorted(ca["category"].unique()))
        e = c3.slider("Tỷ lệ ca trả ngăn được (%)", 0, 50, 20, 5) / 100
        v = None if vung == "Tất cả" else vung
        n = None if nganh == "Tất cả" else nganh
        df = pd.DataFrame([m.mo_phong_nhom(ca, k, e, v, n) for k in m.THU_VIEN])
        df["Nhóm"] = df["nhom"].map(lambda k: f"{k}. {m.THU_VIEN[k][0]}")
        a, b = st.columns(2)
        a.metric("Tiền hoàn trong phạm vi", tr(df["R_vnd"].sum()))
        b.metric("Tiết kiệm ước tính", tr(df["tiet_kiem_vnd"].sum()))
        st.plotly_chart(px.bar(df.sort_values("tiet_kiem_vnd"), x="tiet_kiem_vnd", y="Nhóm",
                               orientation="h", labels={"tiet_kiem_vnd": "VNĐ"}))
        if df["canh_bao_mau_nho"].any():
            st.warning("Nhóm dưới 10 ca, chưa nên kết luận: "
                       + ", ".join(df.loc[df["canh_bao_mau_nho"], "nhom"]))

    ts = m.tham_so_cod(don, ca)
    with t2:
        c1, c2, c3 = st.columns(3)
        s = c1.slider("Đơn COD chuyển đổi (%)", 0, 50, 20, 5) / 100
        u = c2.slider("Ưu đãi (% giá trị đơn)", 0.0, 10.0, 2.5, 0.5) / 100
        q = c3.slider("Đơn trả trước cũng hưởng ưu đãi (%)", 0, 100, 0, 10) / 100
        kq = cod_thuc_te(don, ts, s, u, q)
        (thap, cao), xs = khoang_tin_cay(don, s, u, q)
        a, b, c = st.columns(3)
        a.metric("Tiền hoàn giảm", tr(kq["tien_hoan_giam_vnd"]))
        b.metric("Tổng chi phí ưu đãi", tr(kq["chi_phi_uu_dai_vnd"] + kq["chi_phi_lan_vnd"]))
        c.metric("Lợi ích ròng", tr(kq["loi_ich_thuc_vnd"]))
        st.write(f"Khoảng 90%: từ {tr(thap)} đến {tr(cao)}. "
                 f"Tỷ lệ lần mô phỏng có lãi: {xs:.0%}.")
        st.caption("Khoảng này chỉ phản ánh dao động do lấy mẫu, không chứng minh ưu đãi "
                   "sẽ làm khách bớt trả hàng.")
        ss = [0.1, 0.2, 0.3, 0.4, 0.5]
        uu = [0.01, 0.02, 0.025, 0.03, 0.05, 0.08, 0.1]
        luoi = [[cod_thuc_te(don, ts, i, j, q)["loi_ich_thuc_vnd"] / 1e6 for j in uu] for i in ss]
        st.plotly_chart(px.imshow(
            np.round(luoi, 1), x=[f"{j:.1%}" for j in uu], y=[f"{i:.0%}" for i in ss],
            text_auto=True, color_continuous_scale="RdBu", color_continuous_midpoint=0,
            labels={"x": "Ưu đãi", "y": "Chuyển đổi", "color": "Triệu VNĐ"}))

    with t3:
        uu_tien = pd.DataFrame(m.thu_tu_uu_tien(ca, ts))
        st.subheader("Thứ tự triển khai")
        st.dataframe(uu_tien, hide_index=True)
        st.subheader("Nơi nên làm trước (e = 20%)")
        nong = diem_nong(ca, 0.2)
        st.dataframe(nong, hide_index=True)
        goc = m.BASE / "ecominsight_ket_qua.json"
        if goc.exists():
            goi = json.loads(goc.read_text(encoding="utf-8"))
            goi["kich_ban_dang_chon"] = {"pham_vi_vung": v, "nganh": n, "e": e,
                                         "cod": kq, "khoang_90_vnd": [round(thap), round(cao)]}
            goi["diem_nong"] = nong.to_dict("records")
            st.download_button("Tải JSON cho AI",
                               json.dumps(goi, ensure_ascii=False, indent=2),
                               "ecominsight_ai.json", "application/json")
        else:
            st.info("Chạy python mo_phong.py trước để tạo JSON gốc.")


if __name__ == "__main__":
    main()
