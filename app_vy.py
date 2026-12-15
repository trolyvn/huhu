"""
EcomInsight - Trang 4 (Phân cụm) và Trang 5 (Giải pháp tự động) - phần của Huỳnh Ngọc Tường Vy

Chạy:   streamlit run app_vy.py   (đặt 2 file orders_delivered_clean.csv và returns_clean.csv cùng thư mục)
Cần:    ecominsight_phan_cum_luat.py nằm cùng thư mục
        pip install streamlit plotly pandas numpy scikit-learn

Khi ghép vào app 7 trang của cả nhóm, chỉ cần copy hai hàm trang_4_phan_cum() và
trang_5_giai_phap() sang file chính, và thay hàm tai_du_lieu() bằng dữ liệu đã làm sạch của nhóm trưởng.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ecominsight_phan_cum_luat as ev

st.set_page_config(page_title="EcomInsight – Phân cụm & Giải pháp", layout="wide")
TAT_CA_NGANH = "Tất cả ngành hàng"
DATA_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# DỮ LIỆU
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def doc_csv(file_bytes: bytes) -> pd.DataFrame:
    import io

    return pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def du_lieu_mau():
    return ev.tao_du_lieu_mau()


@st.cache_data(show_spinner=False)
def doc_du_lieu_that():
    return ev.doc_du_lieu(DATA_DIR)


def tai_du_lieu():
    """
    Ưu tiên đọc orders_delivered_clean.csv và returns_clean.csv nằm cùng thư mục với app.
    Nếu không có thì cho tải 2 file lên ở thanh bên (đã ở định dạng của mô-đun), hoặc dùng dữ liệu mẫu.
    """
    if (DATA_DIR / "orders_delivered_clean.csv").exists() and (DATA_DIR / "returns_clean.csv").exists():
        r, d = doc_du_lieu_that()
        st.sidebar.success("Đã đọc dữ liệu sạch: 1.600 đơn đã giao, 409 ca trả.")
        return r, d, False
    st.sidebar.header("Dữ liệu")
    f_ret = st.sidebar.file_uploader("returns (định dạng mô-đun)", type="csv")
    f_del = st.sidebar.file_uploader("đơn đã giao (định dạng mô-đun)", type="csv")
    if f_ret is not None and f_del is not None:
        return doc_csv(f_ret.getvalue()), doc_csv(f_del.getvalue()), False
    st.sidebar.info("Không thấy file dữ liệu → đang dùng DỮ LIỆU MẪU ngẫu nhiên (chỉ để thử giao diện).")
    r, d = du_lieu_mau()
    return r, d, True


@st.cache_data(show_spinner=False)
def chay_phan_cum(returns: pd.DataFrame, k):
    return ev.phan_cum(returns, k=k)


@st.cache_data(show_spinner=False)
def chay_luat(returns: pd.DataFrame, delivered: pd.DataFrame, vung):
    return ev.luat_giai_phap(returns, delivered, vung=vung)


# ----------------------------------------------------------------------------
# TRANG 4 - PHÂN CỤM
# ----------------------------------------------------------------------------
def trang_4_phan_cum(returns: pd.DataFrame):
    st.title("Trang 4 – Phân cụm các ca trả hàng")
    st.caption("K-Means trên nhóm nguyên nhân, ngành hàng, kênh bán, vùng, phương thức thanh toán, "
               "số lượng trả, tiền hoàn và số ngày đến khi trả.")

    mac_dinh = chay_phan_cum(returns, None)
    k_tot = mac_dinh["k_toi_uu"]

    k = st.slider("Số cụm k", ev.K_MIN, ev.K_MAX, k_tot,
                  help=f"Silhouette cao nhất tại k = {k_tot}")
    kq = mac_dinh if k == k_tot else chay_phan_cum(returns, k)

    c1, c2, c3 = st.columns(3)
    c1.metric("Số ca trả", f"{len(returns):,}".replace(",", "."))
    c2.metric("k tối ưu theo Silhouette", k_tot)
    c3.metric(f"Silhouette tại k = {k}", f"{kq['silhouette_k_dung']:.3f}".replace(".", ","))

    if k != k_tot:
        st.warning(f"Bạn đang xem k = {k}, khác k tối ưu theo Silhouette ({k_tot}).")

    # Silhouette theo k
    sil = kq["silhouette_theo_k"]
    fig_s = go.Figure(go.Scatter(x=sil["k"], y=sil["silhouette"], mode="lines+markers"))
    fig_s.add_vline(x=k_tot, line_dash="dash", annotation_text="k tối ưu")
    fig_s.update_layout(title="Hệ số Silhouette theo số cụm", xaxis_title="k",
                        yaxis_title="Silhouette", height=320, margin=dict(t=50, b=30))
    fig_s.update_xaxes(dtick=1)

    # % ca so với % tiền hoàn
    hs = kq["ho_so_cum"]
    nhan = [f"Cụm {c}" for c in hs["cum"]]
    fig_c = go.Figure()
    fig_c.add_bar(x=nhan, y=hs["ty_le_ca"] * 100, name="% số ca")
    fig_c.add_bar(x=nhan, y=hs["ty_le_tien_hoan"] * 100, name="% tiền hoàn")
    fig_c.update_layout(barmode="group", title="% số ca so với % tiền hoàn của từng cụm",
                        yaxis_title="%", height=320, margin=dict(t=50, b=30))

    g1, g2 = st.columns(2)
    g1.plotly_chart(fig_s, use_container_width=True)
    g2.plotly_chart(fig_c, use_container_width=True)

    st.subheader("Hồ sơ các cụm (xếp theo tiền hoàn)")
    bang = pd.DataFrame({
        "Cụm": hs["cum"],
        "Tên cụm": hs["ten_cum"],
        "Số ca": hs["so_ca"],
        "% ca": (hs["ty_le_ca"] * 100).round(1),
        "Tiền hoàn (triệu)": hs["tien_hoan_trieu"].round(1),
        "% tiền hoàn": (hs["ty_le_tien_hoan"] * 100).round(1),
        "Tiền hoàn TB/ca (nghìn)": hs["tien_hoan_tb_nghin"].round(0),
        "Ngày trả TB": hs["ngay_tra_tb"].round(1),
        "SL trả TB": hs["sl_tra_tb"].round(2),
        "Nhóm nguyên nhân chính": hs["nhom_chinh"] + " (" + (hs["ty_le_nhom_chinh"] * 100).round(0).astype(int).astype(str) + "%)",
        "Ngành nổi bật": hs["nganh_noi_bat"] + " (" + (hs["ty_le_nganh_noi_bat"] * 100).round(0).astype(int).astype(str) + "%)",
        "% COD": (hs["ty_le_cod"] * 100).round(0),
    })
    st.dataframe(bang, use_container_width=True, hide_index=True)

    # Cụm đáng chú ý nhất: tiền hoàn/ca cao nhất
    top = hs.loc[hs["tien_hoan_tb_nghin"].idxmax()]
    st.info(
        f"Cụm **{int(top['cum'])}** ({top['ten_cum']}) chỉ chiếm {top['ty_le_ca'] * 100:.1f}% số ca "
        f"nhưng {top['ty_le_tien_hoan'] * 100:.1f}% tiền hoàn, với "
        f"{top['tien_hoan_tb_nghin']:,.0f} nghìn đồng mỗi ca.".replace(",", ".")
    )
    st.caption("Các cụm có thể chồng lấn; giải pháp ở trang 5 gán theo nhóm nguyên nhân, "
               "cụm dùng để chọn đối tượng ưu tiên.")

    with st.expander("Danh sách ca trả theo cụm"):
        chon = st.multiselect("Lọc theo cụm", sorted(kq["gan_cum"]["cum"].unique()),
                              default=sorted(kq["gan_cum"]["cum"].unique()))
        ds = kq["gan_cum"][kq["gan_cum"]["cum"].isin(chon)]
        st.dataframe(ds, use_container_width=True, hide_index=True)
        st.download_button("Tải CSV ca trả đã gán cụm", ds.to_csv(index=False).encode("utf-8-sig"),
                           "ca_tra_gan_cum.csv", "text/csv")


# ----------------------------------------------------------------------------
# TRANG 5 - GIẢI PHÁP TỰ ĐỘNG
# ----------------------------------------------------------------------------
def trang_5_giai_phap(returns: pd.DataFrame, delivered: pd.DataFrame):
    st.title("Trang 5 – Giải pháp tự động")
    st.caption("Mỗi phân khúc (ngành hàng, lọc thêm vùng) có từ 10 ca trả trở lên được áp dụng 4 luật: "
               "≥ 40% ca → giải pháp chính, 30–40% → phụ; COD cao hơn trả trước ≥ 5 điểm % → thêm nhóm D; "
               "xếp ưu tiên theo tiền hoàn; xuất thành câu kèm KPI.")

    c1, c2 = st.columns(2)
    nganh_ds = [TAT_CA_NGANH] + sorted(returns["category"].unique())
    vung_ds = ["Cả nước"] + sorted(returns["region"].unique())
    nganh = c1.selectbox("Ngành hàng", nganh_ds)
    vung = c2.selectbox("Vùng", vung_ds)

    gp = chay_luat(returns, delivered, None if vung == "Cả nước" else vung)
    if gp.empty:
        st.warning("Không phân khúc nào đủ 10 ca trả trong phạm vi đã chọn.")
        return
    if nganh != TAT_CA_NGANH:
        gp = gp[gp["nganh_hang"] == nganh]
    if gp.empty:
        st.warning(f"Ngành {nganh} có dưới {ev.MIN_CASES_SEGMENT} ca trả trong phạm vi này, "
                   "nên hệ thống không sinh giải pháp.")
        return

    cod = ev.ty_le_cod_va_tra_truoc(returns, delivered, vung=None if vung == "Cả nước" else vung)
    m1, m2, m3 = st.columns(3)
    m1.metric("Số giải pháp", len(gp))
    m2.metric("Tỷ lệ trả COD", f"{cod['p_cod']:.1f}%".replace(".", ","))
    m3.metric("Tỷ lệ trả trước", f"{cod['p_tt']:.1f}%".replace(".", ","),
              delta=f"{cod['chenh']:.1f} điểm % (COD cao hơn)".replace(".", ","), delta_color="inverse")

    st.subheader("Đề xuất (xếp theo mức ưu tiên)")
    for _, r in gp.iterrows():
        nhan = {"Chính": "🔴 Chính", "Phụ": "🟠 Phụ", "Theo luật COD": "🔵 Luật COD"}[r["loai"]]
        with st.container(border=True):
            st.markdown(f"**#{int(r['uu_tien'])} · {nhan}** · Bộ phận: {r['bo_phan']}")
            st.write(r["cau_de_xuat"])
            if r["ghi_chu"]:
                st.caption(r["ghi_chu"])

    st.subheader("Bảng chi tiết")
    bang = pd.DataFrame({
        "Ưu tiên": gp["uu_tien"],
        "Ngành hàng": gp["nganh_hang"],
        "Nhóm": gp["nhom"] + ". " + gp["ten_nhom"],
        "Tỷ trọng ca (%)": (gp["ty_trong_ca"] * 100).round(1),
        "Tiền hoàn nhóm (triệu)": gp["tien_hoan_nhom_trieu"].round(1),
        "Loại": gp["loai"],
        "Bộ phận": gp["bo_phan"],
        "Giải pháp": gp["giai_phap"],
        "KPI theo dõi": gp["kpi"],
    })
    st.dataframe(bang, use_container_width=True, hide_index=True)

    st.download_button("Tải CSV giải pháp", gp.to_csv(index=False).encode("utf-8-sig"),
                       "giai_phap_tu_dong.csv", "text/csv")


# ----------------------------------------------------------------------------
# ĐIỀU HƯỚNG
# ----------------------------------------------------------------------------
def main():
    returns, delivered, la_mau = tai_du_lieu()
    try:
        returns = ev.chuan_bi_returns(returns)
    except ValueError as e:
        st.error(f"Dữ liệu returns chưa đúng định dạng: {e}")
        st.stop()
    if la_mau:
        st.warning("Đang hiển thị dữ liệu mẫu ngẫu nhiên – số liệu này KHÔNG dùng cho báo cáo.")

    trang = st.sidebar.radio("Trang", ["4. Phân cụm", "5. Giải pháp tự động"])
    if trang.startswith("4"):
        trang_4_phan_cum(returns)
    else:
        trang_5_giai_phap(returns, delivered)


if __name__ == "__main__":
    main()
