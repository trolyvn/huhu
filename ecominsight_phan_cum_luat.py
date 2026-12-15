"""
EcomInsight - Mô-đun của Huỳnh Ngọc Tường Vy
    Phần 4.3  Phân cụm các ca trả hàng (K-Means, Silhouette k in [3, 8], hồ sơ cụm)
    Phần 5.1  Luật giải pháp tự động (4 luật, thư viện giải pháp, KPI, xếp ưu tiên theo tiền hoàn)

Đầu vào: dữ liệu ĐÃ làm sạch do nhóm trưởng cung cấp (409 đơn trả, 1 dòng/đơn).

  returns  (DataFrame, 409 dòng) gồm các cột:
      order_id, category, order_source, region, payment_method,
      return_reason (hoặc nhom_nguyen_nhan = A/B/C/D nếu đã có),
      return_quantity, refund_amount (VNĐ), days_to_return (số ngày từ lúc nhận đến lúc trả)

  delivered (DataFrame, 1.600 đơn đã giao) gồm các cột:
      order_id, category, region, payment_method
      -> chỉ dùng cho luật COD (tính tỷ lệ trả COD so với trả trước)

Chạy:
    python ecominsight_phan_cum_luat.py --data . --out ket_qua      # dữ liệu thật (đặt 2 file CSV cùng thư mục)
    python ecominsight_phan_cum_luat.py --demo                      # dữ liệu mẫu ngẫu nhiên
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# 1. THAM SỐ (khớp với thuyết minh)
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
K_MIN, K_MAX = 3, 8              # khoảng số cụm xét bằng Silhouette
MIN_CASES_SEGMENT = 10           # phân khúc phải có >= 10 ca trả mới chạy luật
THRESH_MAIN = 0.40               # luật 1: >= 40% số ca -> giải pháp chính
THRESH_SECOND = 0.30             # luật 1: 30% đến < 40% -> giải pháp phụ
COD_GAP_PP = 5.0                 # luật 2: COD cao hơn trả trước >= 5 điểm % -> thêm nhóm D
MIN_ORDERS_COD_GROUP = 30        # nhóm thanh toán < 30 đơn thì không đủ tin cậy

NHOM_TEN = {
    "A": "Sai lệch kỳ vọng",
    "B": "Lỗi đóng gói & kho",
    "C": "Chất lượng & vận chuyển",
    "D": "Hành vi người mua",
}

# 7 lý do gốc -> 4 nhóm (Bảng 4.2). Nếu returns đã có cột nhom_nguyen_nhan thì không dùng.
REASON_TO_GROUP = {
    # tên lý do trong dữ liệu thật (returns_clean.csv)
    "không vừa kích cỡ (size)": "A",
    "sản phẩm không giống mô tả": "A",
    "giao sai mẫu mã hoặc màu sắc": "B",
    "thiếu phụ kiện hoặc quà tặng kèm": "B",
    "hư hỏng, móp méo trong quá trình vận chuyển": "C",
    "sản phẩm bị lỗi kỹ thuật từ nhà sản xuất": "C",
    "đổi ý không còn nhu cầu sử dụng": "D",
    # tên rút gọn trong thuyết minh (Bảng 4.2)
    "không vừa size": "A",
    "không giống mô tả": "A",
    "hư hỏng khi vận chuyển": "C",
    "lỗi nhà sản xuất": "C",
    "giao sai mẫu/màu": "B",
    "thiếu phụ kiện": "B",
    "đổi ý": "D",
}

# Thư viện giải pháp (Bảng 5.1). de_xuat_ngan dùng trong câu đề xuất tự động.
THU_VIEN_GIAI_PHAP = {
    "A": {
        "bo_phan": "Nội dung sản phẩm",
        "giai_phap": "Bảng size theo số đo; ảnh thật, video cận chất liệu; gợi ý size khi đặt",
        "de_xuat_ngan": "bảng size theo số đo, ảnh thật, video cận chất liệu, gợi ý size khi đặt",
        "kpi": "Tỷ lệ trả do sai size, khác mô tả",
    },
    "B": {
        "bo_phan": "Kho",
        "giai_phap": "Quét mã vạch đối chiếu SKU; quay video đóng gói",
        "de_xuat_ngan": "quét mã vạch đối chiếu SKU, quay video đóng gói",
        "kpi": "Tỷ lệ giao sai mẫu, thiếu phụ kiện",
    },
    "C": {
        "bo_phan": "QC, vận chuyển",
        "giai_phap": "Siết QC đầu vào; bọc chống sốc 2 lớp; kiểm tra hàng trên 2 triệu trước khi giao",
        "de_xuat_ngan": "siết QC, bọc chống sốc, kiểm tra hàng trên 2 triệu trước khi giao",
        "kpi": "Tỷ lệ lỗi, hư hỏng",
    },
    "D": {
        "bo_phan": "Chính sách bán hàng",
        "giai_phap": "Gọi xác nhận đơn COD; ưu đãi 2–3% khi trả trước",
        "de_xuat_ngan": "gọi xác nhận đơn COD, ưu đãi 2–3% khi trả trước",
        "kpi": "Tỷ lệ đơn trả trước",
    },
}

CAT_FEATURES = ["nhom_nguyen_nhan", "category", "order_source", "region", "payment_method"]
NUM_FEATURES = ["return_quantity", "refund_amount", "days_to_return"]


# ----------------------------------------------------------------------------
# 2. TIỆN ÍCH
# ----------------------------------------------------------------------------
def vn(x: float, nd: int = 1) -> str:
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:,.{nd}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _is_cod(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper().eq("COD")


def doc_du_lieu(base: str | Path = "."):
    """
    Đọc 2 bảng sạch của nhóm (orders_delivered_clean.csv, returns_clean.csv) và đổi về
    định dạng mà mô-đun cần.
      - days_to_return = số ngày NGUYÊN từ ngày giao đến ngày trả (Timedelta.days, làm tròn xuống)
      - return_quantity = return_qty_clean, refund_amount = refund_amount_clean
    Trả về (returns, delivered).
    """
    base = Path(base)
    don = pd.read_csv(base / "orders_delivered_clean.csv", encoding="utf-8-sig")
    tra = pd.read_csv(base / "returns_clean.csv", encoding="utf-8-sig")
    if don["order_id"].duplicated().any() or tra["order_id"].duplicated().any():
        raise ValueError("order_id bị trùng trong dữ liệu sạch")
    ca = tra[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean", "return_date_dt"]].merge(
        don[["order_id", "category", "order_source", "region", "payment_method", "delivery_date"]],
        on="order_id", how="left", validate="one_to_one",
    )
    if ca[["category", "region"]].isna().any().any():
        raise ValueError("Có ca trả không khớp đơn đã giao")
    ca["days_to_return"] = (
        pd.to_datetime(ca["return_date_dt"]) - pd.to_datetime(ca["delivery_date"])
    ).dt.days.astype(float)
    ca = ca.rename(columns={"return_qty_clean": "return_quantity", "refund_amount_clean": "refund_amount"})
    ca = ca.drop(columns=["return_date_dt", "delivery_date"])
    delivered = don[["order_id", "category", "region", "payment_method"]].copy()
    return ca, delivered


def chuan_bi_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra cột bắt buộc, thêm cột nhom_nguyen_nhan nếu chưa có."""
    df = returns.copy()
    if "nhom_nguyen_nhan" not in df.columns:
        if "return_reason" not in df.columns:
            raise ValueError("Thiếu cột return_reason hoặc nhom_nguyen_nhan.")
        key = df["return_reason"].astype(str).str.strip().str.lower()
        df["nhom_nguyen_nhan"] = key.map(REASON_TO_GROUP)
        chua_map = sorted(df.loc[df["nhom_nguyen_nhan"].isna(), "return_reason"].astype(str).unique())
        if chua_map:
            raise ValueError(
                "Lý do trả chưa có trong REASON_TO_GROUP: "
                f"{chua_map}. Hãy bổ sung ánh xạ (xem Bảng 4.2)."
            )
    thieu = [c for c in CAT_FEATURES + NUM_FEATURES if c not in df.columns]
    if thieu:
        raise ValueError(f"Thiếu cột: {thieu}")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 3. PHẦN 4.3 - PHÂN CỤM K-MEANS
# ----------------------------------------------------------------------------
def xay_dung_dac_trung(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Biến số: chuẩn hóa z-score. Biến phân loại: one-hot (0/1)."""
    x_num = StandardScaler().fit_transform(df[NUM_FEATURES].astype(float))
    x_cat = pd.get_dummies(df[CAT_FEATURES].astype(str), dtype=float)
    names = NUM_FEATURES + list(x_cat.columns)
    return np.hstack([x_num, x_cat.to_numpy()]), names


def _kmeans(x: np.ndarray, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(x)


def chon_so_cum(x: np.ndarray, k_min: int = K_MIN, k_max: int = K_MAX) -> tuple[int, pd.DataFrame]:
    """Chạy K-Means cho k trong [k_min, k_max], chọn k có Silhouette cao nhất."""
    rows = []
    for k in range(k_min, k_max + 1):
        labels = _kmeans(x, k).labels_
        rows.append({"k": k, "silhouette": float(silhouette_score(x, labels))})
    bang = pd.DataFrame(rows)
    k_tot = int(bang.loc[bang["silhouette"].idxmax(), "k"])
    bang["duoc_chon"] = bang["k"].eq(k_tot)
    return k_tot, bang


def _dat_ten_cum(st: dict, tong: dict) -> str:
    """Gợi ý tên cụm theo đặc điểm nổi bật nhất so với toàn bộ 409 ca (có thể đổi tay)."""
    r_tien = st["tien_hoan_tb"] / tong["tien_hoan_tb"]
    r_sl = st["sl_tra_tb"] / tong["sl_tra_tb"]
    r_ngay = st["ngay_tra_tb"] / max(tong["ngay_tra_tb"], 1e-9)
    noi_bat = max(("tien", r_tien), ("sl", r_sl), ("ngay", r_ngay), key=lambda t: t[1])
    if noi_bat[1] >= 1.3:
        if noi_bat[0] == "tien":
            ngan = st["nganh_noi_bat"].split(" &")[0]
            hau_to = " bị lỗi, hư hỏng" if st["nhom_chinh"] == "C" else ""
            return f"{ngan} giá trị cao{hau_to}"
        if noi_bat[0] == "sl":
            return "Trả nhiều sản phẩm"
        return "Trả muộn"
    if r_ngay < 1 and r_tien < 1:
        return "Trả nhanh, giá trị thấp"
    return "Cụm hỗn hợp"


def lap_ho_so_cum(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Hồ sơ đặc trưng từng cụm, xếp theo tiền hoàn giảm dần và đánh số lại 1..k."""
    d = df.copy()
    d["_c"] = labels
    tong = {
        "tien_hoan_tb": d["refund_amount"].mean(),
        "sl_tra_tb": d["return_quantity"].mean(),
        "ngay_tra_tb": d["days_to_return"].mean(),
    }
    tong_ca, tong_tien = len(d), d["refund_amount"].sum()
    rows = []
    for c, g in d.groupby("_c"):
        nhom_vc = g["nhom_nguyen_nhan"].value_counts(normalize=True)
        nganh_vc = g["category"].value_counts(normalize=True)
        st = {
            "cum_goc": c,
            "so_ca": len(g),
            "ty_le_ca": len(g) / tong_ca,
            "tien_hoan_trieu": g["refund_amount"].sum() / 1e6,
            "ty_le_tien_hoan": g["refund_amount"].sum() / tong_tien,
            "tien_hoan_tb": g["refund_amount"].mean(),
            "ngay_tra_tb": g["days_to_return"].mean(),
            "sl_tra_tb": g["return_quantity"].mean(),
            "nhom_chinh": nhom_vc.index[0],
            "ty_le_nhom_chinh": nhom_vc.iloc[0],
            "nganh_noi_bat": nganh_vc.index[0],
            "ty_le_nganh_noi_bat": nganh_vc.iloc[0],
            "ty_le_cod": _is_cod(g["payment_method"]).mean(),
        }
        st["ten_cum"] = _dat_ten_cum(st, tong)
        rows.append(st)
    hs = pd.DataFrame(rows).sort_values("tien_hoan_trieu", ascending=False).reset_index(drop=True)
    hs.insert(0, "cum", np.arange(1, len(hs) + 1))
    # tránh trùng tên cụm
    dem = hs["ten_cum"].value_counts()
    for ten in dem[dem > 1].index:
        idx = hs.index[hs["ten_cum"] == ten]
        for j, i in enumerate(idx, 1):
            hs.loc[i, "ten_cum"] = f"{ten} ({j})"
    hs["tien_hoan_tb_nghin"] = hs["tien_hoan_tb"] / 1e3
    return hs.drop(columns=["tien_hoan_tb"])


def phan_cum(returns: pd.DataFrame, k: int | None = None) -> dict:
    """
    Phân cụm K-Means.
      k=None  -> tự chọn k theo Silhouette trong [3, 8]
      k=int   -> dùng k người dùng chọn (thanh trượt ở trang 4 Streamlit)
    Trả về dict: k, silhouette_theo_k, ho_so_cum, gan_cum (returns + cột cum).
    """
    df = chuan_bi_returns(returns)
    x, _ = xay_dung_dac_trung(df)
    k_tot, bang_sil = chon_so_cum(x)
    k_dung = k_tot if k is None else int(k)
    km = _kmeans(x, k_dung)
    ho_so = lap_ho_so_cum(df, km.labels_)
    # ánh xạ nhãn gốc -> số thứ tự cụm sau khi xếp
    map_cum = dict(zip(ho_so["cum_goc"], ho_so["cum"]))
    df["cum"] = pd.Series(km.labels_).map(map_cum).to_numpy()
    ten = dict(zip(ho_so["cum"], ho_so["ten_cum"]))
    df["ten_cum"] = df["cum"].map(ten)
    return {
        "k": k_dung,
        "k_toi_uu": k_tot,
        "silhouette_theo_k": bang_sil,
        "silhouette_k_dung": float(silhouette_score(x, km.labels_)),
        "ho_so_cum": ho_so.drop(columns=["cum_goc"]),
        "gan_cum": df,
    }


# ----------------------------------------------------------------------------
# 4. PHẦN 5.1 - LUẬT GIẢI PHÁP TỰ ĐỘNG
# ----------------------------------------------------------------------------
def ty_le_cod_va_tra_truoc(
    returns: pd.DataFrame, delivered: pd.DataFrame, nganh: str | None = None, vung: str | None = None
) -> dict:
    """Tỷ lệ trả của đơn COD và đơn trả trước (mọi phương thức khác COD) trong phạm vi chọn."""
    d = delivered
    if nganh is not None:
        d = d[d["category"] == nganh]
    if vung is not None:
        d = d[d["region"] == vung]
    da_tra = d["order_id"].isin(returns["order_id"])
    cod = _is_cod(d["payment_method"])
    n_cod, n_tt = int(cod.sum()), int((~cod).sum())
    p_cod = da_tra[cod].mean() * 100 if n_cod else np.nan
    p_tt = da_tra[~cod].mean() * 100 if n_tt else np.nan
    return {"n_cod": n_cod, "n_tt": n_tt, "p_cod": p_cod, "p_tt": p_tt, "chenh": p_cod - p_tt}


def _cau_de_xuat(nganh: str, nhom: str, ty_trong: float, tien_trieu: float, loai: str, cod: dict | None) -> str:
    """Luật 4: xuất giải pháp thành một câu theo mẫu, kèm số liệu và KPI."""
    tv = THU_VIEN_GIAI_PHAP[nhom]
    kpi = tv["kpi"][0].lower() + tv["kpi"][1:]
    if loai == "Theo luật COD" and cod is not None:
        return (
            f"{nganh}: đơn COD bị trả {vn(cod['p_cod'])}% so với {vn(cod['p_tt'])}% ở đơn trả trước "
            f"(chênh {vn(round(cod['p_cod'], 1) - round(cod['p_tt'], 1))} điểm %). Đề xuất: {tv['de_xuat_ngan']}. KPI: {kpi}."
        )
    return (
        f"{nganh}: {ty_trong * 100:.0f}% ca trả do {NHOM_TEN[nhom]} ({vn(tien_trieu)} triệu VNĐ). "
        f"Đề xuất: {tv['de_xuat_ngan']}. KPI: {kpi}."
    )


def luat_giai_phap(
    returns: pd.DataFrame,
    delivered: pd.DataFrame,
    vung: str | None = None,
    cod_theo: str = "he_thong",
) -> pd.DataFrame:
    """
    Áp dụng 4 luật cho từng ngành hàng (có thể lọc thêm vùng).

      Luật 1  nhóm nguyên nhân >= 40% số ca -> giải pháp Chính; 30% đến < 40% -> Phụ.
      Luật 2  tỷ lệ trả COD cao hơn trả trước >= 5 điểm % -> thêm giải pháp nhóm D.
      Luật 3  xếp ưu tiên theo tiền hoàn của nhóm nguyên nhân trong phân khúc.
      Luật 4  mỗi giải pháp xuất thành một câu theo mẫu, kèm số liệu và KPI.

    Chỉ xét phân khúc có >= 10 ca trả.
    cod_theo = "he_thong"  -> kiểm tra chênh lệch COD trên toàn hệ thống (như thuyết minh mục 5.1)
             = "phan_khuc" -> kiểm tra riêng từng phân khúc (nếu đủ >= 30 đơn mỗi nhóm, ngược lại dùng toàn hệ thống)
    """
    df = chuan_bi_returns(returns)
    if vung is not None:
        df = df[df["region"] == vung]
    cod_hethong = ty_le_cod_va_tra_truoc(returns, delivered, vung=vung)

    rows = []
    for nganh, g in df.groupby("category"):
        n = len(g)
        if n < MIN_CASES_SEGMENT:
            continue
        cnt = g["nhom_nguyen_nhan"].value_counts()
        tien = g.groupby("nhom_nguyen_nhan")["refund_amount"].sum() / 1e6
        co_nhom = set()

        # Luật 1
        for nhom in ["A", "B", "C", "D"]:
            ty = cnt.get(nhom, 0) / n
            if ty >= THRESH_SECOND:
                loai = "Chính" if ty >= THRESH_MAIN else "Phụ"
                co_nhom.add(nhom)
                rows.append(_dong(nganh, nhom, cnt.get(nhom, 0), ty, tien.get(nhom, 0.0), loai, None))

        # Luật 2
        cod = cod_hethong
        if cod_theo == "phan_khuc":
            c2 = ty_le_cod_va_tra_truoc(returns, delivered, nganh=nganh, vung=vung)
            if min(c2["n_cod"], c2["n_tt"]) >= MIN_ORDERS_COD_GROUP:
                cod = c2
        if pd.notna(cod["chenh"]) and cod["chenh"] >= COD_GAP_PP:
            if "D" in co_nhom:
                for r in rows:
                    if r["nganh_hang"] == nganh and r["nhom"] == "D":
                        r["ghi_chu"] = "Đồng thời kích hoạt luật COD"
                        r["chenh_cod_diem"] = round(round(cod["p_cod"], 1) - round(cod["p_tt"], 1), 1)
            else:
                rows.append(
                    _dong(nganh, "D", cnt.get("D", 0), cnt.get("D", 0) / n, tien.get("D", 0.0), "Theo luật COD", cod)
                )

    kq = pd.DataFrame(rows)
    if kq.empty:
        return kq
    # Luật 3: xếp ưu tiên theo tiền hoàn của nhóm trong phân khúc (giảm dần)
    kq = kq.sort_values(["tien_hoan_nhom_trieu", "ty_trong_ca"], ascending=False).reset_index(drop=True)
    kq.insert(0, "uu_tien", np.arange(1, len(kq) + 1))
    kq["uu_tien_trong_nganh"] = kq.groupby("nganh_hang").cumcount() + 1
    return kq


def _dong(nganh, nhom, so_ca, ty, tien_trieu, loai, cod):
    tv = THU_VIEN_GIAI_PHAP[nhom]
    return {
        "nganh_hang": nganh,
        "nhom": nhom,
        "ten_nhom": NHOM_TEN[nhom],
        "so_ca_nhom": int(so_ca),
        "ty_trong_ca": float(ty),
        "tien_hoan_nhom_trieu": float(tien_trieu),
        "loai": loai,
        "bo_phan": tv["bo_phan"],
        "giai_phap": tv["giai_phap"],
        "kpi": tv["kpi"],
        "cau_de_xuat": _cau_de_xuat(nganh, nhom, ty, tien_trieu, loai, cod),
        "chenh_cod_diem": round(round(cod["p_cod"], 1) - round(cod["p_tt"], 1), 1) if cod else np.nan,
        "ghi_chu": "",
    }


def bang_5_2(giai_phap: pd.DataFrame) -> pd.DataFrame:
    """Bảng 5.2 trong thuyết minh: chỉ các giải pháp Chính/Phụ theo Luật 1, xếp theo tiền hoàn nhóm."""
    t = giai_phap[giai_phap["loai"].isin(["Chính", "Phụ"])].copy()
    t["ty_trong_ca"] = (t["ty_trong_ca"] * 100).round(1)
    return t[["nganh_hang", "nhom", "ty_trong_ca", "loai", "tien_hoan_nhom_trieu"]].round(1)


# ----------------------------------------------------------------------------
# 5. ĐỐI CHIẾU VỚI SỐ LIỆU TRONG THUYẾT MINH (chạy trên dữ liệu thật)
# ----------------------------------------------------------------------------
THAM_CHIEU_BANG_5_2 = {  # ngành -> (nhóm, tỷ trọng %, loại, tiền hoàn triệu)
    "Điện tử & Phụ kiện": ("C", 62.2, "Chính", 64.1),
    "Nhà cửa & Đời sống": ("C", 67.4, "Chính", 43.8),
    "Mỹ phẩm & Chăm sóc da": ("A", 34.2, "Phụ", 25.6),
    "Thời trang Nam": ("A", 54.5, "Chính", 24.7),
    "Thời trang Nữ": ("A", 55.0, "Chính", 18.3),
    "Mẹ & Bé": ("A", 40.9, "Chính", 17.2),
    "Thể thao & Du lịch": ("A", 30.8, "Phụ", 15.6),
    "Thực phẩm & Đồ uống": ("C", 36.2, "Phụ", 6.7),
}
THAM_CHIEU_CUM = {"k": 4, "so_ca": [224, 92, 58, 35]}  # 224 / 35 / 58 / 92 (xếp theo ca, để so sánh tập hợp)


def doi_chieu_thuyet_minh(kq_cum: dict, giai_phap: pd.DataFrame) -> list[str]:
    """Trả về danh sách chỗ lệch so với thuyết minh (rỗng = khớp hoàn toàn)."""
    loi = []
    if kq_cum["k_toi_uu"] != THAM_CHIEU_CUM["k"]:
        loi.append(f"k tối ưu = {kq_cum['k_toi_uu']} (thuyết minh: 4)")
    so_ca = sorted(kq_cum["ho_so_cum"]["so_ca"].tolist())
    if so_ca != sorted(THAM_CHIEU_CUM["so_ca"]):
        loi.append(f"Số ca các cụm = {so_ca} (thuyết minh: 35, 58, 92, 224)")
    t = bang_5_2(giai_phap).set_index("nganh_hang")
    for nganh, (nhom, ty, loai, tien) in THAM_CHIEU_BANG_5_2.items():
        if nganh not in t.index:
            loi.append(f"Thiếu ngành {nganh} trong Bảng 5.2")
            continue
        r = t.loc[nganh]
        if r["nhom"] != nhom or r["loai"] != loai or abs(r["ty_trong_ca"] - ty) > 0.1 or abs(r["tien_hoan_nhom_trieu"] - tien) > 0.1:
            loi.append(
                f"{nganh}: ra ({r['nhom']}, {r['ty_trong_ca']}%, {r['loai']}, {r['tien_hoan_nhom_trieu']}) "
                f"≠ thuyết minh ({nhom}, {ty}%, {loai}, {tien})"
            )
    return loi


# ----------------------------------------------------------------------------
# 6. XUẤT KẾT QUẢ (CSV + JSON cho mô-đun mô phỏng / AI)
# ----------------------------------------------------------------------------
def _tien_ca(nghin: float) -> str:
    return f"{vn(nghin / 1000, 2)} triệu/ca" if nghin >= 1000 else f"{nghin:,.0f} nghìn/ca".replace(",", ".")


def ho_so_dinh_dang_4_3(ho_so: pd.DataFrame, returns_gan_cum: pd.DataFrame) -> pd.DataFrame:
    """Hồ sơ cụm theo cột của kq_4_3_ho_so_cum.csv: cum, ten_cum, so_ca, tien_hoan_trieu, dac_trung."""
    rows = []
    for _, r in ho_so.iterrows():
        g = returns_gan_cum[returns_gan_cum["cum"] == r["cum"]]
        nganh = g["category"].value_counts(normalize=True)
        ds_nganh = [n.split(" &")[0] for n in nganh.index[: 1 if nganh.iloc[0] >= 0.5 else 2]]
        dac_trung = (
            f"{_tien_ca(r['tien_hoan_tb_nghin'])}, trả sau {vn(r['ngay_tra_tb'], 1)} ngày; "
            f"nhóm {r['nhom_chinh']} {r['ty_le_nhom_chinh'] * 100:.0f}%; {', '.join(ds_nganh)}; "
            f"COD {r['ty_le_cod'] * 100:.0f}%"
        )
        rows.append({"cum": int(r["cum"]), "ten_cum": r["ten_cum"], "so_ca": int(r["so_ca"]),
                     "tien_hoan_trieu": round(float(r["tien_hoan_trieu"]), 1), "dac_trung": dac_trung})
    return pd.DataFrame(rows)


def chay_toan_bo(returns: pd.DataFrame, delivered: pd.DataFrame, out_dir: str | Path | None = None, k: int | None = None):
    kq_cum = phan_cum(returns, k=k)
    gp = luat_giai_phap(returns, delivered)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        enc = "utf-8-sig"
        kq_cum["silhouette_theo_k"].to_csv(out / "kq_4_3_silhouette.csv", index=False, encoding=enc)
        kq_cum["ho_so_cum"].to_csv(out / "kq_4_3_ho_so_cum_chi_tiet.csv", index=False, encoding=enc)
        ho_so_dinh_dang_4_3(kq_cum["ho_so_cum"], kq_cum["gan_cum"]).to_csv(
            out / "kq_4_3_ho_so_cum.csv", index=False, encoding=enc)
        kq_cum["gan_cum"].to_csv(out / "kq_4_3_ca_tra_gan_cum.csv", index=False, encoding=enc)
        gp.to_csv(out / "kq_5_1_giai_phap.csv", index=False, encoding=enc)
        gp_json = gp.astype(object).where(gp.notna(), None).to_dict("records")
        payload = {
            "phan_cum": {
                "k": kq_cum["k"],
                "k_toi_uu": kq_cum["k_toi_uu"],
                "silhouette_theo_k": kq_cum["silhouette_theo_k"].to_dict("records"),
                "ho_so_cum": kq_cum["ho_so_cum"].to_dict("records"),
            },
            "giai_phap_tu_dong": gp_json,
        }
        (out / "ecominsight_phan_cum_giai_phap.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=float, allow_nan=False), encoding="utf-8"
        )
    return kq_cum, gp


# ----------------------------------------------------------------------------
# 7. DỮ LIỆU MẪU (chỉ để kiểm thử mã khi chưa có dữ liệu thật - KHÔNG dùng cho số liệu báo cáo)
# ----------------------------------------------------------------------------
def tao_du_lieu_mau(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    nganh_cfg = {  # ngành: (số đơn đã giao, tỷ lệ trả, tỷ trọng A,B,C,D)
        "Thời trang Nam": (260, 0.34, [54.5, 9.1, 16.7, 19.7]),
        "Mỹ phẩm & Chăm sóc da": (240, 0.336, [34.2, 26.0, 19.2, 20.5]),
        "Thời trang Nữ": (220, 0.306, [55.0, 16.7, 11.7, 16.7]),
        "Mẹ & Bé": (170, 0.257, [40.9, 15.9, 27.3, 15.9]),
        "Thực phẩm & Đồ uống": (190, 0.245, [23.4, 19.1, 36.2, 21.3]),
        "Nhà cửa & Đời sống": (200, 0.197, [14.0, 11.6, 67.4, 7.0]),
        "Điện tử & Phụ kiện": (180, 0.192, [10.8, 21.6, 62.2, 5.4]),
        "Thể thao & Du lịch": (140, 0.178, [30.8, 20.5, 23.1, 25.6]),
    }
    vung_p = {"Bắc": 0.38, "Trung": 0.17, "Nam": 0.45}
    kenh = ["Website", "Facebook", "Shopee", "TikTok Shop", "Lazada"]
    tt = ["COD", "Thẻ tín dụng", "Ví MoMo", "Chuyển khoản", "ZaloPay", "Thẻ ATM"]
    gia_nhom = {"A": 0.55e6, "B": 0.7e6, "C": 1.6e6, "D": 0.5e6}
    deliv, ret = [], []
    oid = 0
    for nganh, (n, p, mix) in nganh_cfg.items():
        mix = np.array(mix) / sum(mix)
        for _ in range(n):
            oid += 1
            cod = rng.random() < 0.44
            pm = "COD" if cod else rng.choice(tt[1:])
            vung = rng.choice(list(vung_p), p=list(vung_p.values()))
            deliv.append({"order_id": oid, "category": nganh, "region": vung, "payment_method": pm})
            p_tra = p * (1.22 if cod else 0.8)
            if rng.random() < p_tra:
                nhom = rng.choice(list("ABCD"), p=mix)
                he_so = 2.0 if nganh == "Điện tử & Phụ kiện" else 1.0
                da_nhieu = rng.random() < 0.14
                muon = rng.random() < 0.22
                sl = int(rng.integers(2, 4)) if da_nhieu else 1
                ret.append(
                    {
                        "order_id": oid,
                        "category": nganh,
                        "order_source": rng.choice(kenh),
                        "region": vung,
                        "payment_method": pm,
                        "nhom_nguyen_nhan": nhom,
                        "return_quantity": sl,
                        "refund_amount": float(rng.lognormal(np.log(gia_nhom[nhom] * he_so), 0.5)) * sl,
                        "days_to_return": float(rng.uniform(3, 7)) if muon else float(rng.uniform(0, 1.8)),
                    }
                )
    return pd.DataFrame(ret), pd.DataFrame(deliv)


# ----------------------------------------------------------------------------
# 8. CHẠY DÒNG LỆNH
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="EcomInsight - K-Means và luật giải pháp (Tường Vy)")
    ap.add_argument("--data", help="Thư mục chứa orders_delivered_clean.csv và returns_clean.csv (khuyên dùng)")
    ap.add_argument("--returns", help="(tùy chọn) CSV ca trả đã ở định dạng của mô-đun")
    ap.add_argument("--delivered", help="(tùy chọn) CSV đơn đã giao đã ở định dạng của mô-đun")
    ap.add_argument("--out", default="ket_qua", help="Thư mục xuất kết quả")
    ap.add_argument("--k", type=int, default=None, help="Ép số cụm (mặc định: chọn theo Silhouette)")
    ap.add_argument("--demo", action="store_true", help="Chạy bằng dữ liệu mẫu để kiểm thử mã")
    a = ap.parse_args()

    if a.demo:
        returns, delivered = tao_du_lieu_mau()
        print("[DEMO] Dùng dữ liệu mẫu ngẫu nhiên - số liệu KHÔNG đưa vào báo cáo.\n")
    elif a.data:
        returns, delivered = doc_du_lieu(a.data)
    else:
        if not (a.returns and a.delivered):
            ap.error("Cần --data (thư mục dữ liệu), hoặc --returns và --delivered, hoặc --demo.")
        returns = pd.read_csv(a.returns, encoding="utf-8-sig")
        delivered = pd.read_csv(a.delivered, encoding="utf-8-sig")

    kq_cum, gp = chay_toan_bo(returns, delivered, out_dir=a.out, k=a.k)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("== Silhouette theo k ==")
    print(kq_cum["silhouette_theo_k"].round(4).to_string(index=False))
    print(f"\nk tối ưu = {kq_cum['k_toi_uu']}  |  k đang dùng = {kq_cum['k']}")
    print("\n== Hồ sơ cụm (Bảng 4.4) ==")
    print(
        kq_cum["ho_so_cum"][
            ["cum", "ten_cum", "so_ca", "ty_le_ca", "tien_hoan_trieu", "ty_le_tien_hoan",
             "tien_hoan_tb_nghin", "ngay_tra_tb", "sl_tra_tb", "nhom_chinh", "ty_le_nhom_chinh",
             "nganh_noi_bat", "ty_le_cod"]
        ].round(3).to_string(index=False)
    )
    print("\n== Kết quả luật giải pháp (Bảng 5.2) ==")
    print(bang_5_2(gp).to_string(index=False))
    print("\n== Câu đề xuất tự động ==")
    for _, r in gp.iterrows():
        print(f"[{r['uu_tien']:>2}] ({r['loai']}) {r['cau_de_xuat']}")

    if not a.demo:
        loi = doi_chieu_thuyet_minh(kq_cum, gp)
        print("\n== Đối chiếu thuyết minh ==")
        print("Khớp hoàn toàn." if not loi else "\n".join("- " + s for s in loi))
    print(f"\nĐã xuất kết quả vào thư mục: {a.out}/")


if __name__ == "__main__":
    main()
