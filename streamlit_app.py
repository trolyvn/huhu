"""EcomInsight – Nền tảng Quản trị & Giảm Hoàn Hàng TMĐT (Phiên bản All-in-One 1 File duy nhất).

Toàn bộ giao diện 4 trang hiện đại, biểu đồ tương tác đa sắc ECharts, thuật toán K-Means,
Hệ luật giải pháp tự động, Mô phỏng tài chính Bootstrap, kiểm định JSON Schema, trợ lý EcomAdvisor
và bộ dữ liệu dự phòng đều được tích hợp trọn vẹn trong duy nhất 1 tệp này để dễ dàng đưa lên GitHub.

Chạy ứng dụng:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import base64
import io
import json
import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from jsonschema import ValidationError, validate
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ============================================================================
# 1. CẤU HÌNH TRANG & HỆ THỐNG GIAO DIỆN ĐA SẮC HIỆN ĐẠI (SCOPED CSS)
# ============================================================================
st.set_page_config(
    page_title="EcomInsight – Quản trị & Giảm Hoàn Hàng TMĐT",
    page_icon=":material/storefront:",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
TAT_CA_NGANH = "Tất cả ngành hàng"
TAT_CA_BO_PHAN = "Tất cả bộ phận"

# Bảng màu hiện đại cho biểu đồ ECharts
PALETTE_MAIN = ["#3B82F6", "#F43F5E", "#F59E0B", "#10B981", "#8B5CF6", "#06B6D4", "#EC4899", "#6366F1"]
NHOM_COLORS = {
    "A": "#F59E0B",  # Cam hổ phách – Sai lệch kỳ vọng
    "B": "#8B5CF6",  # Tím Violet – Lỗi đóng gói & kho
    "C": "#F43F5E",  # Đỏ san hô – Chất lượng & vận chuyển
    "D": "#06B6D4",  # Xanh Cyan – Hành vi người mua (COD)
}


def inject_modern_styles() -> None:
    """Áp dụng hệ thống thẻ màu hiện đại qua các lớp .st-key-* chuẩn Streamlit 1.67."""
    st.html(
        """
        <style>
        /* Thẻ KPI đa sắc có dải màu nổi bật phía trên và nền chuyển sắc nhẹ thích ứng Sáng/Tối */
        .st-key-kpi_blue {
            border-top: 4px solid #3B82F6 !important;
            background: linear-gradient(180deg, rgba(59, 130, 246, 0.11) 0%, rgba(59, 130, 246, 0.02) 100%);
            border-radius: 12px !important;
            box-shadow: 0 4px 14px -2px rgba(37, 99, 235, 0.10);
        }
        .st-key-kpi_rose {
            border-top: 4px solid #F43F5E !important;
            background: linear-gradient(180deg, rgba(244, 63, 94, 0.11) 0%, rgba(244, 63, 94, 0.02) 100%);
            border-radius: 12px !important;
            box-shadow: 0 4px 14px -2px rgba(244, 63, 94, 0.10);
        }
        .st-key-kpi_amber {
            border-top: 4px solid #F59E0B !important;
            background: linear-gradient(180deg, rgba(245, 158, 11, 0.12) 0%, rgba(245, 158, 11, 0.02) 100%);
            border-radius: 12px !important;
            box-shadow: 0 4px 14px -2px rgba(245, 158, 11, 0.10);
        }
        .st-key-kpi_emerald {
            border-top: 4px solid #10B981 !important;
            background: linear-gradient(180deg, rgba(16, 185, 129, 0.12) 0%, rgba(16, 185, 129, 0.02) 100%);
            border-radius: 12px !important;
            box-shadow: 0 4px 14px -2px rgba(16, 185, 129, 0.10);
        }

        /* Thẻ hành động ưu tiên 1-2-3 có vạch màu bên trái rõ nét */
        .st-key-prio_1 {
            border-left: 5px solid #F43F5E !important;
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.09) 0%, rgba(244, 63, 94, 0.01) 100%);
            border-radius: 12px !important;
        }
        .st-key-prio_2 {
            border-left: 5px solid #F59E0B !important;
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.09) 0%, rgba(245, 158, 11, 0.01) 100%);
            border-radius: 12px !important;
        }
        .st-key-prio_3 {
            border-left: 5px solid #3B82F6 !important;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.09) 0%, rgba(59, 130, 246, 0.01) 100%);
            border-radius: 12px !important;
        }

        /* Hộp gợi ý hành động thông minh ngay tại chỗ */
        .st-key-action_spotlight {
            border-left: 5px solid #10B981 !important;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.11) 0%, rgba(6, 182, 212, 0.04) 100%);
            border-radius: 12px !important;
            box-shadow: 0 4px 16px -3px rgba(16, 185, 129, 0.12);
        }

        /* 4 Thẻ chân dung cụm khách/đơn hàng K-Means */
        .st-key-cluster_danger {
            border-top: 4px solid #F43F5E !important;
            background: linear-gradient(180deg, rgba(244, 63, 94, 0.12) 0%, rgba(244, 63, 94, 0.02) 100%);
            border-radius: 12px !important;
        }
        .st-key-cluster_0 {
            border-top: 4px solid #3B82F6 !important;
            background: linear-gradient(180deg, rgba(59, 130, 246, 0.08) 0%, rgba(59, 130, 246, 0.01) 100%);
            border-radius: 12px !important;
        }
        .st-key-cluster_1 {
            border-top: 4px solid #F59E0B !important;
            background: linear-gradient(180deg, rgba(245, 158, 11, 0.08) 0%, rgba(245, 158, 11, 0.01) 100%);
            border-radius: 12px !important;
        }
        .st-key-cluster_2 {
            border-top: 4px solid #8B5CF6 !important;
            background: linear-gradient(180deg, rgba(139, 92, 246, 0.08) 0%, rgba(139, 92, 246, 0.01) 100%);
            border-radius: 12px !important;
        }
        .st-key-cluster_3 {
            border-top: 4px solid #06B6D4 !important;
            background: linear-gradient(180deg, rgba(6, 182, 212, 0.08) 0%, rgba(6, 182, 212, 0.01) 100%);
            border-radius: 12px !important;
        }
        </style>
        """
    )


def render_hero_banner(
    badge_text: str,
    title_text: str,
    subtitle_text: str,
    so_don: int,
    so_ca: int,
    ty_le: float,
    tong_hoan: float,
    gradient: str = "linear-gradient(135deg, #1E1B4B 0%, #1D4ED8 52%, #0EA5E9 100%)",
) -> None:
    """Hiển thị Hero Banner chuyển sắc hiện đại chuẩn SaaS Seller Center ở đầu trang."""
    st.html(
        f"""
        <div style="
            background: {gradient};
            border-radius: 16px;
            padding: 22px 26px;
            color: #FFFFFF;
            box-shadow: 0 10px 25px -5px rgba(29, 78, 216, 0.28);
            margin-bottom: 6px;
            position: relative;
            overflow: hidden;
        ">
            <div style="
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 14px;
            ">
                <div style="max-width: 680px;">
                    <div style="
                        display: inline-block;
                        background: rgba(255, 255, 255, 0.18);
                        border: 1px solid rgba(255, 255, 255, 0.28);
                        border-radius: 999px;
                        padding: 4px 12px;
                        font-size: 12px;
                        font-weight: 600;
                        letter-spacing: 0.4px;
                        margin-bottom: 8px;
                    ">{badge_text}</div>
                    <div style="
                        font-size: 24px;
                        font-weight: 700;
                        line-height: 1.25;
                        margin-bottom: 5px;
                    ">{title_text}</div>
                    <div style="
                        font-size: 14px;
                        color: rgba(255, 255, 255, 0.88);
                        line-height: 1.45;
                    ">{subtitle_text}</div>
                </div>
                <div style="
                    display: flex;
                    flex-wrap: wrap;
                    gap: 10px;
                ">
                    <div style="
                        background: rgba(15, 23, 42, 0.32);
                        border: 1px solid rgba(255, 255, 255, 0.20);
                        border-radius: 12px;
                        padding: 10px 14px;
                        min-width: 112px;
                    ">
                        <div style="font-size: 11px; color: rgba(255,255,255,0.75);">Đơn giao thành công</div>
                        <div style="font-size: 18px; font-weight: 700;">{fmt_int(so_don)}</div>
                    </div>
                    <div style="
                        background: rgba(244, 63, 94, 0.28);
                        border: 1px solid rgba(255, 255, 255, 0.25);
                        border-radius: 12px;
                        padding: 10px 14px;
                        min-width: 118px;
                    ">
                        <div style="font-size: 11px; color: rgba(255,255,255,0.85);">Đơn bị hoàn trả</div>
                        <div style="font-size: 18px; font-weight: 700;">{fmt_int(so_ca)} ({fmt_pct(ty_le)})</div>
                    </div>
                    <div style="
                        background: rgba(245, 158, 11, 0.28);
                        border: 1px solid rgba(255, 255, 255, 0.25);
                        border-radius: 12px;
                        padding: 10px 14px;
                        min-width: 126px;
                    ">
                        <div style="font-size: 11px; color: rgba(255,255,255,0.85);">Tiền hoàn thất thoát</div>
                        <div style="font-size: 18px; font-weight: 700;">{fmt_trieu(tong_hoan)} ₫</div>
                    </div>
                </div>
            </div>
        </div>
        """
    )


# ============================================================================
# 2. HẰNG SỐ NGHIỆP VỤ, THƯ VIỆN GIẢI PHÁP & ĐỊNH DẠNG SỐ TIẾNG VIỆT
# ============================================================================
RANDOM_STATE = 42
K_MIN, K_MAX = 3, 8
MIN_CASES_SEGMENT = 10
THRESH_MAIN = 0.40
THRESH_SECOND = 0.30
COD_GAP_PP = 5.0
MIN_ORDERS_COD_GROUP = 30
MUC_HIEU_QUA = (0.10, 0.20, 0.30)
TY_LE_CHUYEN = (0.10, 0.20, 0.30)
MUC_UU_DAI = (0.02, 0.025, 0.03, 0.05, 0.08, 0.10)

NHOM_TEN = {
    "A": "Sai lệch kỳ vọng",
    "B": "Lỗi đóng gói & kho",
    "C": "Chất lượng & vận chuyển",
    "D": "Hành vi người mua",
}

NHOM_MO_TA_NGAN = {
    "A": "Khách mặc không vừa size hoặc sản phẩm nhận được khác ảnh/mô tả",
    "B": "Kho nhặt sai mẫu/màu hoặc bỏ sót phụ kiện, quà tặng đi kèm",
    "C": "Hàng bị móp vỡ khi giao nhận hoặc lỗi kỹ thuật từ nhà sản xuất",
    "D": "Khách đổi ý, bom hàng (xảy ra nhiều ở các đơn thanh toán COD)",
}

REASON_TO_GROUP = {
    "không vừa kích cỡ (size)": "A",
    "sản phẩm không giống mô tả": "A",
    "giao sai mẫu mã hoặc màu sắc": "B",
    "thiếu phụ kiện hoặc quà tặng kèm": "B",
    "hư hỏng, móp méo trong quá trình vận chuyển": "C",
    "sản phẩm bị lỗi kỹ thuật từ nhà sản xuất": "C",
    "đổi ý không còn nhu cầu sử dụng": "D",
    "không vừa size": "A",
    "không giống mô tả": "A",
    "hư hỏng khi vận chuyển": "C",
    "lỗi nhà sản xuất": "C",
    "giao sai mẫu/màu": "B",
    "thiếu phụ kiện": "B",
    "đổi ý": "D",
}

THU_VIEN_GIAI_PHAP = {
    "A": {
        "ten": "Sai lệch kỳ vọng",
        "bo_phan": "Nội dung sản phẩm",
        "giai_phap": "Bảng size theo số đo; ảnh thật, video cận chất liệu; gợi ý size khi đặt",
        "de_xuat_ngan": "bảng size theo số đo, ảnh thật, video cận chất liệu, gợi ý size khi đặt",
        "kpi": "Tỷ lệ trả do sai size, khác mô tả",
    },
    "B": {
        "ten": "Lỗi đóng gói & kho",
        "bo_phan": "Kho",
        "giai_phap": "Quét mã vạch đối chiếu SKU; quay video đóng gói",
        "de_xuat_ngan": "quét mã vạch đối chiếu SKU, quay video đóng gói",
        "kpi": "Tỷ lệ giao sai mẫu, thiếu phụ kiện",
    },
    "C": {
        "ten": "Chất lượng & vận chuyển",
        "bo_phan": "QC, vận chuyển",
        "giai_phap": "Siết QC đầu vào; bọc chống sốc 2 lớp; kiểm tra hàng trên 2 triệu trước khi giao",
        "de_xuat_ngan": "siết QC, bọc chống sốc, kiểm tra hàng trên 2 triệu trước khi giao",
        "kpi": "Tỷ lệ lỗi, hư hỏng",
    },
    "D": {
        "ten": "Hành vi người mua",
        "bo_phan": "Chính sách bán hàng",
        "giai_phap": "Gọi xác nhận đơn COD; ưu đãi 2–3% khi trả trước",
        "de_xuat_ngan": "gọi xác nhận đơn COD, ưu đãi 2–3% khi trả trước",
        "kpi": "Tỷ lệ đơn trả trước",
    },
}

CAT_FEATURES = ["nhom_nguyen_nhan", "category", "order_source", "region", "payment_method"]
NUM_FEATURES = ["return_quantity", "refund_amount", "days_to_return"]

SCHEMA_JSON = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "meta",
        "tong_quan",
        "phan_tich",
        "ho_so_cum",
        "giai_phap",
        "mo_phong_1",
        "mo_phong_2",
        "uu_tien",
    ],
    "properties": {
        "meta": {"type": "object", "required": ["don_vi_tien", "luu_y"]},
        "tong_quan": {
            "type": "object",
            "required": ["so_don_giao", "so_ca_tra", "ty_le_tra_pct", "tien_hoan_vnd"],
            "additionalProperties": {"type": "number", "minimum": 0},
        },
        "phan_tich": {"type": "object", "required": ["ty_le_tra", "nguyen_nhan_theo_nganh"]},
        "ho_so_cum": {"type": "array", "minItems": 1},
        "giai_phap": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["nganh", "nhom", "loai", "tien_hoan_vnd", "giai_phap", "kpi"],
                "properties": {
                    "nhom": {"enum": ["A", "B", "C", "D"]},
                    "loai": {"enum": ["Chính", "Phụ", "Luật COD"]},
                    "tien_hoan_vnd": {"type": "integer", "minimum": 0},
                },
            },
        },
        "mo_phong_1": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["nhom", "e", "R_vnd", "tiet_kiem_vnd", "canh_bao_mau_nho"],
                "properties": {
                    "e": {"type": "number", "minimum": 0, "maximum": 1},
                    "tiet_kiem_vnd": {"type": "integer", "minimum": 0},
                },
            },
        },
        "mo_phong_2": {"type": "object", "required": ["tham_so", "u_hoa_von", "kich_ban"]},
        "uu_tien": {
            "type": "array",
            "minItems": 3,
            "items": {
                "type": "object",
                "required": ["thu_tu", "viec", "loi_ich_uoc_tinh_vnd", "gia_dinh"],
            },
        },
    },
}


def fmt_num(x: float, nd: int = 1) -> str:
    return f"{float(x):,.{nd}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_int(x: int | float) -> str:
    return f"{int(round(float(x))):,}".replace(",", ".")


def fmt_trieu(vnd: float, nd: int = 1) -> str:
    return f"{fmt_num(float(vnd) / 1e6, nd)} triệu"


def fmt_pct(pct: float, nd: int = 1) -> str:
    return f"{fmt_num(float(pct), nd)}%"


def _is_cod(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper().eq("COD")


# ============================================================================
# 3. THUẬT TOÁN CỐT LÕI: K-MEANS, HỆ LUẬT 5.1, MÔ PHỎNG 5.2–5.4 & BOOTSTRAP
# ============================================================================
def chuan_bi_returns(returns: pd.DataFrame) -> pd.DataFrame:
    df = returns.copy()
    if "nhom_nguyen_nhan" not in df.columns:
        key = df["return_reason"].astype(str).str.strip().str.lower()
        df["nhom_nguyen_nhan"] = key.map(REASON_TO_GROUP)
        if df["nhom_nguyen_nhan"].isna().any():
            chua_ro = sorted(df.loc[df["nhom_nguyen_nhan"].isna(), "return_reason"].astype(str).unique())
            raise ValueError(f"Có lý do trả hàng chưa được ánh xạ: {chua_ro}")
    return df.reset_index(drop=True)


def _dat_ten_cum(st_row: dict, tong: dict) -> str:
    r_tien = st_row["tien_hoan_tb"] / max(tong["tien_hoan_tb"], 1e-9)
    r_sl = st_row["sl_tra_tb"] / max(tong["sl_tra_tb"], 1e-9)
    r_ngay = st_row["ngay_tra_tb"] / max(tong["ngay_tra_tb"], 1e-9)
    noi_bat = max(("tien", r_tien), ("sl", r_sl), ("ngay", r_ngay), key=lambda t: t[1])
    if noi_bat[1] >= 1.3:
        if noi_bat[0] == "tien":
            ngan = st_row["nganh_noi_bat"].split(" &")[0]
            hau_to = " bị lỗi, hư hỏng" if st_row["nhom_chinh"] == "C" else ""
            return f"{ngan} giá trị cao{hau_to}"
        if noi_bat[0] == "sl":
            return "Trả nhiều sản phẩm"
        return "Trả muộn"
    if r_ngay < 1 and r_tien < 1:
        return "Trả nhanh, giá trị thấp"
    return "Cụm hỗn hợp"


@st.cache_data(show_spinner=False)
def chay_phan_cum_kmeans(returns_ev: pd.DataFrame, k: int | None = None) -> dict:
    df = chuan_bi_returns(returns_ev)
    x_num = StandardScaler().fit_transform(df[NUM_FEATURES].astype(float))
    x_cat = pd.get_dummies(df[CAT_FEATURES].astype(str), dtype=float)
    x = np.hstack([x_num, x_cat.to_numpy()])

    sil_rows = []
    for kk in range(K_MIN, K_MAX + 1):
        lbl = KMeans(n_clusters=kk, n_init=10, random_state=RANDOM_STATE).fit(x).labels_
        sil_rows.append({"k": kk, "silhouette": float(silhouette_score(x, lbl))})
    bang_sil = pd.DataFrame(sil_rows)
    k_tot = int(bang_sil.loc[bang_sil["silhouette"].idxmax(), "k"])
    bang_sil["duoc_chon"] = bang_sil["k"].eq(k_tot)

    k_dung = k_tot if k is None else int(k)
    km = KMeans(n_clusters=k_dung, n_init=10, random_state=RANDOM_STATE).fit(x)

    d = df.copy()
    d["_c"] = km.labels_
    tong = {
        "tien_hoan_tb": float(d["refund_amount"].mean()),
        "sl_tra_tb": float(d["return_quantity"].mean()),
        "ngay_tra_tb": float(d["days_to_return"].mean()),
    }
    tong_ca, tong_tien = len(d), float(d["refund_amount"].sum())
    rows = []
    for c, g in d.groupby("_c"):
        nhom_vc = g["nhom_nguyen_nhan"].value_counts(normalize=True)
        nganh_vc = g["category"].value_counts(normalize=True)
        info = {
            "cum_goc": c,
            "so_ca": int(len(g)),
            "ty_le_ca": float(len(g) / max(tong_ca, 1)),
            "tien_hoan_trieu": float(g["refund_amount"].sum() / 1e6),
            "ty_le_tien_hoan": float(g["refund_amount"].sum() / max(tong_tien, 1e-9)),
            "tien_hoan_tb": float(g["refund_amount"].mean()),
            "ngay_tra_tb": float(g["days_to_return"].mean()),
            "sl_tra_tb": float(g["return_quantity"].mean()),
            "nhom_chinh": str(nhom_vc.index[0]),
            "ty_le_nhom_chinh": float(nhom_vc.iloc[0]),
            "nganh_noi_bat": str(nganh_vc.index[0]),
            "ty_le_nganh_noi_bat": float(nganh_vc.iloc[0]),
            "ty_le_cod": float(_is_cod(g["payment_method"]).mean()),
        }
        info["ten_cum"] = _dat_ten_cum(info, tong)
        rows.append(info)

    hs = pd.DataFrame(rows).sort_values("tien_hoan_trieu", ascending=False).reset_index(drop=True)
    hs.insert(0, "cum", np.arange(1, len(hs) + 1))
    dem = hs["ten_cum"].value_counts()
    for ten in dem[dem > 1].index:
        for j, i in enumerate(hs.index[hs["ten_cum"] == ten], 1):
            hs.loc[i, "ten_cum"] = f"{ten} ({j})"
    hs["tien_hoan_tb_nghin"] = hs["tien_hoan_tb"] / 1e3
    ho_so = hs.drop(columns=["tien_hoan_tb"])

    map_cum = dict(zip(ho_so["cum_goc"], ho_so["cum"]))
    df["cum"] = pd.Series(km.labels_).map(map_cum).to_numpy()
    df["ten_cum"] = df["cum"].map(dict(zip(ho_so["cum"], ho_so["ten_cum"])))
    return {
        "k": k_dung,
        "k_toi_uu": k_tot,
        "silhouette_theo_k": bang_sil,
        "silhouette_k_dung": float(silhouette_score(x, km.labels_)),
        "ho_so_cum": ho_so.drop(columns=["cum_goc"]),
        "gan_cum": df,
    }


def ty_le_cod_va_tra_truoc(
    returns_ev: pd.DataFrame,
    delivered_ev: pd.DataFrame,
    nganh: str | None = None,
    vung: str | None = None,
) -> dict:
    d = delivered_ev
    if nganh is not None:
        d = d[d["category"] == nganh]
    if vung is not None:
        d = d[d["region"] == vung]
    da_tra = d["order_id"].isin(returns_ev["order_id"])
    cod = _is_cod(d["payment_method"])
    n_cod, n_tt = int(cod.sum()), int((~cod).sum())
    p_cod = float(da_tra[cod].mean() * 100) if n_cod else np.nan
    p_tt = float(da_tra[~cod].mean() * 100) if n_tt else np.nan
    return {"n_cod": n_cod, "n_tt": n_tt, "p_cod": p_cod, "p_tt": p_tt, "chenh": p_cod - p_tt}


@st.cache_data(show_spinner=False)
def chay_luat_giai_phap_51(
    returns_ev: pd.DataFrame,
    delivered_ev: pd.DataFrame,
    vung: str | None = None,
) -> pd.DataFrame:
    df = chuan_bi_returns(returns_ev)
    if vung is not None:
        df = df[df["region"] == vung]
    cod_ht = ty_le_cod_va_tra_truoc(returns_ev, delivered_ev, vung=vung)
    rows = []

    def _tao_dong(nganh: str, nhom: str, so_ca: int, ty: float, tien_tr: float, loai: str, cod: dict | None) -> dict:
        tv = THU_VIEN_GIAI_PHAP[nhom]
        kpi_l = tv["kpi"][0].lower() + tv["kpi"][1:]
        if loai == "Theo luật COD" and cod is not None:
            cau = (
                f"{nganh}: đơn COD bị trả {fmt_num(cod['p_cod'])}% so với {fmt_num(cod['p_tt'])}% ở đơn trả trước "
                f"(chênh {fmt_num(round(cod['p_cod'], 1) - round(cod['p_tt'], 1))} điểm %). "
                f"Đề xuất: {tv['de_xuat_ngan']}. KPI: {kpi_l}."
            )
        else:
            cau = (
                f"{nganh}: {ty * 100:.0f}% ca trả do {NHOM_TEN[nhom]} ({fmt_num(tien_tr)} triệu VNĐ). "
                f"Đề xuất: {tv['de_xuat_ngan']}. KPI: {kpi_l}."
            )
        return {
            "nganh_hang": nganh,
            "nhom": nhom,
            "ten_nhom": NHOM_TEN[nhom],
            "so_ca_nhom": int(so_ca),
            "ty_trong_ca": float(ty),
            "tien_hoan_nhom_trieu": float(tien_tr),
            "loai": loai,
            "bo_phan": tv["bo_phan"],
            "giai_phap": tv["giai_phap"],
            "kpi": tv["kpi"],
            "cau_de_xuat": cau,
            "chenh_cod_diem": round(round(cod["p_cod"], 1) - round(cod["p_tt"], 1), 1) if cod else np.nan,
        }

    for nganh, g in df.groupby("category"):
        n = len(g)
        if n < MIN_CASES_SEGMENT:
            continue
        cnt = g["nhom_nguyen_nhan"].value_counts()
        tien = g.groupby("nhom_nguyen_nhan")["refund_amount"].sum() / 1e6
        co_nhom = set()
        for nhom in ["A", "B", "C", "D"]:
            ty = cnt.get(nhom, 0) / n
            if ty >= THRESH_SECOND:
                loai = "Chính" if ty >= THRESH_MAIN else "Phụ"
                co_nhom.add(nhom)
                rows.append(_tao_dong(nganh, nhom, int(cnt.get(nhom, 0)), ty, float(tien.get(nhom, 0.0)), loai, None))
        if pd.notna(cod_ht["chenh"]) and cod_ht["chenh"] >= COD_GAP_PP and "D" not in co_nhom:
            rows.append(
                _tao_dong(
                    nganh,
                    "D",
                    int(cnt.get("D", 0)),
                    cnt.get("D", 0) / n,
                    float(tien.get("D", 0.0)),
                    "Theo luật COD",
                    cod_ht,
                )
            )
    kq = pd.DataFrame(rows)
    if kq.empty:
        return kq
    kq = kq.sort_values(["tien_hoan_nhom_trieu", "ty_trong_ca"], ascending=False).reset_index(drop=True)
    kq.insert(0, "uu_tien", np.arange(1, len(kq) + 1))
    return kq


def loc_pham_vi(df: pd.DataFrame, vung: str | None = None, nganh: str | None = None) -> pd.DataFrame:
    if vung is not None:
        df = df[df["region"] == vung]
    if nganh is not None:
        df = df[df["category"] == nganh]
    return df


def mo_phong_nhom(ca_mp: pd.DataFrame, nhom: str, e: float, vung: str | None = None, nganh: str | None = None) -> dict:
    pv = loc_pham_vi(ca_mp, vung, nganh)
    pv = pv[pv["nhom"] == nhom]
    r_vnd = float(pv["refund_amount_clean"].sum())
    return {
        "nhom": nhom,
        "vung": vung,
        "nganh": nganh,
        "tinh": None,
        "e": float(e),
        "so_ca": int(len(pv)),
        "R_vnd": round(r_vnd),
        "tiet_kiem_vnd": round(r_vnd * e),
        "ca_tranh_duoc": round(len(pv) * e, 1),
        "canh_bao_mau_nho": bool(len(pv) < MIN_CASES_SEGMENT),
    }


def tham_so_cod(don: pd.DataFrame, ca_mp: pd.DataFrame) -> dict:
    cod = don[don["payment_method"] == "COD"]
    tt = don[don["payment_method"] != "COD"]
    c_cod = ca_mp[ca_mp["payment_method"] == "COD"]
    return {
        "N_cod": int(len(cod)),
        "p_cod": float(len(c_cod) / max(len(cod), 1)),
        "p_tt": float((len(ca_mp) - len(c_cod)) / max(len(tt), 1)),
        "R_cod_vnd": float(c_cod["refund_amount_clean"].mean()) if len(c_cod) else 0.0,
        "V_cod_vnd": float(cod["gia_tri_don"].mean()) if len(cod) else 0.0,
    }


def mo_phong_cod(ts: dict, s: float, u: float) -> dict:
    n = ts["N_cod"] * s
    ca_tranh = n * max(ts["p_cod"] - ts["p_tt"], 0.0)
    hoan = ca_tranh * ts["R_cod_vnd"]
    chi_phi = n * u * ts["V_cod_vnd"]
    return {
        "s": float(s),
        "u": float(u),
        "don_chuyen": round(n),
        "ca_tranh_duoc": round(ca_tranh, 1),
        "tien_hoan_giam_vnd": round(hoan),
        "chi_phi_uu_dai_vnd": round(chi_phi),
        "loi_ich_rong_vnd": round(hoan - chi_phi),
        "co_lai": bool(hoan > chi_phi),
    }


def cod_thuc_te(don: pd.DataFrame, ts: dict, s: float, u: float, q: float) -> dict:
    kq = mo_phong_cod(ts, s, u)
    tt = don[don["payment_method"] != "COD"]
    lan = float(len(tt) * q * u * tt["gia_tri_don"].mean()) if (s > 0 and len(tt)) else 0.0
    kq["chi_phi_lan_vnd"] = round(lan)
    kq["loi_ich_thuc_vnd"] = round(kq["loi_ich_rong_vnd"] - lan)
    return kq


@st.cache_data(show_spinner=False)
def khoang_tin_cay_bootstrap(don: pd.DataFrame, s: float, u: float, q: float, lan_lap: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    cod = don[don["payment_method"] == "COD"]
    tt = don[don["payment_method"] != "COD"]
    hoan = cod["refund_amount_clean"].fillna(0).to_numpy()
    tra = cod["is_returned"].to_numpy()
    gia = cod["gia_tri_don"].to_numpy()
    idx = rng.integers(0, len(cod), (lan_lap, len(cod)))
    p_cod = tra[idx].mean(axis=1)
    r_tb = hoan[idx].sum(axis=1) / np.maximum(tra[idx].sum(axis=1), 1)
    p_tt = rng.binomial(len(tt), float(tt["is_returned"].mean()), lan_lap) / max(len(tt), 1)
    loi = (
        len(cod) * s * (np.maximum(p_cod - p_tt, 0) * r_tb - u * gia[idx].mean(axis=1))
        - len(tt) * q * u * float(tt["gia_tri_don"].mean()) * (s > 0)
    )
    ci = np.percentile(loi, [5, 95])
    return (float(ci[0]), float(ci[1])), float((loi > 0).mean())


def diem_nong_tiet_kiem(ca_mp: pd.DataFrame, e: float) -> pd.DataFrame:
    g = (
        ca_mp.groupby(["region", "category", "nhom"])["refund_amount_clean"]
        .agg(so_ca="size", tien_hoan="sum")
        .reset_index()
    )
    g = g[g["so_ca"] >= MIN_CASES_SEGMENT].copy()
    g["tiet_kiem"] = (g["tien_hoan"] * e).round()
    g["giai_phap"] = g["nhom"].map(lambda k: THU_VIEN_GIAI_PHAP[k]["giai_phap"])
    return g.sort_values("tiet_kiem", ascending=False).reset_index(drop=True)


def thu_tu_uu_tien_54(ca_mp: pd.DataFrame, ts: dict, e: float = 0.20, s: float = 0.20, u: float = 0.025) -> list[dict]:
    dot = [
        ("C", ["Điện tử & Phụ kiện", "Nhà cửa & Đời sống"]),
        ("A", ["Thời trang Nam", "Thời trang Nữ", "Mỹ phẩm & Chăm sóc da", "Mẹ & Bé"]),
    ]
    ds = []
    for hang, (nhom, nganh) in enumerate(dot, 1):
        r_sum = float(ca_mp[(ca_mp["nhom"] == nhom) & ca_mp["category"].isin(nganh)]["refund_amount_clean"].sum())
        ds.append(
            {
                "thu_tu": hang,
                "viec": THU_VIEN_GIAI_PHAP[nhom]["giai_phap"],
                "nhom": nhom,
                "nganh": nganh,
                "tien_hoan_vnd": round(r_sum),
                "loi_ich_uoc_tinh_vnd": round(r_sum * e),
                "gia_dinh": f"e = {e:.0%}",
            }
        )
    ds.append(
        {
            "thu_tu": 3,
            "viec": "Ưu đãi chuyển đơn COD sang trả trước",
            "nhom": "D",
            "nganh": [],
            "tien_hoan_vnd": None,
            "loi_ich_uoc_tinh_vnd": mo_phong_cod(ts, s, u)["loi_ich_rong_vnd"],
            "gia_dinh": f"s = {s:.0%}, u = {u:.1%}; không cộng thẳng với mô phỏng 1",
        }
    )
    return ds


def phan_tich_ty_le_tra(df_don: pd.DataFrame, col: str, min_don: int = 30) -> pd.DataFrame:
    tong = df_don.groupby(col, dropna=False).size().rename("so_don_giao")
    tra = df_don[df_don["is_returned"] == 1].groupby(col, dropna=False).size().rename("so_don_tra")
    out = pd.concat([tong, tra], axis=1).fillna(0)
    out["so_don_tra"] = out["so_don_tra"].astype(int)
    out = out[out["so_don_giao"] >= min_don].copy()
    out["ty_le_tra_pct"] = (out["so_don_tra"] / out["so_don_giao"] * 100).round(1)
    out = out.reset_index().rename(columns={col: "nhom_phan_tich"})
    return out.sort_values(["ty_le_tra_pct", "so_don_tra"], ascending=False).reset_index(drop=True)


# ============================================================================
# 4. BỘ NẠP DỮ LIỆU (ĐỌC CSV HOẶC TỰ GIẢI NÉN DỮ LIỆU NHÚNG SẴN TRONG 1 FILE)
# ============================================================================
def _build_derived_frames(don: pd.DataFrame, tra: pd.DataFrame) -> dict[str, pd.DataFrame]:
    don = don.copy()
    tra = tra.copy()
    if don["order_id"].duplicated().any() or tra["order_id"].duplicated().any():
        raise ValueError("order_id bị trùng trong dữ liệu sạch.")

    don["gia_tri_don"] = (
        don["quantity"].fillna(0) * don["unit_price"].fillna(0) - don["discount_amount"].fillna(0)
    ).clip(lower=0)
    don["is_returned"] = don["is_returned"].astype(int)
    if "order_date" in don.columns:
        don["thang_dat"] = pd.to_datetime(don["order_date"], errors="coerce").dt.to_period("M").astype(str)

    ret_col = "return_date_dt" if "return_date_dt" in tra.columns else "return_date"
    ca_ev = tra[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean", ret_col]].merge(
        don[["order_id", "category", "order_source", "region", "payment_method", "delivery_date"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    ca_ev["days_to_return"] = (
        pd.to_datetime(ca_ev[ret_col], errors="coerce") - pd.to_datetime(ca_ev["delivery_date"], errors="coerce")
    ).dt.days.astype(float)
    ca_ev = ca_ev.rename(
        columns={"return_qty_clean": "return_quantity", "refund_amount_clean": "refund_amount"}
    ).drop(columns=[ret_col, "delivery_date"])
    ca_ev = chuan_bi_returns(ca_ev)
    delivered_ev = don[["order_id", "category", "region", "payment_method"]].copy()

    ca_mp = tra[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean"]].merge(
        don[["order_id", "region", "city_geo", "category", "order_source", "payment_method"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    key = ca_mp["return_reason"].astype(str).str.strip().str.lower()
    ca_mp["nhom"] = key.map(REASON_TO_GROUP)
    ca_mp["nhom_day_du"] = ca_mp["nhom"].map(lambda k: f"{k}. {NHOM_TEN[k]}")
    ca_mp["bo_phan"] = ca_mp["nhom"].map(lambda k: THU_VIEN_GIAI_PHAP[k]["bo_phan"])

    return {
        "don": don,
        "tra": tra,
        "returns_ev": ca_ev,
        "delivered_ev": delivered_ev,
        "ca_mp": ca_mp,
    }


_EMBEDDED_DON_B64 = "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"
_EMBEDDED_TRA_B64 = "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"


@st.cache_data(show_spinner="Đang tải dữ liệu gian hàng...")
def load_default_dataset() -> dict[str, pd.DataFrame]:
    don_path = ROOT_DIR / "orders_delivered_clean.csv"
    tra_path = ROOT_DIR / "returns_clean.csv"
    if don_path.exists() and tra_path.exists():
        don = pd.read_csv(don_path, encoding="utf-8-sig")
        tra = pd.read_csv(tra_path, encoding="utf-8-sig")
    elif _EMBEDDED_DON_B64 and _EMBEDDED_TRA_B64:
        don_csv = zlib.decompress(base64.b64decode(_EMBEDDED_DON_B64)).decode("utf-8")
        tra_csv = zlib.decompress(base64.b64decode(_EMBEDDED_TRA_B64)).decode("utf-8")
        don = pd.read_csv(io.StringIO(don_csv))
        tra = pd.read_csv(io.StringIO(tra_csv))
    else:
        raise FileNotFoundError("Không tìm thấy orders_delivered_clean.csv và returns_clean.csv.")
    return _build_derived_frames(don, tra)


@st.cache_data(show_spinner="Đang phân tích tệp CSV tải lên...")
def load_uploaded_dataset(don_bytes: bytes, tra_bytes: bytes) -> dict[str, pd.DataFrame]:
    don = pd.read_csv(io.BytesIO(don_bytes), encoding="utf-8-sig")
    tra = pd.read_csv(io.BytesIO(tra_bytes), encoding="utf-8-sig")
    return _build_derived_frames(don, tra)


def get_active_data() -> tuple[dict[str, pd.DataFrame], bool]:
    c_don = st.session_state.get("uploaded_don_bytes")
    c_tra = st.session_state.get("uploaded_tra_bytes")
    if c_don is not None and c_tra is not None:
        return load_uploaded_dataset(c_don, c_tra), True
    return load_default_dataset(), False


@st.cache_data(show_spinner=False)
def build_validated_json_payload(
    don: pd.DataFrame,
    ca_mp: pd.DataFrame,
    returns_ev: pd.DataFrame,
    e_val: float = 0.20,
    s_val: float = 0.20,
    u_val: float = 0.025,
) -> tuple[dict, bool, str]:
    ts = tham_so_cod(don, ca_mp)
    u_hv = (ts["p_cod"] - ts["p_tt"]) * ts["R_cod_vnd"] / max(ts["V_cod_vnd"], 1e-9)

    vung_u = sorted(ca_mp["region"].unique())
    nganh_u = sorted(ca_mp["category"].unique())
    pham_vi = (
        [(None, None)]
        + [(v, None) for v in vung_u]
        + [(None, n) for n in nganh_u]
        + [(v, n) for v in vung_u for n in nganh_u]
    )
    mp1_list = [mo_phong_nhom(ca_mp, g, ev_i, v, n) for v, n in pham_vi for g in THU_VIEN_GIAI_PHAP for ev_i in MUC_HIEU_QUA]
    mp2_list = [mo_phong_cod(ts, sv, uv) for sv in TY_LE_CHUYEN for uv in MUC_UU_DAI]
    uu_tien_list = thu_tu_uu_tien_54(ca_mp, ts, e=e_val, s=s_val, u=u_val)

    kq_cum = chay_phan_cum_kmeans(returns_ev, None)
    ho_so_43 = []
    for _, r in kq_cum["ho_so_cum"].iterrows():
        g_c = kq_cum["gan_cum"][kq_cum["gan_cum"]["cum"] == r["cum"]]
        ng_vc = g_c["category"].value_counts(normalize=True)
        ds_ng = [n.split(" &")[0] for n in ng_vc.index[: (1 if ng_vc.iloc[0] >= 0.5 else 2)]]
        tien_ca_str = (
            f"{fmt_num(r['tien_hoan_tb_nghin'] / 1000, 2)} triệu/ca"
            if r["tien_hoan_tb_nghin"] >= 1000
            else f"{fmt_int(r['tien_hoan_tb_nghin'])} nghìn/ca"
        )
        ho_so_43.append(
            {
                "cum": int(r["cum"]),
                "ten_cum": str(r["ten_cum"]),
                "so_ca": int(r["so_ca"]),
                "tien_hoan_trieu": round(float(r["tien_hoan_trieu"]), 1),
                "dac_trung": (
                    f"{tien_ca_str}, trả sau {fmt_num(r['ngay_tra_tb'], 1)} ngày; "
                    f"nhóm {r['nhom_chinh']} {r['ty_le_nhom_chinh'] * 100:.0f}%; {', '.join(ds_ng)}; "
                    f"COD {r['ty_le_cod'] * 100:.0f}%"
                ),
            }
        )

    # Gói giải pháp theo chuẩn Schema Phần 5.4
    gp_schema = []
    for nganh, pk in ca_mp.groupby("category"):
        if len(pk) < MIN_CASES_SEGMENT:
            continue
        d_cat = don[don["category"] == nganh]
        cod_m = d_cat["payment_method"] == "COD"
        chenh = float(d_cat.loc[cod_m, "is_returned"].mean() - d_cat.loc[~cod_m, "is_returned"].mean())
        them_d = bool(chenh >= 0.05)
        for nhom, g in pk.groupby("nhom"):
            tt = len(g) / len(pk)
            if tt < 0.30 and not (nhom == "D" and them_d):
                continue
            tv = THU_VIEN_GIAI_PHAP[nhom]
            gp_schema.append(
                {
                    "nganh": str(nganh),
                    "nhom": str(nhom),
                    "ten_nhom": tv["ten"],
                    "loai": "Chính" if tt >= 0.40 else ("Phụ" if tt >= 0.30 else "Luật COD"),
                    "ty_trong_ca_pct": round(tt * 100, 1),
                    "tien_hoan_vnd": round(float(g["refund_amount_clean"].sum())),
                    "bo_phan": tv["bo_phan"],
                    "giai_phap": tv["giai_phap"],
                    "kpi": tv["kpi"],
                }
            )
    gp_schema.sort(key=lambda x: x["tien_hoan_vnd"], reverse=True)

    def _ty_le_dict(cot: str) -> list[dict]:
        g = don.groupby(cot)["is_returned"].agg(so_don="size", so_tra="sum")
        g = g[g["so_don"] >= MIN_ORDERS_COD_GROUP].copy()
        g["ty_le_tra_pct"] = (g["so_tra"] / g["so_don"] * 100).round(1)
        out = []
        for idx_val, row in g.sort_values("ty_le_tra_pct", ascending=False).iterrows():
            out.append(
                {
                    "gia_tri": str(idx_val),
                    "so_don": int(row["so_don"]),
                    "so_tra": int(row["so_tra"]),
                    "ty_le_tra_pct": float(row["ty_le_tra_pct"]),
                }
            )
        return out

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
            "ty_le_tra": {c: _ty_le_dict(c) for c in ["payment_method", "category", "order_source", "region"]},
            "nguyen_nhan_theo_nganh": co_cau.reset_index().to_dict("records"),
        },
        "ho_so_cum": ho_so_43,
        "giai_phap": gp_schema,
        "mo_phong_1": mp1_list,
        "mo_phong_2": {
            "tham_so": {k: round(float(v), 4) for k, v in ts.items()},
            "u_hoa_von": round(float(u_hv), 4),
            "kich_ban": mp2_list,
        },
        "uu_tien": uu_tien_list,
    }
    try:
        validate(payload, SCHEMA_JSON)
        return payload, True, "PASS (JSON Schema Draft 2020-12)"
    except ValidationError as err:
        return payload, False, str(err.message)


# ============================================================================
# 5. BỘ NÃO TRỢ LÝ TƯ VẤN THÔNG MINH ECOMADVISOR
# ============================================================================
def _bo_dau(text: str) -> str:
    s = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("đ", "d")


CATEGORY_KEYWORDS = {
    "Thời trang Nam": ["thoi trang nam", "ao nam", "quan nam", "do nam"],
    "Thời trang Nữ": ["thoi trang nu", "vay", "dam", "ao nu", "do nu"],
    "Mỹ phẩm & Chăm sóc da": ["my pham", "cham soc da", "skincare", "kem duong", "mat na", "son"],
    "Mẹ & Bé": ["me & be", "me va be", "me be", "bim", "sua", "tre em"],
    "Điện tử & Phụ kiện": ["dien tu", "phu kien", "tai nghe", "loa", "sac", "cong nghe"],
    "Nhà cửa & Đời sống": ["nha cua", "doi song", "gia dung", "noi that", "bep"],
    "Thực phẩm & Đồ uống": ["thuc pham", "do uong", "do an", "banh", "hat", "granola"],
    "Thể thao & Du lịch": ["the thao", "du lich", "gym", "balo", "vali"],
}


def tao_phieu_ke_hoach_md(payload: dict, ca_mp: pd.DataFrame) -> str:
    tq = payload["tong_quan"]
    uu_tien = payload["uu_tien"]
    nong = diem_nong_tiet_kiem(ca_mp, 0.20).head(5)
    lines = [
        "# PHIẾU KẾ HOẠCH HÀNH ĐỘNG GIẢM HOÀN HÀNG – ECOMADVISOR",
        "",
        "## 1. Bức tranh hiện tại của Shop",
        f"- Tổng đơn giao thành công: **{fmt_int(tq['so_don_giao'])} đơn**",
        f"- Đơn bị hoàn trả: **{fmt_int(tq['so_ca_tra'])} đơn** (**{fmt_pct(tq['ty_le_tra_pct'])}**)",
        f"- Doanh thu thất thoát do hoàn: **{fmt_trieu(tq['tien_hoan_vnd'])} VNĐ**",
        "",
        "## 2. Ba việc ưu tiên triển khai ngay",
    ]
    for item in uu_tien:
        pv = ", ".join(item["nganh"]) if item["nganh"] else "Toàn bộ đơn thanh toán COD"
        lines.append(
            f"{item['thu_tu']}. **Nhóm {item['nhom']} ({pv})**: {item['viec']}  \n"
            f"   → Dự kiến giữ lại: **~{fmt_trieu(item['loi_ich_uoc_tinh_vnd'])} VNĐ** *(giả định: {item['gia_dinh']})*"
        )
    lines.extend(["", "## 3. Top 5 điểm nóng (Khu vực × Ngành hàng) xử lý trước"])
    for _, r in nong.iterrows():
        lines.append(
            f"- **{r['region']} – {r['category']}** ({int(r['so_ca'])} đơn hoàn): "
            f"{r['giai_phap']} → Giữ lại **+{fmt_trieu(r['tiet_kiem'])} VNĐ**."
        )
    return "\n".join(lines)


def advisor_tra_loi(
    cau_hoi: str,
    payload: dict,
    don: pd.DataFrame,
    ca_mp: pd.DataFrame,
    e_val: float = 0.20,
    s_val: float = 0.20,
    u_val: float = 0.025,
    q_val: float = 0.0,
) -> tuple[str, str]:
    q_norm = _bo_dau(cau_hoi)
    tq = payload["tong_quan"]
    ts_cod = tham_so_cod(don, ca_mp)

    matched_cats = [
        cat for cat, kws in CATEGORY_KEYWORDS.items()
        if any(kw in q_norm for kw in kws) and cat in don["category"].unique()
    ]
    if not matched_cats and "thoi trang" in q_norm:
        matched_cats = [c for c in ["Thời trang Nam", "Thời trang Nữ"] if c in don["category"].unique()]

    if matched_cats:
        blocks = []
        for cat in matched_cats:
            d_c = don[don["category"] == cat]
            c_c = ca_mp[ca_mp["category"] == cat]
            ty_le = len(c_c) / max(len(d_c), 1) * 100
            tien = float(c_c["refund_amount_clean"].sum())
            gp_cat = [g for g in payload["giai_phap"] if g["nganh"] == cat]
            nhom_top = c_c.groupby("nhom_day_du")["refund_amount_clean"].sum().sort_values(ascending=False)
            ly_do_chinh = str(nhom_top.index[0]) if not nhom_top.empty else "Chưa xác định"
            lines = [
                f"### :material/storefront: Chẩn đoán ngành **{cat}**",
                f"- **Thực trạng:** **{fmt_int(len(c_c))}/{fmt_int(len(d_c))} đơn** bị hoàn (**{fmt_pct(ty_le)}**), thất thoát **{fmt_trieu(tien)} ₫**.",
                f"- **Lý do gây mất tiền lớn nhất:** **{ly_do_chinh}**.",
            ]
            if gp_cat:
                g1 = gp_cat[0]
                lines.append(f"- **Giao ngay cho bộ phận {g1['bo_phan']}:** **{g1['giai_phap']}** *(KPI: {g1['kpi']})*.")
                if len(gp_cat) > 1:
                    g2 = gp_cat[1]
                    lines.append(f"- **Kết hợp thêm ({g2['bo_phan']}):** {g2['giai_phap']}.")
            lines.append(
                f"- **Tiền giữ lại ước tính:** Chặn được {int(e_val * 100)}% đơn hoàn giúp shop giữ lại **+{fmt_trieu(tien * e_val)} ₫**."
            )
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks), f"Đã tra cứu dữ liệu ngành {', '.join(matched_cats)} trong gói JSON chuẩn"

    if any(k in q_norm for k in ["cod", "tra truoc", "uu dai", "giam gia", "chiet khau", "momo", "thanh toan", "bom hang"]):
        pct_matches = re.findall(r"(\d+(?:[.,]\d+)?)\s*%", cau_hoi)
        u_test = u_val
        if pct_matches:
            vp = float(pct_matches[0].replace(",", ".")) / 100.0
            if 0 < vp <= 0.30:
                u_test = vp
        kq = cod_thuc_te(don, ts_cod, s_val, u_test, q_val)
        u_hv = payload["mo_phong_2"]["u_hoa_von"]
        loi = kq["loi_ich_thuc_vnd"]
        ket_luan = (
            f":green-badge[CÓ LỜI +{fmt_trieu(loi)} ₫] — Rất đáng triển khai!"
            if loi > 0
            else f":red-badge[BỊ LỖ {fmt_trieu(loi)} ₫] — Mức ưu đãi này vượt quá số tiền hoàn tiết kiệm được!"
        )
        ans = (
            f"### :material/payments: Đánh giá ưu đãi chuyển đơn COD sang Trả trước\n"
            f"- **Chênh lệch tại shop:** Đơn COD bị hoàn **{fmt_pct(ts_cod['p_cod'] * 100)}**, trong khi trả trước chỉ **{fmt_pct(ts_cod['p_tt'] * 100)}**.\n"
            f"- **Với mức giảm giá {fmt_pct(u_test * 100, 1)}** *(giả định {int(s_val * 100)}% khách COD đồng ý chuyển)*:\n"
            f"  - Giảm khoảng **{fmt_num(kq['ca_tranh_duoc'], 1)} đơn hoàn**, tiết kiệm **{fmt_trieu(kq['tien_hoan_giam_vnd'])} ₫**.\n"
            f"  - Tổng chi phí ưu đãi bỏ ra: **{fmt_trieu(kq['chi_phi_uu_dai_vnd'] + kq['chi_phi_lan_vnd'])} ₫**.\n"
            f"  - **Lợi ích ròng:** {ket_luan}\n"
            f"- **Khuyến nghị:** Mức ưu đãi hòa vốn tối đa là **{fmt_pct(u_hv * 100, 1)}**. Shop nên tặng **2% – 3%** khi gọi điện xác nhận đơn COD."
        )
        return ans, "Đã chạy mô hình độ nhạy mo_phong_2 (COD sang trả trước)"

    if any(k in q_norm for k in ["kenh", "tiktok", "shopee", "facebook", "lazada", "website", "app", "tinh", "vung", "mien", "ha noi", "ho chi minh", "dong nai", "hai phong"]):
        ds_kenh = payload["phan_tich"]["ty_le_tra"]["order_source"]
        ds_vung = payload["phan_tich"]["ty_le_tra"]["region"]
        tinh_df = phan_tich_ty_le_tra(don, "city_geo", min_don=30)
        k_top, k_low = ds_kenh[0], ds_kenh[-1]
        tinh_line = ""
        if not tinh_df.empty:
            t1, t2 = tinh_df.iloc[0], tinh_df.iloc[1] if len(tinh_df) > 1 else tinh_df.iloc[0]
            tinh_line = (
                f"- **Tỉnh / Thành phố hoàn cao nhất:** **{t1['nhom_phan_tich']}** (**{fmt_pct(t1['ty_le_tra_pct'])}**) "
                f"và **{t2['nhom_phan_tich']}** (**{fmt_pct(t2['ty_le_tra_pct'])}**).\n"
            )
        ans = (
            f"### :material/local_shipping: Chẩn đoán theo Kênh bán & Địa lý\n"
            f"- **Kênh bán rủi ro nhất:** **{k_top['gia_tri']}** (**{fmt_pct(k_top['ty_le_tra_pct'])}**) và **{ds_kenh[1]['gia_tri']}** "
            f"(**{fmt_pct(ds_kenh[1]['ty_le_tra_pct'])}**); ổn định nhất là **{k_low['gia_tri']}** ({fmt_pct(k_low['ty_le_tra_pct'])}).\n"
            f"- **Khu vực vùng miền:** Cao nhất là miền **{ds_vung[0]['gia_tri']}** (**{fmt_pct(ds_vung[0]['ty_le_tra_pct'])}**).\n"
            f"{tinh_line}"
            f"- **Việc cần làm:** Với đơn từ *Facebook & TikTok Shop*, khách hay chốt nhanh trên livestream nên cần **gọi xác nhận lại size/màu và mời chuyển khoản trước khi đóng hàng**."
        )
        return ans, "Đã tra cứu khối phan_tich.ty_le_tra (Kênh bán & Tỉnh thành)"

    if any(k in q_norm for k in ["kho", "dong goi", "qc", "van chuyen", "vo", "mop", "loi", "size", "mo ta", "noi dung", "bo phan"]):
        b4 = (
            ca_mp.groupby(["nhom", "nhom_day_du", "bo_phan"], as_index=False)
            .agg(so_ca=("order_id", "count"), tien=("refund_amount_clean", "sum"))
            .sort_values("tien", ascending=False)
        )
        lines = ["### :material/inventory_2: Đầu việc ưu tiên theo 4 bộ phận của Shop"]
        for _, r in b4.iterrows():
            lines.append(
                f"- **{r['bo_phan']}** *(xử lý {r['nhom_day_du']} – mất **{fmt_trieu(r['tien'])} ₫** / {int(r['so_ca'])} đơn)*:  \n"
                f"  → Hành động: **{THU_VIEN_GIAI_PHAP[r['nhom']]['giai_phap']}**."
            )
        return "\n".join(lines), "Đã tổng hợp đầu việc từ thư viện giải pháp 4 bộ phận"

    if any(k in q_norm for k in ["cum", "phan cum", "kmeans", "rui ro", "gia tri cao", "tra muon"]):
        lines = ["### :material/hub: 4 Chân dung nhóm đơn hoàn rủi ro nhất"]
        for r in payload["ho_so_cum"]:
            lines.append(
                f"- **Nhóm #{r['cum']} – {r['ten_cum']}** (**{r['so_ca']} đơn** · mất **{fmt_num(r['tien_hoan_trieu'], 1)} triệu ₫**): {r['dac_trung']}."
            )
        lines.append(
            "\n:material/tips_and_updates: **Lưu ý vàng:** Nhóm **Điện tử giá trị cao bị lỗi, hư hỏng** chỉ 35 đơn nhưng mất tới **115,1 triệu ₫** (~3,3 triệu/đơn) — cần kiểm tra kỹ từng máy trên 2 triệu trước khi giao!"
        )
        return "\n".join(lines), "Đã tra cứu khối ho_so_cum (Phân cụm K-Means k=4)"

    uu = payload["uu_tien"]
    nong_top = diem_nong_tiet_kiem(ca_mp, e_val).head(3)
    nong_lines = "\n".join(
        f"  - **{r['region']} · {r['category']}** ({int(r['so_ca'])} đơn): giữ lại **+{fmt_trieu(r['tiet_kiem'])} ₫**"
        for _, r in nong_top.iterrows()
    )
    ans = (
        f"### :material/auto_awesome: Kế hoạch 3 bước giảm hoàn hàng hiệu quả nhất cho Shop\n"
        f"Shop hiện có **{fmt_int(tq['so_ca_tra'])}/{fmt_int(tq['so_don_giao'])} đơn bị hoàn** (**{fmt_pct(tq['ty_le_tra_pct'])}**), "
        f"mất **{fmt_trieu(tq['tien_hoan_vnd'])} ₫**. Thứ tự ưu tiên mang lại nhiều tiền nhất:\n\n"
        f"1. :red-badge[Bước 1] **Siết QC & Bọc chống sốc 2 lớp cho Điện tử, Nhà cửa:**  \n"
        f"   *{uu[0]['viec']}* → Giữ lại **~{fmt_trieu(uu[0]['loi_ich_uoc_tinh_vnd'])} ₫**.\n"
        f"2. :orange-badge[Bước 2] **Thêm bảng size chuẩn & Video cận chất liệu cho Thời trang, Mỹ phẩm, Mẹ & Bé:**  \n"
        f"   *{uu[1]['viec']}* → Giữ lại **~{fmt_trieu(uu[1]['loi_ich_uoc_tinh_vnd'])} ₫**.\n"
        f"3. :blue-badge[Bước 3] **Gọi xác nhận & Tặng ưu đãi 2,5% chuyển đơn COD sang trả trước:**  \n"
        f"   Lợi ích ròng **~{fmt_trieu(uu[2]['loi_ich_uoc_tinh_vnd'])} ₫** *(đã trừ chi phí mã giảm giá)*.\n\n"
        f"**Top 3 điểm nóng nên sửa ngay tuần này:**\n{nong_lines}"
    )
    return ans, "Đã tổng hợp từ khối tong_quan, uu_tien & diem_nong trong JSON chuẩn"


# ============================================================================
# 6. GIAO DIỆN 4 TRANG HIỆN ĐẠI (TRANG CHỦ, CHẨN ĐOÁN, GIẢI PHÁP, ECOMADVISOR)
# ============================================================================
def render_trang_chu() -> None:
    bundle, _ = get_active_data()
    don, tra, ca_mp = bundle["don"], bundle["tra"], bundle["ca_mp"]

    so_don = len(don)
    so_ca = len(ca_mp)
    ty_le_tra = so_ca / max(so_don, 1) * 100
    tong_hoan = float(ca_mp["refund_amount_clean"].sum())
    tiet_kiem_20 = tong_hoan * 0.20

    render_hero_banner(
        badge_text="● ECOMINSIGHT · BẢNG ĐIỀU KHIỂN CHỦ SHOP",
        title_text="Tổng quan sức khỏe đơn hàng & Điểm rò rỉ doanh thu",
        subtitle_text="Nhìn nhanh trong 30 giây để biết shop đang mất tiền hoàn ở đâu và 3 việc cần giao ngay hôm nay.",
        so_don=so_don,
        so_ca=so_ca,
        ty_le=ty_le_tra,
        tong_hoan=tong_hoan,
        gradient="linear-gradient(135deg, #1E1B4B 0%, #2563EB 54%, #06B6D4 100%)",
    )

    don_trend, tyle_trend, hoan_trend = None, None, None
    theo_thang = pd.DataFrame()
    if "thang_dat" in don.columns and don["thang_dat"].notna().any():
        theo_thang = (
            don.groupby("thang_dat", as_index=False)
            .agg(
                so_don_giao=("order_id", "count"),
                so_don_tra=("is_returned", "sum"),
                tien_hoan_trieu=("refund_amount_clean", lambda s: round(float(s.fillna(0).sum()) / 1e6, 2)),
            )
            .sort_values("thang_dat")
        )
        theo_thang["ty_le_tra_pct"] = (theo_thang["so_don_tra"] / theo_thang["so_don_giao"] * 100).round(1)
        if len(theo_thang) >= 3:
            don_trend = [int(x) for x in theo_thang["so_don_giao"].tolist()]
            tyle_trend = [float(x) for x in theo_thang["ty_le_tra_pct"].tolist()]
            hoan_trend = [float(x) for x in theo_thang["tien_hoan_trieu"].tolist()]

    # 4 Thẻ KPI đa sắc có viền màu + Sparklines
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True, key="kpi_blue"):
            st.metric(
                "Đơn giao thành công",
                f"{fmt_int(so_don)} đơn",
                f"Trên {don['category'].nunique()} ngành hàng",
                delta_color="off",
                chart_data=don_trend,
                chart_type="area",
            )
    with c2:
        with st.container(border=True, key="kpi_rose"):
            st.metric(
                "Tỷ lệ đơn bị hoàn",
                fmt_pct(ty_le_tra),
                f"{fmt_int(so_ca)} đơn bị trả lại",
                delta_color="inverse",
                chart_data=tyle_trend,
                chart_type="line",
            )
    with c3:
        with st.container(border=True, key="kpi_amber"):
            st.metric(
                "Doanh thu mất do hoàn",
                f"{fmt_trieu(tong_hoan)} ₫",
                f"TB {fmt_num(tong_hoan / max(so_ca, 1) / 1e3, 0)}k ₫ / đơn hoàn",
                delta_color="inverse",
                chart_data=hoan_trend,
                chart_type="bar",
            )
    with c4:
        with st.container(border=True, key="kpi_emerald"):
            st.metric(
                "Có thể giữ lại ngay",
                f"+{fmt_trieu(tiet_kiem_20)} ₫",
                "Nếu chặn được 20% đơn hoàn",
                delta_color="normal",
            )

    # 2 Biểu đồ ECharts rực rỡ + 1 câu nhận xét ngắn
    col_l, col_r = st.columns([1, 1.15])
    with col_l:
        with st.container(border=True):
            st.subheader("Tiền hoàn đang chảy đi vì lý do gì?")
            nhom_sum = (
                ca_mp.groupby(["nhom", "nhom_day_du"], as_index=False)
                .agg(
                    so_ca=("order_id", "count"),
                    tien_trieu=("refund_amount_clean", lambda s: round(float(s.sum()) / 1e6, 1)),
                )
                .sort_values("tien_trieu", ascending=False)
            )
            nhom_sum["pct"] = (nhom_sum["tien_trieu"] / max(nhom_sum["tien_trieu"].sum(), 1e-9) * 100).round(1)
            donut_data = [
                {
                    "name": str(r["nhom_day_du"]),
                    "value": float(r["tien_trieu"]),
                    "itemStyle": {"color": NHOM_COLORS.get(str(r["nhom"]), "#3B82F6")},
                }
                for _, r in nhom_sum.iterrows()
            ]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "formatter": "{b}<br/>Tiền hoàn: <b>{c} triệu ₫</b> ({d}%)"},
                    "legend": {"bottom": 0, "icon": "circle"},
                    "series": [
                        {
                            "name": "Tiền hoàn",
                            "type": "pie",
                            "radius": ["44%", "72%"],
                            "center": ["50%", "44%"],
                            "itemStyle": {"borderRadius": 8, "borderColor": "#ffffff", "borderWidth": 2},
                            "label": {"show": True, "formatter": "{c} tr\n({d}%)", "fontWeight": "bold"},
                            "data": donut_data,
                        }
                    ],
                },
                height=300,
                alt="Biểu đồ vòng tròn Donut cơ cấu tiền hoàn theo 4 nhóm nguyên nhân",
            )
            t1 = nhom_sum.iloc[0]
            t2 = nhom_sum.iloc[1] if len(nhom_sum) > 1 else t1
            st.caption(
                f":material/tips_and_updates: **Điểm mấu chốt:** **{t1['nhom_day_du']}** và **{t2['nhom_day_du']}** "
                f"chiếm tới **{fmt_pct(t1['pct'] + t2['pct'])}** tổng số tiền shop bị mất."
            )

    with col_r:
        with st.container(border=True):
            st.subheader("Diễn biến đơn giao & tỷ lệ hoàn theo tháng")
            if not theo_thang.empty:
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": "8%", "right": "8%", "bottom": "14%", "top": "16%"},
                        "xAxis": {
                            "type": "category",
                            "data": [str(x) for x in theo_thang["thang_dat"].tolist()],
                        },
                        "yAxis": [
                            {"type": "value", "name": "Đơn giao"},
                            {"type": "value", "name": "% Hoàn"},
                        ],
                        "series": [
                            {
                                "name": "Đơn đã giao",
                                "type": "bar",
                                "data": [int(x) for x in theo_thang["so_don_giao"].tolist()],
                                "itemStyle": {"color": "#3B82F6", "borderRadius": [6, 6, 0, 0]},
                            },
                            {
                                "name": "Tỷ lệ hoàn (%)",
                                "type": "line",
                                "yAxisIndex": 1,
                                "smooth": True,
                                "symbolSize": 7,
                                "lineStyle": {"width": 3, "color": "#F43F5E"},
                                "itemStyle": {"color": "#F43F5E"},
                                "data": [float(x) for x in theo_thang["ty_le_tra_pct"].tolist()],
                            },
                        ],
                    },
                    height=300,
                    alt="Biểu đồ kết hợp số đơn giao và đường tỷ lệ hoàn hàng theo tháng",
                )
                dinh = theo_thang.loc[theo_thang["ty_le_tra_pct"].idxmax()]
                st.caption(
                    f":material/tips_and_updates: **Xu hướng:** Tỷ lệ hoàn cao nhất vào tháng **{dinh['thang_dat']}** "
                    f"(**{fmt_pct(dinh['ty_le_tra_pct'])}**), trung bình toàn kỳ ở mức **{fmt_pct(ty_le_tra)}**."
                )

    # 3 Thẻ hành động ưu tiên đa sắc
    ts_cod = tham_so_cod(don, ca_mp)
    uu_tien_3 = thu_tu_uu_tien_54(ca_mp, ts_cod, e=0.20, s=0.20, u=0.025)

    st.subheader("3 việc ưu tiên giúp shop giữ lại tiền ngay tháng này")
    PRIO_META = [
        ("prio_1", "red", "Ưu tiên #1 · Chặn khoản lỗ lớn nhất", "QC & Vận chuyển"),
        ("prio_2", "orange", "Ưu tiên #2 · Giảm số đơn hoàn nhiều nhất", "Nội dung & Bảng size"),
        ("prio_3", "blue", "Ưu tiên #3 · Giảm bom hàng COD", "Thanh toán & CSKH"),
    ]
    p_cols = st.columns(3)
    for idx, item in enumerate(uu_tien_3):
        c_key, mau, nhan, bp = PRIO_META[idx % 3]
        with p_cols[idx % 3]:
            with st.container(border=True, key=c_key):
                st.badge(nhan, icon=":material/assignment_turned_in:", color=mau)
                st.markdown(f"**{item['viec']}**")
                if item["nganh"]:
                    st.caption("Ngành trọng tâm: **" + ", ".join(item["nganh"]) + "**")
                else:
                    st.caption(
                        f"Đơn COD bị hoàn **{fmt_pct(ts_cod['p_cod'] * 100)}** "
                        f"(cao hơn trả trước **{fmt_pct((ts_cod['p_cod'] - ts_cod['p_tt']) * 100)}**)."
                    )
                st.markdown(
                    f":green-badge[:material/savings: Giữ lại ~{fmt_trieu(item['loi_ich_uoc_tinh_vnd'])} ₫] "
                    f":violet-badge[{bp}]"
                )

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Soi chi tiết ngành & kênh bị hoàn", icon=":material/query_stats:", width="stretch", key="nav_go_diag"):
            st.switch_page(PAGE_DIAG)
    with b2:
        if st.button("Tính thử tiền tiết kiệm cho shop", icon=":material/savings:", type="primary", width="stretch", key="nav_go_sol"):
            st.switch_page(PAGE_SOL)
    with b3:
        if st.button("Hỏi trợ lý EcomAdvisor ngay", icon=":material/smart_toy:", width="stretch", key="nav_go_adv"):
            st.switch_page(PAGE_ADV)

    with st.expander("Xem chi tiết dữ liệu sạch & Tải tệp CSV gốc (Dành cho kiểm tra chuyên sâu)", icon=":material/table_view:"):
        st.caption("Dữ liệu đã qua khử trùng `order_id`, đối soát số lượng trả thực tế và tính lại tiền hoàn sau chiết khấu.")
        xem_loai = st.segmented_control(
            "Chọn bảng xem trước (30 dòng đầu)",
            options=["Đơn đã giao (1.600 dòng)", "Đơn hoàn trả (409 dòng)"],
            default="Đơn đã giao (1.600 dòng)",
            key="home_raw_view",
        )
        if xem_loai == "Đơn hoàn trả (409 dòng)":
            st.dataframe(tra.head(30), hide_index=True, alt="Xem trước 30 dòng bảng đơn hoàn trả sạch")
        else:
            st.dataframe(don.head(30), hide_index=True, alt="Xem trước 30 dòng bảng đơn đã giao sạch")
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


def render_chan_doan() -> None:
    bundle, _ = get_active_data()
    don, ca_mp, returns_ev, delivered_ev = (
        bundle["don"],
        bundle["ca_mp"],
        bundle["returns_ev"],
        bundle["delivered_ev"],
    )

    render_hero_banner(
        badge_text="● CHẨN ĐOÁN HOÀN HÀNG & BẮT BỆNH TỰ ĐỘNG",
        title_text="Đâu đang bị hoàn nhiều nhất & Vì sao khách trả hàng?",
        subtitle_text="Chọn bất kỳ ngành hàng nào để nhận ngay gợi ý khắc phục cho đúng bộ phận mà không cần tự đọc bảng số liệu.",
        so_don=len(don),
        so_ca=len(ca_mp),
        ty_le=len(ca_mp) / max(len(don), 1) * 100,
        tong_hoan=float(ca_mp["refund_amount_clean"].sum()),
        gradient="linear-gradient(135deg, #311042 0%, #7C3AED 52%, #EC4899 100%)",
    )

    with st.container(border=True):
        f1, f2 = st.columns([1.2, 1.5], vertical_alignment="bottom")
        vung_chon = f1.segmented_control(
            "Khu vực khách nhận",
            options=["Cả nước"] + sorted(don["region"].dropna().unique()),
            default="Cả nước",
            key="diag_region",
        ) or "Cả nước"
        nganh_chon = f2.selectbox(
            "Chọn ngành hàng muốn kiểm tra",
            options=[TAT_CA_NGANH] + sorted(don["category"].dropna().unique()),
            key="diag_category",
        )

    vung_val = None if vung_chon == "Cả nước" else vung_chon
    don_vung = don if vung_val is None else don[don["region"] == vung_val]
    ca_vung = ca_mp if vung_val is None else ca_mp[ca_mp["region"] == vung_val]
    don_pv = don_vung if nganh_chon == TAT_CA_NGANH else don_vung[don_vung["category"] == nganh_chon]
    ca_pv = ca_vung if nganh_chon == TAT_CA_NGANH else ca_vung[ca_vung["category"] == nganh_chon]

    # Hộp Gợi ý hành động ngay tại chỗ (màu xanh ngọc nổi bật)
    gp_all = chay_luat_giai_phap_51(returns_ev, delivered_ev, vung=vung_val)
    with st.container(border=True, key="action_spotlight"):
        if nganh_chon == TAT_CA_NGANH:
            b_top = phan_tich_ty_le_tra(don_vung, "category", min_don=10)
            ng_cao = b_top.iloc[0] if not b_top.empty else None
            gp_top = gp_all.iloc[0] if not gp_all.empty else None
            c_txt, c_act = st.columns([3.5, 1.2], vertical_alignment="center")
            with c_txt:
                st.badge("Phát hiện tự động & Việc nên làm ngay", icon=":material/auto_awesome:", color="green")
                if ng_cao is not None and gp_top is not None:
                    st.markdown(
                        f"- **Tỷ lệ hoàn cao nhất:** **{ng_cao['nhom_phan_tich']}** (**{fmt_pct(ng_cao['ty_le_tra_pct'])}**).  \n"
                        f"- **Mất nhiều tiền nhất:** **{gp_top['nganh_hang']}** do *{gp_top['ten_nhom']}* (**{fmt_num(gp_top['tien_hoan_nhom_trieu'], 1)} triệu ₫**).  \n"
                        f"- **Gợi ý xử lý trước:** Giao bộ phận **{gp_top['bo_phan']}** thực hiện: **{gp_top['giai_phap']}**."
                    )
            with c_act:
                if st.button("Tính tiền tiết kiệm", icon=":material/savings:", type="primary", width="stretch", key="diag_btn_all"):
                    st.switch_page(PAGE_SOL)
        else:
            gp_ng = gp_all[gp_all["nganh_hang"] == nganh_chon] if not gp_all.empty else pd.DataFrame()
            tl_ng = len(ca_pv) / max(len(don_pv), 1) * 100
            tien_ng = float(ca_pv["refund_amount_clean"].sum())
            c_txt, c_act = st.columns([3.5, 1.2], vertical_alignment="center")
            with c_txt:
                st.badge(f"Đơn thuốc cải thiện cho: {nganh_chon}", icon=":material/tips_and_updates:", color="green")
                st.markdown(
                    f"Ngành này có **{fmt_int(len(ca_pv))}/{fmt_int(len(don_pv))} đơn bị hoàn** "
                    f"(**{fmt_pct(tl_ng)}**), mất **{fmt_trieu(tien_ng)} ₫**."
                )
                if not gp_ng.empty:
                    u1 = gp_ng.iloc[0]
                    st.markdown(
                        f":red-badge[Việc số 1] **{u1['giai_phap']}** "
                        f":violet-badge[Bộ phận: {u1['bo_phan']}] :blue-badge[KPI: {u1['kpi']}]"
                    )
                    if len(gp_ng) > 1:
                        u2 = gp_ng.iloc[1]
                        st.caption(f"Kết hợp thêm: {u2['giai_phap']} ({u2['bo_phan']}).")
            with c_act:
                if st.button("Mô phỏng ngành này", icon=":material/savings:", type="primary", width="stretch", key="diag_btn_cat"):
                    st.session_state.sim_nganh = nganh_chon
                    st.session_state.sim_vung = vung_val
                    st.switch_page(PAGE_SOL)

    goc_nhin = st.segmented_control(
        "Chọn góc nhìn trực quan",
        options=[
            "1. Đâu bị hoàn nhiều nhất?",
            "2. Vì sao khách trả hàng?",
            "3. Chân dung 4 nhóm đơn rủi ro",
        ],
        default="1. Đâu bị hoàn nhiều nhất?",
        key="diag_tab",
    ) or "1. Đâu bị hoàn nhiều nhất?"

    if goc_nhin.startswith("1"):
        CHIEU_MAP = {
            "Ngành hàng": "category",
            "Thanh toán (COD vs Trả trước)": "payment_method",
            "Kênh bán hàng": "order_source",
            "Tỉnh / Thành phố": "city_geo",
        }
        with st.container(border=True):
            chieu_ten = st.segmented_control(
                "So sánh theo chiều",
                options=list(CHIEU_MAP.keys()),
                default="Ngành hàng" if nganh_chon == TAT_CA_NGANH else "Thanh toán (COD vs Trả trước)",
                key="diag_dim_41",
            ) or "Ngành hàng"

            col_k = CHIEU_MAP[chieu_ten]
            df_xet = don_vung if col_k == "category" else don_pv
            min_d = 30 if len(df_xet) >= 150 else 5
            b41 = phan_tich_ty_le_tra(df_xet, col_k, min_don=min_d)

            if b41.empty:
                st.warning("Chưa đủ số đơn tối thiểu để so sánh tin cậy.", title="Mẫu nhỏ")
            else:
                tb_xet = round(float(df_xet["is_returned"].mean() * 100), 1)
                b41_rev = b41.iloc[::-1]
                bar_items = [
                    {
                        "value": float(r["ty_le_tra_pct"]),
                        "itemStyle": {
                            "color": "#F43F5E" if float(r["ty_le_tra_pct"]) > tb_xet else "#3B82F6",
                            "borderRadius": [0, 6, 6, 0],
                        },
                    }
                    for _, r in b41_rev.iterrows()
                ]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": "22%", "right": "10%", "top": "8%", "bottom": "10%"},
                        "xAxis": {"type": "value", "name": "% Hoàn"},
                        "yAxis": {
                            "type": "category",
                            "data": [str(x) for x in b41_rev["nhom_phan_tich"].tolist()],
                        },
                        "series": [
                            {
                                "name": "Tỷ lệ hoàn (%)",
                                "type": "bar",
                                "barMaxWidth": 28,
                                "data": bar_items,
                                "label": {"show": True, "position": "right", "formatter": "{c}%", "fontWeight": "bold"},
                                "markLine": {
                                    "symbol": "none",
                                    "lineStyle": {"color": "#F59E0B", "width": 2, "type": "dashed"},
                                    "data": [{"xAxis": tb_xet, "name": "TB"}],
                                },
                            }
                        ],
                    },
                    height=max(260, len(b41) * 42),
                    alt=f"Biểu đồ thanh ngang tỷ lệ hoàn theo {chieu_ten.lower()}",
                )
                dau, cuoi = b41.iloc[0], b41.iloc[-1]
                st.caption(
                    f":material/tips_and_updates: **Nhận xét nhanh:** Các thanh **màu đỏ san hô** đang vượt mức hoàn trung bình (**{fmt_pct(tb_xet)}**). "
                    f"**{dau['nhom_phan_tich']}** cao nhất (**{fmt_pct(dau['ty_le_tra_pct'])}**), trong khi **{cuoi['nhom_phan_tich']}** chỉ **{fmt_pct(cuoi['ty_le_tra_pct'])}**."
                )
                with st.expander(f"Xem bảng số liệu chi tiết ({chieu_ten})", icon=":material/table_view:"):
                    st.dataframe(b41, hide_index=True, alt=f"Bảng chi tiết tỷ lệ hoàn theo {chieu_ten.lower()}")

    elif goc_nhin.startswith("2"):
        if ca_pv.empty:
            st.warning("Không có đơn hoàn trong bộ lọc này.", title="Trống")
        else:
            tong_ca = len(ca_pv)
            tong_tr = float(ca_pv["refund_amount_clean"].sum()) / 1e6
            b4 = (
                ca_pv.groupby(["nhom", "nhom_day_du", "bo_phan"], as_index=False)
                .agg(
                    so_ca=("order_id", "count"),
                    tien_tr=("refund_amount_clean", lambda s: round(float(s.sum()) / 1e6, 1)),
                )
                .sort_values("tien_tr", ascending=False)
            )
            b4["pct_ca"] = (b4["so_ca"] / max(tong_ca, 1) * 100).round(1)
            b4["pct_tien"] = (b4["tien_tr"] / max(tong_tr, 1e-9) * 100).round(1)

            c1, c2 = st.columns(2)
            with c1:
                with st.container(border=True):
                    st.subheader("Lệch pha giữa % Số đơn hoàn và % Tiền mất đi")
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "legend": {"top": 0},
                            "grid": {"left": "10%", "right": "6%", "bottom": "16%", "top": "16%"},
                            "xAxis": {
                                "type": "category",
                                "data": [str(x).split(". ")[1] for x in b4["nhom_day_du"].tolist()],
                                "axisLabel": {"interval": 0, "rotate": 12},
                            },
                            "yAxis": {"type": "value", "name": "%"},
                            "series": [
                                {
                                    "name": "% Số đơn hoàn",
                                    "type": "bar",
                                    "itemStyle": {"color": "#6366F1", "borderRadius": [5, 5, 0, 0]},
                                    "label": {"show": True, "position": "top", "formatter": "{c}%"},
                                    "data": [float(x) for x in b4["pct_ca"].tolist()],
                                },
                                {
                                    "name": "% Tiền mất đi",
                                    "type": "bar",
                                    "itemStyle": {"color": "#F43F5E", "borderRadius": [5, 5, 0, 0]},
                                    "label": {"show": True, "position": "top", "formatter": "{c}%"},
                                    "data": [float(x) for x in b4["pct_tien"].tolist()],
                                },
                            ],
                        },
                        height=310,
                        alt="Biểu đồ đối chiếu phần trăm số đơn và phần trăm tiền hoàn",
                    )
                    top_t = b4.iloc[0]
                    st.caption(
                        f":material/tips_and_updates: **{top_t['nhom_day_du']}** ngốn nhiều tiền nhất "
                        f"(**{fmt_num(top_t['tien_tr'], 1)} triệu ₫** – **{fmt_pct(top_t['pct_tien'])}**): *{NHOM_MO_TA_NGAN[top_t['nhom']]}*."
                    )

            with c2:
                with st.container(border=True):
                    st.subheader("Cơ cấu lý do hoàn của từng ngành hàng")
                    co_cau = (
                        pd.crosstab(index=ca_vung["category"], columns=ca_vung["nhom"], normalize="index") * 100
                    ).round(1)
                    cats_y = [str(x) for x in co_cau.index.tolist()]
                    series_st = []
                    for code in ["A", "B", "C", "D"]:
                        vals = [float(co_cau.loc[c, code]) if code in co_cau.columns else 0.0 for c in cats_y]
                        series_st.append(
                            {
                                "name": f"{code}. {NHOM_TEN[code]}",
                                "type": "bar",
                                "stack": "total",
                                "itemStyle": {"color": NHOM_COLORS[code]},
                                "data": vals,
                            }
                        )
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                            "legend": {"top": 0},
                            "grid": {"left": "27%", "right": "6%", "bottom": "10%", "top": "16%"},
                            "xAxis": {"type": "value", "max": 100},
                            "yAxis": {"type": "category", "data": cats_y},
                            "series": series_st,
                        },
                        height=310,
                        alt="Biểu đồ thanh chồng 100 phần trăm cơ cấu nguyên nhân theo ngành hàng",
                    )
                    st.caption(
                        ":material/tips_and_updates: *Điện tử & Nhà cửa* đỏ rực vì lỗi/vỡ khi giao (Nhóm C); "
                        "*Thời trang & Mỹ phẩm* cam đậm vì lệch size/mô tả (Nhóm A)."
                    )

            with st.expander("Xem bảng chi tiết 4 nhóm & 7 lý do trả hàng gốc", icon=":material/table_view:"):
                st.dataframe(b4, hide_index=True, alt="Bảng tổng hợp 4 nhóm nguyên nhân")
                b7 = (
                    ca_pv.groupby(["return_reason", "nhom_day_du", "bo_phan"], as_index=False)
                    .agg(
                        so_ca=("order_id", "count"),
                        tien_trieu=("refund_amount_clean", lambda s: round(float(s.sum()) / 1e6, 1)),
                    )
                    .sort_values("tien_trieu", ascending=False)
                )
                st.dataframe(b7, hide_index=True, alt="Bảng 7 lý do trả hàng chi tiết")

    else:
        kq_mc = chay_phan_cum_kmeans(returns_ev, None)
        hs = kq_mc["ho_so_cum"]
        st.markdown("**Hệ thống gom 409 đơn hoàn thành 4 chân dung rõ rệt để shop khoanh vùng xử lý:**")

        p_cols = st.columns(4)
        BADGE_C = ["blue", "red", "orange", "violet"]
        for idx, (_, r) in enumerate(hs.iterrows()):
            la_nguy = float(r["tien_hoan_tb_nghin"]) == float(hs["tien_hoan_tb_nghin"].max())
            c_key = "cluster_danger" if la_nguy else f"cluster_{idx}"
            with p_cols[idx % 4]:
                with st.container(border=True, key=c_key):
                    st.badge(
                        f"Nhóm #{int(r['cum'])} · {'Rủi ro tiền lớn nhất' if la_nguy else 'Cần theo dõi'}",
                        color="red" if la_nguy else BADGE_C[idx % 4],
                    )
                    st.markdown(f"**{r['ten_cum']}**")
                    st.metric(
                        "Tiền hoàn",
                        f"{fmt_num(r['tien_hoan_trieu'], 1)} triệu ₫",
                        f"{fmt_pct(r['ty_le_tien_hoan'] * 100)} tiền · {fmt_int(r['so_ca'])} đơn",
                        delta_color="off",
                    )
                    st.caption(
                        f"TB **{fmt_int(r['tien_hoan_tb_nghin'])}k ₫/đơn** · Trả sau **{fmt_num(r['ngay_tra_tb'], 1)} ngày** · "
                        f"Ngành **{r['nganh_noi_bat']}**."
                    )

        with st.container(border=True):
            st.subheader("Đối chiếu % Số lượng đơn và % Tiền mất đi giữa 4 chân dung")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {"top": 0},
                    "grid": {"left": "8%", "right": "6%", "bottom": "14%", "top": "16%"},
                    "xAxis": {
                        "type": "category",
                        "data": [f"#{int(r['cum'])} {r['ten_cum']}" for _, r in hs.iterrows()],
                    },
                    "yAxis": {"type": "value", "name": "%"},
                    "series": [
                        {
                            "name": "% Số đơn hoàn",
                            "type": "bar",
                            "itemStyle": {"color": "#06B6D4", "borderRadius": [6, 6, 0, 0]},
                            "label": {"show": True, "position": "top", "formatter": "{c}%"},
                            "data": [round(float(x) * 100, 1) for x in hs["ty_le_ca"].tolist()],
                        },
                        {
                            "name": "% Tiền hoàn mất đi",
                            "type": "bar",
                            "itemStyle": {"color": "#F43F5E", "borderRadius": [6, 6, 0, 0]},
                            "label": {"show": True, "position": "top", "formatter": "{c}%"},
                            "data": [round(float(x) * 100, 1) for x in hs["ty_le_tien_hoan"].tolist()],
                        },
                    ],
                },
                height=280,
                alt="Biểu đồ so sánh phần trăm số đơn và phần trăm tiền hoàn của 4 cụm K-Means",
            )
            top_c = hs.loc[hs["tien_hoan_tb_nghin"].idxmax()]
            st.caption(
                f":material/tips_and_updates: **Kết luận đắt giá:** Nhóm **{top_c['ten_cum']}** chỉ chiếm "
                f"**{fmt_pct(top_c['ty_le_ca'] * 100)}** số đơn nhưng làm mất **{fmt_pct(top_c['ty_le_tien_hoan'] * 100)}** tiền hoàn — "
                "chỉ cần đồng kiểm và bọc kỹ các đơn trên 2 triệu là giảm ngay thiệt hại!"
            )

        with st.expander("Xem chi tiết mô hình K-Means, Hệ số Silhouette & Tải CSV (Phần 4.3)", icon=":material/tune:"):
            k_tot = int(kq_mc["k_toi_uu"])
            k_thu = st.slider("Thử nghiệm số cụm k", K_MIN, K_MAX, k_tot, key="diag_k_slider")
            kq_k = kq_mc if k_thu == k_tot else chay_phan_cum_kmeans(returns_ev, k_thu)
            sil = kq_k["silhouette_theo_k"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "category", "data": [f"k = {int(x)}" for x in sil["k"].tolist()]},
                    "yAxis": {"type": "value", "min": 0.05},
                    "series": [
                        {
                            "name": "Silhouette",
                            "type": "line",
                            "smooth": True,
                            "symbolSize": 9,
                            "itemStyle": {"color": "#8B5CF6"},
                            "data": [round(float(x), 4) for x in sil["silhouette"].tolist()],
                        }
                    ],
                },
                height=220,
                alt="Đồ thị hệ số Silhouette theo số cụm k",
            )
            st.dataframe(kq_k["ho_so_cum"], hide_index=True, alt="Bảng hồ sơ cụm K-Means")


def render_giai_phap() -> None:
    bundle, _ = get_active_data()
    don, ca_mp, returns_ev, delivered_ev = (
        bundle["don"],
        bundle["ca_mp"],
        bundle["returns_ev"],
        bundle["delivered_ev"],
    )

    render_hero_banner(
        badge_text="● KẾ HOẠCH HÀNH ĐỘNG & MÔ PHỎNG LỢI NHUẬN",
        title_text="Giao đúng việc cho từng bộ phận & Tính trước số tiền giữ lại",
        subtitle_text="Kéo thanh trượt để ước tính ngay hiệu quả tài chính trước khi quyết định đầu tư đóng gói hoặc tung mã giảm giá.",
        so_don=len(don),
        so_ca=len(ca_mp),
        ty_le=len(ca_mp) / max(len(don), 1) * 100,
        tong_hoan=float(ca_mp["refund_amount_clean"].sum()),
        gradient="linear-gradient(135deg, #064E3B 0%, #059669 52%, #0EA5E9 100%)",
    )

    cong_cu = st.segmented_control(
        "Chọn công cụ",
        options=[
            "1. Phiếu giao việc theo bộ phận",
            "2. Tính tiền giữ lại khi sửa vận hành",
            "3. Tính lời / lỗ khi giảm giá khách trả trước (giảm COD)",
        ],
        default="2. Tính tiền giữ lại khi sửa vận hành" if st.session_state.get("sim_nganh") else "1. Phiếu giao việc theo bộ phận",
        key="sol_tool_mode",
    ) or "1. Phiếu giao việc theo bộ phận"

    if cong_cu.startswith("1"):
        gp_raw = chay_luat_giai_phap_51(returns_ev, delivered_ev, vung=None)
        with st.container(border=True):
            f1, f2 = st.columns(2)
            ds_bp = [TAT_CA_BO_PHAN] + sorted(gp_raw["bo_phan"].dropna().unique()) if not gp_raw.empty else [TAT_CA_BO_PHAN]
            ds_ng = [TAT_CA_NGANH] + sorted(returns_ev["category"].dropna().unique())
            chon_bp = f1.selectbox("Chọn bộ phận nhận việc", options=ds_bp, key="sol_dept")
            chon_ng = f2.selectbox("Lọc theo ngành hàng", options=ds_ng, key="sol_cat")

        gp = gp_raw.copy()
        if chon_bp != TAT_CA_BO_PHAN:
            gp = gp[gp["bo_phan"] == chon_bp]
        if chon_ng != TAT_CA_NGANH:
            gp = gp[gp["nganh_hang"] == chon_ng]

        gp_cp = gp[gp["loai"].isin(["Chính", "Phụ"])].copy()
        if not gp_cp.empty:
            with st.container(border=True):
                st.subheader("Xếp hạng các ngành cần can thiệp trước (theo tiền hoàn)")
                gp_rev = gp_cp.iloc[::-1]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": "24%", "right": "10%", "top": "8%", "bottom": "10%"},
                        "xAxis": {"type": "value", "name": "Triệu ₫"},
                        "yAxis": {"type": "category", "data": [str(x) for x in gp_rev["nganh_hang"].tolist()]},
                        "series": [
                            {
                                "name": "Tiền hoàn nhóm chính (triệu ₫)",
                                "type": "bar",
                                "barMaxWidth": 26,
                                "data": [
                                    {
                                        "value": round(float(r["tien_hoan_nhom_trieu"]), 1),
                                        "itemStyle": {
                                            "color": NHOM_COLORS.get(str(r["nhom"]), "#3B82F6"),
                                            "borderRadius": [0, 6, 6, 0],
                                        },
                                    }
                                    for _, r in gp_rev.iterrows()
                                ],
                                "label": {"show": True, "position": "right", "formatter": "{c} tr", "fontWeight": "bold"},
                            }
                        ],
                    },
                    height=max(220, len(gp_cp) * 40),
                    alt="Biểu đồ xếp hạng tiền hoàn cần xử lý theo từng ngành hàng",
                )

        BADGE_L = {
            "Chính": ":red-badge[:material/priority_high: Ưu tiên số 1]",
            "Phụ": ":orange-badge[:material/flag: Cần làm thêm]",
            "Theo luật COD": ":blue-badge[:material/payments: Giảm bom COD]",
        }
        g_cols = st.columns(2)
        for idx, (_, r) in enumerate(gp.iterrows()):
            with g_cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**#{int(r['uu_tien'])} · {r['nganh_hang']}** &nbsp; {BADGE_L.get(r['loai'], '')}")
                    st.markdown(f":material/arrow_forward: **Việc cần làm:** {r['giai_phap']}")
                    st.caption(
                        f":violet-badge[Bộ phận: {r['bo_phan']}] · "
                        f"Liên quan **{fmt_num(r['tien_hoan_nhom_trieu'], 1)} triệu ₫** · KPI: *{r['kpi']}*"
                    )

        with st.expander("Xem bảng hệ 4 luật giải pháp đầy đủ & Tải CSV (Phần 5.1)", icon=":material/table_view:"):
            st.dataframe(gp, hide_index=True, alt="Bảng tổng hợp các giải pháp tự động")
            st.download_button(
                "Tải bảng kế hoạch giải pháp (CSV)",
                data=gp.to_csv(index=False).encode("utf-8-sig"),
                file_name="ke_hoach_giai_phap_shop.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    elif cong_cu.startswith("2"):
        ds_v = ["Cả nước"] + sorted(ca_mp["region"].dropna().unique())
        ds_n = [TAT_CA_NGANH] + sorted(ca_mp["category"].dropna().unique())
        md_v = st.session_state.get("sim_vung") or "Cả nước"
        if md_v not in ds_v:
            md_v = "Cả nước"
        md_n = st.session_state.get("sim_nganh") or TAT_CA_NGANH
        if md_n not in ds_n:
            md_n = TAT_CA_NGANH

        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 1.3, 1.7])
            v_chon = c1.selectbox("Khu vực", ds_v, index=ds_v.index(md_v), key="sim1_vung")
            n_chon = c2.selectbox("Ngành hàng", ds_n, index=ds_n.index(md_n), key="sim1_nganh")
            e_pct = c3.slider(
                "Mục tiêu: Giảm được bao nhiêu % số đơn hoàn?",
                5,
                50,
                int(round(st.session_state.get("sim_e", 0.20) * 100)),
                5,
                key="sim1_e",
            )

        v_val = None if v_chon == "Cả nước" else v_chon
        n_val = None if n_chon == TAT_CA_NGANH else n_chon
        e_val = e_pct / 100.0
        st.session_state.sim_vung, st.session_state.sim_nganh, st.session_state.sim_e = v_val, n_val, e_val

        df_mp1 = pd.DataFrame([mo_phong_nhom(ca_mp, k, e_val, v_val, n_val) for k in THU_VIEN_GIAI_PHAP])
        df_mp1["Khâu"] = df_mp1["nhom"].map(lambda k: f"{k}. {THU_VIEN_GIAI_PHAP[k]['ten']}")
        df_mp1["Hành động"] = df_mp1["nhom"].map(lambda k: THU_VIEN_GIAI_PHAP[k]["giai_phap"])
        df_mp1["tk_tr"] = (df_mp1["tiet_kiem_vnd"] / 1e6).round(2)
        df_sorted = df_mp1.sort_values("tiet_kiem_vnd", ascending=False)
        khau_top = df_sorted.iloc[0]

        k1, k2, k3 = st.columns(3)
        with k1:
            with st.container(border=True, key="kpi_emerald"):
                st.metric(
                    "Tổng tiền shop giữ lại được",
                    f"+{fmt_trieu(float(df_mp1['tiet_kiem_vnd'].sum()))} ₫",
                    f"Khi giảm {e_pct}% đơn hoàn",
                    delta_color="normal",
                )
        with k2:
            with st.container(border=True, key="kpi_blue"):
                st.metric(
                    "Số đơn hoàn chặn được",
                    f"~{fmt_num(float(df_mp1['ca_tranh_duoc'].sum()), 1)} đơn",
                    f"Trên {fmt_int(int(df_mp1['so_ca'].sum()))} đơn hoàn hiện tại",
                    delta_color="off",
                )
        with k3:
            with st.container(border=True, key="kpi_amber"):
                st.metric(
                    "Khâu đem về nhiều tiền nhất",
                    str(khau_top["Khâu"]),
                    f"+{fmt_trieu(float(khau_top['tiet_kiem_vnd']))} ₫",
                    delta_color="normal",
                )

        cl, cr = st.columns(2)
        with cl:
            with st.container(border=True):
                st.subheader("Số tiền giữ lại ở từng khâu (triệu ₫)")
                df_rev = df_sorted.iloc[::-1]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": "34%", "right": "12%", "top": "8%", "bottom": "10%"},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category", "data": [str(x) for x in df_rev["Khâu"].tolist()]},
                        "series": [
                            {
                                "type": "bar",
                                "barMaxWidth": 28,
                                "data": [
                                    {
                                        "value": float(r["tk_tr"]),
                                        "itemStyle": {
                                            "color": NHOM_COLORS.get(str(r["nhom"]), "#10B981"),
                                            "borderRadius": [0, 6, 6, 0],
                                        },
                                    }
                                    for _, r in df_rev.iterrows()
                                ],
                                "label": {"show": True, "position": "right", "formatter": "+{c} tr", "fontWeight": "bold"},
                            }
                        ],
                    },
                    height=250,
                    alt="Biểu đồ tiền tiết kiệm ước tính theo 4 khâu vận hành",
                )
                st.caption(f":material/tips_and_updates: Nên ưu tiên: *{khau_top['Hành động']}*.")

        with cr:
            with st.container(border=True):
                st.subheader("Top 8 điểm nóng (Khu vực × Ngành) tiết kiệm nhất")
                nong = diem_nong_tiet_kiem(ca_mp, e_val).head(8).iloc[::-1]
                if not nong.empty:
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "grid": {"left": "42%", "right": "12%", "top": "6%", "bottom": "10%"},
                            "xAxis": {"type": "value"},
                            "yAxis": {
                                "type": "category",
                                "data": [f"{r['region']} · {r['category']}" for _, r in nong.iterrows()],
                            },
                            "series": [
                                {
                                    "type": "bar",
                                    "barMaxWidth": 22,
                                    "itemStyle": {"color": "#10B981", "borderRadius": [0, 6, 6, 0]},
                                    "label": {"show": True, "position": "right", "formatter": "+{c} tr", "fontWeight": "bold"},
                                    "data": [round(float(x) / 1e6, 2) for x in nong["tiet_kiem"].tolist()],
                                }
                            ],
                        },
                        height=250,
                        alt="Top 8 điểm nóng khu vực nhân ngành hàng tiết kiệm cao nhất",
                    )
                    st.caption("Chỉ xét tổ hợp có từ 10 đơn hoàn trở lên.")

        with st.expander("Xem bảng chi tiết mô phỏng tiết kiệm (Phần 5.2)", icon=":material/table_view:"):
            st.dataframe(df_mp1, hide_index=True, alt="Bảng kết quả mô phỏng tiết kiệm")

    else:
        ts = tham_so_cod(don, ca_mp)
        u_hv = (ts["p_cod"] - ts["p_tt"]) * ts["R_cod_vnd"] / max(ts["V_cod_vnd"], 1e-9)

        with st.container(border=True):
            s1, s2 = st.columns(2)
            s_pct = s1.slider(
                "Bao nhiêu % khách COD đồng ý chuyển sang trả trước?",
                5,
                50,
                int(round(st.session_state.get("sim_s", 0.20) * 100)),
                5,
                key="sim2_s",
            )
            u_pct = s2.slider(
                "Shop tặng mã giảm giá bao nhiêu % cho đơn trả trước?",
                0.5,
                10.0,
                float(round(st.session_state.get("sim_u", 0.025) * 100, 1)),
                0.5,
                key="sim2_u",
            )
            with st.expander("Tùy chọn nâng cao: Tính thêm khách cũ vốn đã trả trước cũng nhận mã giảm giá", icon=":material/tune:"):
                q_pct = st.slider(
                    "Tỷ lệ khách vốn trả trước cũng hưởng ưu đãi (%)",
                    0,
                    100,
                    int(round(st.session_state.get("sim_q", 0.0) * 100)),
                    10,
                    key="sim2_q",
                )

        s_val, u_val, q_val = s_pct / 100.0, u_pct / 100.0, q_pct / 100.0
        st.session_state.sim_s, st.session_state.sim_u, st.session_state.sim_q = s_val, u_val, q_val

        kq_cod = cod_thuc_te(don, ts, s_val, u_val, q_val)
        (ci_low, ci_high), xs_lai = khoang_tin_cay_bootstrap(don, s_val, u_val, q_val)
        loi_rong = kq_cod["loi_ich_thuc_vnd"]
        tong_cp = kq_cod["chi_phi_uu_dai_vnd"] + kq_cod["chi_phi_lan_vnd"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            with st.container(border=True, key="kpi_emerald" if loi_rong >= 0 else "kpi_rose"):
                st.metric(
                    "Lợi ích ròng của shop",
                    f"{'+' if loi_rong >= 0 else ''}{fmt_trieu(loi_rong)} ₫",
                    "CÓ LÃI – NÊN LÀM" if loi_rong > 0 else "BỊ LỖ – GIẢM ƯU ĐÃI",
                    delta_color="normal" if loi_rong >= 0 else "inverse",
                )
        with m2:
            with st.container(border=True, key="kpi_blue"):
                st.metric(
                    "Tiền hoàn giảm được",
                    f"+{fmt_trieu(kq_cod['tien_hoan_giam_vnd'])} ₫",
                    f"Chặn ~{fmt_num(kq_cod['ca_tranh_duoc'], 1)} đơn hoàn",
                    delta_color="normal",
                )
        with m3:
            with st.container(border=True, key="kpi_amber"):
                st.metric(
                    "Chi phí mã giảm giá",
                    f"-{fmt_trieu(tong_cp)} ₫",
                    f"Cho {fmt_int(kq_cod['don_chuyen'])} đơn chuyển đổi",
                    delta_color="off",
                )
        with m4:
            with st.container(border=True, key="kpi_rose"):
                st.metric(
                    "Ngưỡng giảm tối đa không lỗ",
                    fmt_pct(u_hv * 100, 1),
                    f"Xác suất có lãi: {fmt_pct(xs_lai * 100, 1)}",
                    delta_color="off",
                )

        with st.container(border=True):
            st.subheader("Bản đồ màu Lời (Xanh lá) / Lỗ (Đỏ) theo mức giảm giá – Đơn vị: triệu ₫")
            ds_s = [0.10, 0.20, 0.30, 0.40, 0.50]
            ds_u = [0.01, 0.02, 0.025, 0.03, 0.05, 0.08, 0.10]
            x_labels = [f"Giảm {uv * 100:.1f}%".replace(".0%", "%") for uv in ds_u]
            y_labels = [f"Chuyển {int(sv * 100)}%" for sv in ds_s]
            hm_data = []
            max_abs = 1.0
            for yi, sv in enumerate(ds_s):
                for xi, uv in enumerate(ds_u):
                    v_tr = round(float(cod_thuc_te(don, ts, sv, uv, q_val)["loi_ich_thuc_vnd"]) / 1e6, 1)
                    max_abs = max(max_abs, abs(v_tr))
                    hm_data.append([xi, yi, v_tr])

            st.echarts_chart(
                {
                    "tooltip": {"position": "top"},
                    "grid": {"left": "14%", "right": "10%", "top": "8%", "bottom": "16%"},
                    "xAxis": {"type": "category", "data": x_labels, "splitArea": {"show": True}},
                    "yAxis": {"type": "category", "data": y_labels, "splitArea": {"show": True}},
                    "visualMap": {
                        "min": -max_abs,
                        "max": max_abs,
                        "calculable": True,
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 0,
                        "inRange": {"color": ["#F43F5E", "#FFF1F2", "#ECFDF5", "#10B981"]},
                    },
                    "series": [
                        {
                            "name": "Lợi ích ròng (triệu ₫)",
                            "type": "heatmap",
                            "data": hm_data,
                            "label": {"show": True, "fontWeight": "bold"},
                        }
                    ],
                },
                height=320,
                alt="Bản đồ nhiệt lợi ích ròng triệu đồng khi chuyển đổi COD sang trả trước",
            )
            st.caption(
                ":material/tips_and_updates: **Mẹo thực chiến:** Ô màu **xanh lá** là vùng có lãi. Mức giảm **2% – 3%** vừa hấp dẫn khách trả trước vừa mang lại lợi nhuận an toàn nhất!"
            )

        with st.expander("Xem kiểm định Bootstrap 90% & Thông số kỹ thuật COD (Phần 5.3)", icon=":material/table_view:"):
            st.markdown(
                f"- **Khoảng tin cậy Bootstrap 90% (2.000 lần lấy mẫu):** từ **{fmt_trieu(ci_low)} ₫** đến **{fmt_trieu(ci_high)} ₫** "
                f"(xác suất có lãi **{fmt_pct(xs_lai * 100, 1)}**).  \n"
                f"- **Thông số nền:** `N_COD = {fmt_int(ts['N_cod'])}` · `p_COD = {fmt_pct(ts['p_cod'] * 100)}` · `p_TT = {fmt_pct(ts['p_tt'] * 100)}`."
            )


def render_advisor() -> None:
    bundle, _ = get_active_data()
    don, ca_mp, returns_ev = bundle["don"], bundle["ca_mp"], bundle["returns_ev"]

    render_hero_banner(
        badge_text="● TRỢ LÝ VẬN HÀNH THÔNG MINH · POWERED BY VERIFIED JSON",
        title_text="EcomAdvisor – Cố vấn Giữ Đơn & Tối ưu Lợi nhuận cho Shop",
        subtitle_text="Bấm chọn câu hỏi gợi ý 1-chạm hoặc nhắn bất kỳ ngành hàng, kênh bán hay mức giảm giá nào để được tư vấn tức thì.",
        so_don=len(don),
        so_ca=len(ca_mp),
        ty_le=len(ca_mp) / max(len(don), 1) * 100,
        tong_hoan=float(ca_mp["refund_amount_clean"].sum()),
        gradient="linear-gradient(135deg, #0F172A 0%, #4F46E5 50%, #7C3AED 100%)",
    )

    e_val = float(st.session_state.get("sim_e", 0.20))
    s_val = float(st.session_state.get("sim_s", 0.20))
    u_val = float(st.session_state.get("sim_u", 0.025))
    q_val = float(st.session_state.get("sim_q", 0.0))

    payload_chuan, schema_ok, schema_msg = build_validated_json_payload(
        don, ca_mp, returns_ev, e_val=e_val, s_val=s_val, u_val=u_val
    )
    phieu_md = tao_phieu_ke_hoach_md(payload_chuan, ca_mp)

    GOI_Y = {
        ":red[:material/trending_down:] Shop đang mất tiền hoàn nhiều nhất ở đâu?": (
            "Shop đang mất tiền hoàn nhiều nhất ở đâu và nên làm gì trước?"
        ),
        ":orange[:material/storefront:] Ngành Thời trang Nam & Nữ sửa gì?": (
            "Ngành Thời trang Nam và Thời trang Nữ bị hoàn bao nhiêu và cần sửa gì?"
        ),
        ":violet[:material/inventory_2:] Đơn Điện tử bị lỗi/vỡ xử lý sao?": (
            "Ngành Điện tử & Phụ kiện bị hoàn vì lý do gì và cách khắc phục?"
        ),
        ":green[:material/payments:] Giảm 2,5% cho khách bỏ COD có lời không?": (
            "Giảm giá 2,5% để khách chuyển từ COD sang trả trước có lời không?"
        ),
        ":blue[:material/local_shipping:] Kênh bán & tỉnh nào hoàn cao nhất?": (
            "Kênh bán hàng và tỉnh thành nào đang có tỷ lệ hoàn cao nhất?"
        ),
        ":gray[:material/hub:] Chân dung nhóm đơn rủi ro nhất?": (
            "Phân tích các cụm nhóm đơn hoàn rủi ro cao nhất của shop"
        ),
    }

    bar_l, bar_r = st.columns([3.2, 1.3], vertical_alignment="center")
    with bar_l:
        chon_goi_y = st.pills(
            "Chủ đề hỏi nhanh (1-chạm):",
            options=list(GOI_Y.keys()),
            default=None,
            key=f"adv_pills_{len(st.session_state.advisor_messages)}",
        )
    with bar_r:
        with st.container(horizontal=True):
            st.download_button(
                "Tải Phiếu Kế Hoạch",
                data=phieu_md.encode("utf-8"),
                file_name="Phieu_Ke_Hoach_Giam_Hoan_Shop.md",
                mime="text/markdown",
                icon=":material/assignment_turned_in:",
                type="primary",
                width="stretch",
            )
            if st.session_state.advisor_messages:
                if st.button("Xóa chat", icon=":material/restart_alt:"):
                    st.session_state.advisor_messages = []
                    st.rerun()

    if not st.session_state.advisor_messages:
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.markdown(
                "Xin chào Chủ Shop! Mình là **EcomAdvisor**.  \n"
                "Mình đã đọc xong toàn bộ **1.600 đơn giao** và **409 đơn hoàn** của shop. "
                "Bạn hãy bấm một thẻ câu hỏi màu phía trên hoặc gõ trực tiếp câu hỏi bên dưới nhé "
                "*(VD: “Mỹ phẩm bị hoàn vì sao?”, “Giảm 4% cho đơn COD có lỗ không?”)*!"
            )

    for msg in st.session_state.advisor_messages:
        av = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/storefront:"
        with st.chat_message(msg["role"], avatar=av):
            if msg.get("trace"):
                with st.expander(msg["trace"], type="compact"):
                    st.caption("Trích xuất chính xác từ gói JSON đã kiểm định Schema, không suy diễn sai số liệu.")
            st.markdown(msg["content"])

    typed_q = st.chat_input("Nhắn cho EcomAdvisor (VD: Thời trang Nam sửa gì? Giảm 3% đơn COD có lời không?)...")
    active_q = typed_q or (GOI_Y[chon_goi_y] if chon_goi_y else None)

    if active_q:
        st.session_state.advisor_messages.append({"role": "user", "content": active_q})
        with st.chat_message("user", avatar=":material/storefront:"):
            st.markdown(active_q)

        ans_md, trace_lbl = advisor_tra_loi(
            active_q, payload_chuan, don, ca_mp, e_val=e_val, s_val=s_val, u_val=u_val, q_val=q_val
        )
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.expander(trace_lbl, type="compact"):
                st.caption("Trích xuất chính xác từ gói JSON đã kiểm định Schema, không suy diễn sai số liệu.")
            st.markdown(ans_md)

        st.session_state.advisor_messages.append({"role": "assistant", "content": ans_md, "trace": trace_lbl})
        if chon_goi_y and not typed_q:
            st.rerun()

    st.space("small")
    with st.expander("Dành cho Kỹ thuật & Kiểm định hệ thống: Gói dữ liệu JSON chuẩn Schema (Phần 5.4)", icon=":material/code:"):
        ts = tham_so_cod(don, ca_mp)
        kq_live = cod_thuc_te(don, ts, s_val, u_val, q_val)
        (ci_l, ci_h), xs_l = khoang_tin_cay_bootstrap(don, s_val, u_val, q_val)
        nong_df = diem_nong_tiet_kiem(ca_mp, e_val)

        payload_ai = dict(payload_chuan)
        payload_ai["kich_ban_dang_chon"] = {
            "pham_vi_vung": st.session_state.get("sim_vung"),
            "nganh": st.session_state.get("sim_nganh"),
            "e": e_val,
            "s": s_val,
            "u": u_val,
            "q": q_val,
            "cod_thuc_te": kq_live,
            "khoang_bootstrap_90_vnd": [round(ci_l), round(ci_h)],
            "xac_suat_co_lai": round(xs_l, 4),
        }
        payload_ai["diem_nong"] = nong_df[
            ["region", "category", "nhom", "so_ca", "tien_hoan", "tiet_kiem", "giai_phap"]
        ].to_dict("records")

        if schema_ok:
            st.badge(f"Kiểm định JSON Schema: {schema_msg}", icon=":material/verified:", color="green")
        else:
            st.error(f"Lỗi Schema: {schema_msg}", title="Schema chưa khớp")

        j1, j2, j3 = st.columns(3)
        j1.download_button(
            "Tải ecominsight_ket_qua.json",
            data=json.dumps(payload_chuan, ensure_ascii=False, indent=2, allow_nan=False),
            file_name="ecominsight_ket_qua.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )
        j2.download_button(
            "Tải ecominsight_ai.json",
            data=json.dumps(payload_ai, ensure_ascii=False, indent=2, allow_nan=False),
            file_name="ecominsight_ai.json",
            mime="application/json",
            icon=":material/smart_toy:",
            width="stretch",
        )
        j3.download_button(
            "Tải ecominsight_schema.json",
            data=json.dumps(SCHEMA_JSON, ensure_ascii=False, indent=2),
            file_name="ecominsight_schema.json",
            mime="application/json",
            icon=":material/code:",
            width="stretch",
        )


# ============================================================================
# 7. ĐIỀU HƯỚNG NGANG 4 TRANG & QUẢN LÝ PHIÊN LÀM VIỆC
# ============================================================================
if "uploaded_don_bytes" not in st.session_state:
    st.session_state.uploaded_don_bytes = None
if "uploaded_tra_bytes" not in st.session_state:
    st.session_state.uploaded_tra_bytes = None
if "advisor_messages" not in st.session_state:
    st.session_state.advisor_messages = []

inject_modern_styles()

PAGE_HOME = st.Page(
    render_trang_chu,
    title="Trang chủ",
    icon=":material/home:",
    url_path="trang-chu",
    default=True,
    help="Tổng quan sức khỏe đơn hàng, biểu đồ đa sắc và 3 việc cần làm ngay.",
)
PAGE_DIAG = st.Page(
    render_chan_doan,
    title="Chẩn đoán hoàn hàng",
    icon=":material/query_stats:",
    url_path="chan-doan",
    help="Tìm ngành/kênh bị hoàn cao và nhận gợi ý cải thiện ngay tại chỗ.",
)
PAGE_SOL = st.Page(
    render_giai_phap,
    title="Giải pháp & Tính tiết kiệm",
    icon=":material/savings:",
    url_path="giai-phap-tiet-kiem",
    help="Giao việc theo bộ phận và kéo thanh trượt tính tiền tiết kiệm, lời/lỗ ưu đãi COD.",
)
PAGE_ADV = st.Page(
    render_advisor,
    title="EcomAdvisor",
    icon=":material/smart_toy:",
    url_path="ecom-advisor",
    help="Trợ lý tư vấn vận hành thông minh giải đáp số liệu và xuất phiếu giao việc.",
)

current_page = st.navigation([PAGE_HOME, PAGE_DIAG, PAGE_SOL, PAGE_ADV], position="top")

try:
    bundle_check, is_custom_data = get_active_data()
except Exception as exc:
    st.error(f"Không thể đọc tệp CSV: {exc}", title="Lỗi dữ liệu đầu vào")
    if st.button("Khôi phục dữ liệu chuẩn của shop", icon=":material/restart_alt:", type="primary"):
        st.session_state.uploaded_don_bytes = None
        st.session_state.uploaded_tra_bytes = None
        st.rerun()
    st.stop()

# Thanh công cụ siêu gọn góc trên cho phép đổi CSV bất kỳ lúc nào mà không chiếm diện tích
tb_l, tb_r = st.columns([4.2, 1.1], vertical_alignment="center")
with tb_l:
    st.markdown(
        ":blue-badge[:material/storefront: EcomInsight Seller Center] "
        ":green-badge[:material/verified: Dữ liệu đã kiểm định] "
        ":violet-badge[:material/smart_toy: EcomAdvisor Ready]"
    )
with tb_r:
    with st.popover(
        "Đổi dữ liệu CSV" if not is_custom_data else "Đang dùng CSV riêng",
        icon=":material/upload_file:" if not is_custom_data else ":material/check_circle:",
        width="stretch",
    ):
        st.markdown("**Tải dữ liệu đơn hàng của shop lên**")
        st.caption("Hỗ trợ 2 tệp CSV cùng cấu trúc để phân tích riêng:")
        f_don = st.file_uploader("1. orders_delivered_clean.csv", type="csv", key="up_don")
        f_tra = st.file_uploader("2. returns_clean.csv", type="csv", key="up_tra")
        if f_don is not None and f_tra is not None:
            if st.button("Áp dụng dữ liệu này", type="primary", icon=":material/check_circle:", width="stretch"):
                st.session_state.uploaded_don_bytes = f_don.getvalue()
                st.session_state.uploaded_tra_bytes = f_tra.getvalue()
                st.session_state.advisor_messages = []
                st.rerun()
        if is_custom_data:
            if st.button("Về dữ liệu mặc định", icon=":material/restart_alt:", width="stretch"):
                st.session_state.uploaded_don_bytes = None
                st.session_state.uploaded_tra_bytes = None
                st.session_state.advisor_messages = []
                st.rerun()

current_page.run()
