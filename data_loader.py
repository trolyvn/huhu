"""Bộ nạp dữ liệu dùng chung (có cache) và hàm định dạng số tiếng Việt cho 7 trang EcomInsight."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

import ecominsight_phan_cum_luat as ev
import lam_sach_phan_tich as clean_mod
import mo_phong as mp

ROOT_DIR = Path(__file__).resolve().parent

MAP_LY_DO_NHOM_DAY_DU = {
    "Không vừa kích cỡ (size)": "A. Sai lệch kỳ vọng",
    "Sản phẩm không giống mô tả": "A. Sai lệch kỳ vọng",
    "Giao sai mẫu mã hoặc màu sắc": "B. Lỗi đóng gói & kho",
    "Thiếu phụ kiện hoặc quà tặng kèm": "B. Lỗi đóng gói & kho",
    "Hư hỏng, móp méo trong quá trình vận chuyển": "C. Chất lượng & vận chuyển",
    "Sản phẩm bị lỗi kỹ thuật từ nhà sản xuất": "C. Chất lượng & vận chuyển",
    "Đổi ý không còn nhu cầu sử dụng": "D. Hành vi người mua",
}

MAP_BO_PHAN = {
    "A. Sai lệch kỳ vọng": "Nội dung sản phẩm",
    "B. Lỗi đóng gói & kho": "Kho",
    "C. Chất lượng & vận chuyển": "QC, đóng gói, vận chuyển",
    "D. Hành vi người mua": "Chính sách thanh toán",
}

RAW_TABLES = [
    ("orders.csv", "Đơn đặt hàng gốc", "order_id, order_date, customer_id, order_status, payment_method, order_source"),
    ("order_items.csv", "Chi tiết dòng sản phẩm", "order_id, product_id, quantity, unit_price, discount_amount"),
    ("products.csv", "Danh mục sản phẩm", "product_id, product_name, category, segment, size, color, price, cogs"),
    ("customers.csv", "Hồ sơ khách hàng", "customer_id, zip, city, gender, age_group, acquisition_channel"),
    ("geography.csv", "Địa lý & vùng miền", "zip, city, region, district"),
    ("shipments.csv", "Vận chuyển & giao nhận", "order_id, ship_date, delivery_date, shipping_fee"),
    ("returns.csv", "Bản ghi trả hàng thô", "return_id, order_id, product_id, return_date, return_reason, return_quantity, refund_amount"),
]


def fmt_int(x: int | float) -> str:
    """Định dạng số nguyên kiểu Việt Nam (dấu chấm phân cách hàng nghìn)."""
    return f"{int(round(x)):,}".replace(",", ".")


def fmt_num(x: float, nd: int = 1) -> str:
    """Định dạng số thực kiểu Việt Nam (dấu phẩy thập phân)."""
    return ev.vn(float(x), nd)


def fmt_trieu(vnd: float, nd: int = 1) -> str:
    """Đổi VNĐ sang đơn vị triệu VNĐ định dạng tiếng Việt."""
    return f"{fmt_num(vnd / 1e6, nd)} triệu"


def fmt_pct(pct: float, nd: int = 1) -> str:
    """Định dạng phần trăm kiểu Việt Nam."""
    return f"{fmt_num(pct, nd)}%"


def _build_derived_frames(don: pd.DataFrame, tra: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chuẩn bị đồng bộ các bảng dữ liệu đầu vào cho mọi mô-đun phân tích, phân cụm và mô phỏng."""
    don = don.copy()
    tra = tra.copy()

    if don["order_id"].duplicated().any() or tra["order_id"].duplicated().any():
        raise ValueError("order_id bị trùng trong dữ liệu sạch. Vui lòng kiểm tra lại tệp đầu vào.")

    don["gia_tri_don"] = (
        don["quantity"].fillna(0) * don["unit_price"].fillna(0) - don["discount_amount"].fillna(0)
    ).clip(lower=0)
    don["is_returned"] = don["is_returned"].astype(int)

    if "order_date" in don.columns:
        dt = pd.to_datetime(don["order_date"], errors="coerce")
        don["thang_dat"] = dt.dt.to_period("M").astype(str)

    # Bảng cho mô-đun phân cụm & luật giải pháp (Phần 4.3 & 5.1)
    ret_date_col = "return_date_dt" if "return_date_dt" in tra.columns else "return_date"
    ca_ev = tra[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean", ret_date_col]].merge(
        don[["order_id", "category", "order_source", "region", "payment_method", "delivery_date"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    ca_ev["days_to_return"] = (
        pd.to_datetime(ca_ev[ret_date_col], errors="coerce")
        - pd.to_datetime(ca_ev["delivery_date"], errors="coerce")
    ).dt.days.astype(float)
    ca_ev = ca_ev.rename(
        columns={"return_qty_clean": "return_quantity", "refund_amount_clean": "refund_amount"}
    ).drop(columns=[ret_date_col, "delivery_date"])
    ca_ev = ev.chuan_bi_returns(ca_ev)
    delivered_ev = don[["order_id", "category", "region", "payment_method"]].copy()

    # Bảng cho mô-đun mô phỏng tài chính (Phần 5.2 - 5.4)
    ca_mp = tra[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean"]].merge(
        don[["order_id", "region", "city_geo", "category", "order_source", "payment_method"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    ca_mp["nhom"] = ca_mp["return_reason"].map(mp.NHOM_THEO_LY_DO)
    if ca_mp["nhom"].isna().any():
        key = ca_mp["return_reason"].astype(str).str.strip().str.lower()
        ca_mp["nhom"] = ca_mp["nhom"].fillna(key.map(ev.REASON_TO_GROUP))
    ca_mp["nhom_day_du"] = ca_mp["nhom"].map(lambda k: f"{k}. {ev.NHOM_TEN[k]}")
    ca_mp["bo_phan"] = ca_mp["nhom_day_du"].map(MAP_BO_PHAN)

    return {
        "don": don,
        "tra": tra,
        "returns_ev": ca_ev,
        "delivered_ev": delivered_ev,
        "ca_mp": ca_mp,
    }


@st.cache_data(show_spinner="Đang nạp bộ dữ liệu EcomInsight...")
def load_default_dataset() -> dict[str, pd.DataFrame]:
    """Đọc dữ liệu sạch mặc định; tự động chạy bước làm sạch từ 7 bảng gốc nếu chưa có tệp sạch."""
    don_path = ROOT_DIR / "orders_delivered_clean.csv"
    tra_path = ROOT_DIR / "returns_clean.csv"
    if not (don_path.exists() and tra_path.exists()):
        import os

        cwd = Path.cwd()
        try:
            os.chdir(ROOT_DIR)
            clean_mod.chay_lam_sach_va_phan_tich()
        finally:
            os.chdir(cwd)

    don = pd.read_csv(don_path, encoding="utf-8-sig")
    tra = pd.read_csv(tra_path, encoding="utf-8-sig")
    return _build_derived_frames(don, tra)


@st.cache_data(show_spinner="Đang xử lý tệp CSV tải lên...")
def load_uploaded_dataset(don_bytes: bytes, tra_bytes: bytes) -> dict[str, pd.DataFrame]:
    """Đọc bộ dữ liệu sạch do người dùng tải lên từ thanh bên."""
    don = pd.read_csv(io.BytesIO(don_bytes), encoding="utf-8-sig")
    tra = pd.read_csv(io.BytesIO(tra_bytes), encoding="utf-8-sig")
    return _build_derived_frames(don, tra)


def get_active_data() -> tuple[dict[str, pd.DataFrame], bool]:
    """Lấy bộ dữ liệu đang kích hoạt trong phiên làm việc (mặc định hoặc tệp tải lên)."""
    custom_don = st.session_state.get("uploaded_don_bytes")
    custom_tra = st.session_state.get("uploaded_tra_bytes")
    if custom_don is not None and custom_tra is not None:
        return load_uploaded_dataset(custom_don, custom_tra), True
    return load_default_dataset(), False


@st.cache_data(show_spinner=False)
def get_raw_tables_info() -> pd.DataFrame:
    """Thống kê số dòng và mô tả của 7 bảng dữ liệu gốc."""
    rows = []
    for fname, mo_ta, cot_chinh in RAW_TABLES:
        fpath = ROOT_DIR / fname
        if fpath.exists():
            df_raw = pd.read_csv(fpath, encoding="utf-8-sig")
            so_dong = len(df_raw)
            so_cot = len(df_raw.columns)
        else:
            so_dong, so_cot = 0, 0
        rows.append(
            {
                "Tên tệp": fname,
                "Vai trò": mo_ta,
                "Số dòng": so_dong,
                "Số cột": so_cot,
                "Các trường chính": cot_chinh,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def read_raw_table_preview(fname: str, n: int = 50) -> pd.DataFrame:
    """Đọc trước n dòng đầu của một bảng dữ liệu gốc."""
    fpath = ROOT_DIR / fname
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_csv(fpath, encoding="utf-8-sig", nrows=n)


def phan_tich_ty_le_tra(df_don: pd.DataFrame, col: str, min_don: int = 30) -> pd.DataFrame:
    """Tính số đơn giao, số đơn trả và tỷ lệ trả (%) theo một chiều phân tích (lọc ngưỡng tối thiểu)."""
    tong = df_don.groupby(col, dropna=False).size().rename("so_don_giao")
    tra = df_don[df_don["is_returned"] == 1].groupby(col, dropna=False).size().rename("so_don_tra")
    out = pd.concat([tong, tra], axis=1).fillna(0)
    out["so_don_tra"] = out["so_don_tra"].astype(int)
    out = out[out["so_don_giao"] >= min_don].copy()
    out["ty_le_tra_pct"] = (out["so_don_tra"] / out["so_don_giao"] * 100).round(1)
    out = out.reset_index().rename(columns={col: "nhom_phan_tich"})
    return out.sort_values(["ty_le_tra_pct", "so_don_tra"], ascending=False).reset_index(drop=True)
