import numpy as np
import pandas as pd

def chay_lam_sach_va_phan_tich():
    print("=== BƯỚC 1: ĐỌC 7 BẢNG DỮ LIỆU GỐC ===")
    orders = pd.read_csv("orders.csv", encoding="utf-8-sig")
    order_items = pd.read_csv("order_items.csv", encoding="utf-8-sig")
    products = pd.read_csv("products.csv", encoding="utf-8-sig")
    geography = pd.read_csv("geography.csv", encoding="utf-8-sig")
    customers = pd.read_csv("customers.csv", encoding="utf-8-sig")
    shipments = pd.read_csv("shipments.csv", encoding="utf-8-sig")
    returns_raw = pd.read_csv("returns.csv", encoding="utf-8-sig")

    # Làm sạch bảng returns
    ret = returns_raw.copy()
    ret["return_date_dt"] = pd.to_datetime(ret["return_date"], errors="coerce")
    ret_clean = (
        ret.sort_values(["order_id", "return_date_dt", "return_id"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .copy()
    )

    items_sum = order_items.groupby(["order_id", "product_id"], as_index=False).agg(
        quantity=("quantity", "sum"),
        unit_price=("unit_price", "mean"),
        discount_amount=("discount_amount", "sum"),
    )
    ret_clean = ret_clean.merge(items_sum, on=["order_id", "product_id"], how="left")

    missing_qty = ret_clean["quantity"].isna()
    if missing_qty.any():
        items_by_order = order_items.groupby("order_id", as_index=False).agg(
            quantity_ord=("quantity", "sum"),
            unit_price_ord=("unit_price", "mean"),
            discount_ord=("discount_amount", "sum"),
        )
        ret_clean = ret_clean.merge(items_by_order, on="order_id", how="left")
        ret_clean["quantity"] = ret_clean["quantity"].fillna(ret_clean["quantity_ord"])
        ret_clean["unit_price"] = ret_clean["unit_price"].fillna(ret_clean["unit_price_ord"])
        ret_clean["discount_amount"] = ret_clean["discount_amount"].fillna(ret_clean["discount_ord"])

    ret_clean["return_qty_clean"] = np.minimum(
        ret_clean["return_quantity"].fillna(0), ret_clean["quantity"].fillna(0)
    )
    net_line_value = (
        ret_clean["quantity"].fillna(0) * ret_clean["unit_price"].fillna(0)
        - ret_clean["discount_amount"].fillna(0)
    ).clip(lower=0)
    unit_net_price = np.where(
        ret_clean["quantity"].fillna(0) > 0,
        net_line_value / ret_clean["quantity"].replace(0, np.nan),
        0,
    )
    ret_clean["refund_amount_clean"] = ret_clean["return_qty_clean"] * unit_net_price

    # Ghép 7 bảng và lọc đơn đã giao
    df_merged = (
        orders.merge(order_items.drop_duplicates("order_id"), on="order_id", how="left")
        .merge(products.drop_duplicates("product_id"), on="product_id", how="left")
        .merge(customers.drop_duplicates("customer_id"), on="customer_id", how="left", suffixes=("", "_cust"))
        .merge(geography.drop_duplicates("zip"), on="zip", how="left", suffixes=("", "_geo"))
        .merge(shipments.drop_duplicates("order_id"), on="order_id", how="left")
        .merge(
            ret_clean[["order_id", "return_reason", "return_qty_clean", "refund_amount_clean"]],
            on="order_id",
            how="left",
        )
    )

    df_delivered = df_merged[
        df_merged["delivery_date"].notna()
        | df_merged["order_status"].isin(["delivered", "returned"])
    ].copy()

    returned_order_ids = set(ret_clean["order_id"])
    df_delivered["is_returned"] = df_delivered["order_id"].isin(returned_order_ids).astype(int)
    df_delivered.loc[df_delivered["is_returned"] == 1, "order_status"] = "returned"

    # Phân tích 4.1
    def phan_tich_yeu_to(df, col, min_don=30):
        tong = df.groupby(col, dropna=False).size().rename("so_don_giao")
        tra = df[df["is_returned"] == 1].groupby(col, dropna=False).size().rename("so_don_tra")
        out = pd.concat([tong, tra], axis=1).fillna(0)
        out["so_don_tra"] = out["so_don_tra"].astype(int)
        out = out[out["so_don_giao"] >= min_don].copy()
        out["ty_le_tra_%"] = (out["so_don_tra"] / out["so_don_giao"] * 100).round(1)
        return out.sort_values("ty_le_tra_%", ascending=False)

    bang_thanh_toan = phan_tich_yeu_to(df_delivered, "payment_method", 30)
    bang_nganh_hang = phan_tich_yeu_to(df_delivered, "category", 30)
    bang_kenh_ban = phan_tich_yeu_to(df_delivered, "order_source", 30)
    bang_vung_mien = phan_tich_yeu_to(df_delivered, "region", 30)
    bang_tinh = phan_tich_yeu_to(df_delivered, "city_geo", 30)

    # Phân tích 4.2
    map_nhom = {
        "Không vừa kích cỡ (size)": "A. Sai lệch kỳ vọng",
        "Sản phẩm không giống mô tả": "A. Sai lệch kỳ vọng",
        "Giao sai mẫu mã hoặc màu sắc": "B. Lỗi đóng gói & kho",
        "Thiếu phụ kiện hoặc quà tặng kèm": "B. Lỗi đóng gói & kho",
        "Hư hỏng, móp méo trong quá trình vận chuyển": "C. Chất lượng & vận chuyển",
        "Sản phẩm bị lỗi kỹ thuật từ nhà sản xuất": "C. Chất lượng & vận chuyển",
        "Đổi ý không còn nhu cầu sử dụng": "D. Hành vi người mua",
    }
    map_bo_phan = {
        "A. Sai lệch kỳ vọng": "Nội dung sản phẩm",
        "B. Lỗi đóng gói & kho": "Kho",
        "C. Chất lượng & vận chuyển": "QC, đóng gói, vận chuyển",
        "D. Hành vi người mua": "Chính sách thanh toán",
    }

    df_42 = ret_clean.copy()
    df_42["nhom_nguyen_nhan"] = df_42["return_reason"].map(map_nhom)
    df_42["bo_phan_phu_trach"] = df_42["nhom_nguyen_nhan"].map(map_bo_phan)

    tong_ca_42 = len(df_42)
    tong_tien_trieu = df_42["refund_amount_clean"].sum() / 1e6
    bang_4_nhom = df_42.groupby(["nhom_nguyen_nhan", "bo_phan_phu_trach"], as_index=False).agg(
        so_ca=("return_reason", "count"),
        tien_hoan_raw=("refund_amount_clean", lambda s: s.sum() / 1e6),
    )
    bang_4_nhom["ty_trong_ca_%"] = (bang_4_nhom["so_ca"] / tong_ca_42 * 100).round(1)
    bang_4_nhom["ty_trong_tien_%"] = (bang_4_nhom["tien_hoan_raw"] / tong_tien_trieu * 100).round(1)
    bang_4_nhom["tien_hoan_trieu"] = bang_4_nhom["tien_hoan_raw"].round(1)
    bang_4_nhom = bang_4_nhom[
        ["nhom_nguyen_nhan", "bo_phan_phu_trach", "so_ca", "tien_hoan_trieu", "ty_trong_ca_%", "ty_trong_tien_%"]
    ].sort_values("ty_trong_tien_%", ascending=False)

    df_42_cat = df_42.merge(df_delivered[["order_id", "category"]].drop_duplicates("order_id"), on="order_id", how="left")
    co_cau_nganh_hang = (pd.crosstab(index=df_42_cat["category"], columns=df_42_cat["nhom_nguyen_nhan"], normalize="index") * 100).round(1)

    # Lưu toàn bộ dữ liệu sạch và kết quả 4.1 - 4.2 ngay tại thư mục hiện tại
    df_delivered.to_csv("orders_delivered_clean.csv", index=False, encoding="utf-8-sig")
    ret_clean.to_csv("returns_clean.csv", index=False, encoding="utf-8-sig")
    bang_thanh_toan.to_csv("kq_4_1_thanh_toan.csv", encoding="utf-8-sig")
    bang_nganh_hang.to_csv("kq_4_1_nganh_hang.csv", encoding="utf-8-sig")
    bang_kenh_ban.to_csv("kq_4_1_kenh_ban.csv", encoding="utf-8-sig")
    bang_vung_mien.to_csv("kq_4_1_vung_mien.csv", encoding="utf-8-sig")
    bang_tinh.to_csv("kq_4_1_tinh_thanh.csv", encoding="utf-8-sig")
    bang_4_nhom.to_csv("kq_4_2_4_nhom_nguyen_nhan.csv", index=False, encoding="utf-8-sig")
    co_cau_nganh_hang.to_csv("kq_4_2_co_cau_nganh_hang.csv", encoding="utf-8-sig")

    print(f"-> Hoàn tất Bước 1: {len(df_delivered)} đơn giao | {len(ret_clean)} ca trả | {tong_tien_trieu:.1f} triệu VNĐ.")

if __name__ == "__main__":
    chay_lam_sach_va_phan_tich()