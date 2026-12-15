"""EcomInsight - Phan 5.2, 5.3, 5.4: mo phong "Neu... thi..." va dong goi JSON.

Chay:  pip install pandas jsonschema
       python mo_phong.py
Cac ham mo_phong_nhom() va mo_phong_cod() co the import thang vao Streamlit.
"""
import json
from pathlib import Path

import pandas as pd
from jsonschema import validate

BASE = Path(__file__).resolve().parent

NHOM_THEO_LY_DO = {
    "Không vừa kích cỡ (size)": "A",
    "Sản phẩm không giống mô tả": "A",
    "Giao sai mẫu mã hoặc màu sắc": "B",
    "Thiếu phụ kiện hoặc quà tặng kèm": "B",
    "Hư hỏng, móp méo trong quá trình vận chuyển": "C",
    "Sản phẩm bị lỗi kỹ thuật từ nhà sản xuất": "C",
    "Đổi ý không còn nhu cầu sử dụng": "D",
}

# Thu vien giai phap (Bang 5.1 thuyet minh)
THU_VIEN = {
    "A": ("Sai lệch kỳ vọng", "Nội dung sản phẩm",
          "Bảng size theo số đo; ảnh thật, video cận chất liệu; gợi ý size khi đặt",
          "Tỷ lệ trả do sai size, khác mô tả"),
    "B": ("Lỗi đóng gói & kho", "Kho",
          "Quét mã vạch đối chiếu SKU; quay video đóng gói",
          "Tỷ lệ giao sai mẫu, thiếu phụ kiện"),
    "C": ("Chất lượng & vận chuyển", "QC, vận chuyển",
          "Siết QC đầu vào; bọc chống sốc 2 lớp; kiểm tra hàng trên 2 triệu trước khi giao",
          "Tỷ lệ lỗi, hư hỏng"),
    "D": ("Hành vi người mua", "Chính sách bán hàng",
          "Gọi xác nhận đơn COD; ưu đãi 2-3% khi trả trước",
          "Tỷ lệ đơn trả trước"),
}

MUC_HIEU_QUA = (0.10, 0.20, 0.30)          # e
TY_LE_CHUYEN = (0.10, 0.20, 0.30)          # s
MUC_UU_DAI = (0.02, 0.025, 0.03, 0.05, 0.08, 0.10)  # u, % gia tri don
NGUONG_DON = 30      # toi thieu so don de ket luan ty le tra
NGUONG_CA = 10       # toi thieu so ca tra de sinh giai phap


def doc_du_lieu(base: Path = BASE):
    """Doc 2 bang sach, tra ve (don da giao, ca tra kem thuoc tinh don)."""
    don = pd.read_csv(base / "orders_delivered_clean.csv", encoding="utf-8-sig")
    tra = pd.read_csv(base / "returns_clean.csv", encoding="utf-8-sig")

    if don["order_id"].duplicated().any() or tra["order_id"].duplicated().any():
        raise ValueError("order_id bi trung trong du lieu sach")

    don["gia_tri_don"] = don["quantity"] * don["unit_price"] - don["discount_amount"]
    ca = tra[["order_id", "return_reason", "refund_amount_clean"]].merge(
        don[["order_id", "region", "city_geo", "category", "payment_method"]],
        on="order_id", how="left", validate="one_to_one")
    ca["nhom"] = ca["return_reason"].map(NHOM_THEO_LY_DO)
    if ca[["nhom", "region", "category"]].isna().any().any():
        raise ValueError("Co ca tra khong khop don giao hoac ly do chua duoc anh xa")
    return don, ca


def loc(df, vung=None, nganh=None, tinh=None):
    for cot, gia_tri in (("region", vung), ("category", nganh), ("city_geo", tinh)):
        if gia_tri is not None:
            df = df[df[cot] == gia_tri]
    return df


# ---------- 5.2 ----------
def mo_phong_nhom(ca, nhom, e, vung=None, nganh=None, tinh=None):
    """TK = R(pham vi, nhom) x e."""
    if nhom not in THU_VIEN:
        raise ValueError("nhom phai la A, B, C hoac D")
    if not 0 <= e <= 1:
        raise ValueError("e phai nam trong [0, 1]")
    pv = loc(ca, vung, nganh, tinh)
    pv = pv[pv["nhom"] == nhom]
    R = float(pv["refund_amount_clean"].sum())
    return {"nhom": nhom, "vung": vung, "nganh": nganh, "tinh": tinh, "e": e,
            "so_ca": int(len(pv)), "R_vnd": round(R), "tiet_kiem_vnd": round(R * e),
            "ca_tranh_duoc": round(len(pv) * e, 1),
            "canh_bao_mau_nho": bool(len(pv) < NGUONG_CA)}


def bang_5_2(ca):
    vung = sorted(ca["region"].unique())
    nganh = sorted(ca["category"].unique())
    pham_vi = ([(None, None)] + [(v, None) for v in vung]
               + [(None, n) for n in nganh]
               + [(v, n) for v in vung for n in nganh])
    return pd.DataFrame([mo_phong_nhom(ca, g, e, v, n)
                         for v, n in pham_vi for g in THU_VIEN for e in MUC_HIEU_QUA])


# ---------- 5.3 ----------
def tham_so_cod(don, ca, vung=None, nganh=None):
    d, c = loc(don, vung, nganh), loc(ca, vung, nganh)
    cod, tt = d[d["payment_method"] == "COD"], d[d["payment_method"] != "COD"]
    c_cod = c[c["payment_method"] == "COD"]
    if len(cod) < NGUONG_DON or len(tt) < NGUONG_DON:
        raise ValueError("Pham vi co duoi 30 don COD hoac tra truoc")
    return {"N_cod": int(len(cod)),
            "p_cod": len(c_cod) / len(cod),
            "p_tt": (len(c) - len(c_cod)) / len(tt),
            "R_cod_vnd": float(c_cod["refund_amount_clean"].mean()),
            "V_cod_vnd": float(cod["gia_tri_don"].mean())}


def mo_phong_cod(ts, s, u):
    """Loi ich rong = N x s x [(p_COD - p_TT) x R_COD - u x V_COD]."""
    if not (0 <= s <= 1 and 0 <= u <= 1):
        raise ValueError("s va u phai nam trong [0, 1]")
    n = ts["N_cod"] * s                     # khong lam tron truoc khi nhan
    ca_tranh = n * max(ts["p_cod"] - ts["p_tt"], 0)
    hoan = ca_tranh * ts["R_cod_vnd"]
    chi_phi = n * u * ts["V_cod_vnd"]
    return {"s": s, "u": u, "don_chuyen": round(n), "ca_tranh_duoc": round(ca_tranh, 1),
            "tien_hoan_giam_vnd": round(hoan), "chi_phi_uu_dai_vnd": round(chi_phi),
            "loi_ich_rong_vnd": round(hoan - chi_phi), "co_lai": bool(hoan > chi_phi)}


# ---------- 4.x & 5.1 (dau vao cho uu tien va AI) ----------
def ty_le_theo(don, cot):
    g = don.groupby(cot)["is_returned"].agg(so_don="size", so_tra="sum")
    g = g[g["so_don"] >= NGUONG_DON]
    g["ty_le_tra_pct"] = (g["so_tra"] / g["so_don"] * 100).round(1)
    return (g.sort_values("ty_le_tra_pct", ascending=False).reset_index()
            .rename(columns={cot: "gia_tri"}).to_dict("records"))


def luat_giai_phap(don, ca):
    ds = []
    for nganh, pk in ca.groupby("category"):
        if len(pk) < NGUONG_CA:
            continue
        # Luat 2: COD bi tra cao hon tra truoc tu 5 diem % thi them giai phap D
        d = don[don["category"] == nganh]
        cod = d["payment_method"] == "COD"
        chenh = d.loc[cod, "is_returned"].mean() - d.loc[~cod, "is_returned"].mean()
        them_d = bool(chenh >= 0.05)
        for nhom, g in pk.groupby("nhom"):
            tt = len(g) / len(pk)
            if tt < 0.30 and not (nhom == "D" and them_d):
                continue
            ten, bo_phan, giai_phap, kpi = THU_VIEN[nhom]
            tien = float(g["refund_amount_clean"].sum())
            ds.append({"nganh": nganh, "nhom": nhom, "ten_nhom": ten,
                       "loai": "Chính" if tt >= 0.40 else "Phụ" if tt >= 0.30 else "Luật COD",
                       "ty_trong_ca_pct": round(tt * 100, 1), "tien_hoan_vnd": round(tien),
                       "bo_phan": bo_phan, "giai_phap": giai_phap, "kpi": kpi})
    return sorted(ds, key=lambda x: x["tien_hoan_vnd"], reverse=True)


# ---------- 5.4 ----------
def thu_tu_uu_tien(ca, ts, e=0.20, s=0.20, u=0.025):
    """Uu tien theo tien hoan cua nhom giai phap, dung thu tu trong thuyet minh."""
    dot = [("C", ["Điện tử & Phụ kiện", "Nhà cửa & Đời sống"]),
           ("A", ["Thời trang Nam", "Thời trang Nữ", "Mỹ phẩm & Chăm sóc da", "Mẹ & Bé"])]
    ds = []
    for hang, (nhom, nganh) in enumerate(dot, 1):
        R = float(ca[(ca["nhom"] == nhom) & ca["category"].isin(nganh)]["refund_amount_clean"].sum())
        ds.append({"thu_tu": hang, "viec": THU_VIEN[nhom][2], "nhom": nhom, "nganh": nganh,
                   "tien_hoan_vnd": round(R), "loi_ich_uoc_tinh_vnd": round(R * e),
                   "gia_dinh": f"e = {e:.0%}"})
    ds.append({"thu_tu": 3, "viec": "Ưu đãi chuyển đơn COD sang trả trước", "nhom": "D",
               "nganh": [], "tien_hoan_vnd": None,
               "loi_ich_uoc_tinh_vnd": mo_phong_cod(ts, s, u)["loi_ich_rong_vnd"],
               "gia_dinh": f"s = {s:.0%}, u = {u:.1%}; không cộng thẳng với mô phỏng 1"})
    return ds


SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": ["meta", "tong_quan", "phan_tich", "ho_so_cum", "giai_phap",
                 "mo_phong_1", "mo_phong_2", "uu_tien"],
    "properties": {
        "meta": {"type": "object", "required": ["don_vi_tien", "luu_y"]},
        "tong_quan": {"type": "object",
                      "required": ["so_don_giao", "so_ca_tra", "ty_le_tra_pct", "tien_hoan_vnd"],
                      "additionalProperties": {"type": "number", "minimum": 0}},
        "phan_tich": {"type": "object", "required": ["ty_le_tra", "nguyen_nhan_theo_nganh"]},
        "ho_so_cum": {"type": "array", "minItems": 1},
        "giai_phap": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["nganh", "nhom", "loai", "tien_hoan_vnd", "giai_phap", "kpi"],
            "properties": {"nhom": {"enum": ["A", "B", "C", "D"]},
                           "loai": {"enum": ["Chính", "Phụ", "Luật COD"]},
                           "tien_hoan_vnd": {"type": "integer", "minimum": 0}}}},
        "mo_phong_1": {"type": "array", "minItems": 1, "items": {
            "type": "object", "required": ["nhom", "e", "R_vnd", "tiet_kiem_vnd", "canh_bao_mau_nho"],
            "properties": {"e": {"type": "number", "minimum": 0, "maximum": 1},
                           "tiet_kiem_vnd": {"type": "integer", "minimum": 0}}}},
        "mo_phong_2": {"type": "object", "required": ["tham_so", "u_hoa_von", "kich_ban"]},
        "uu_tien": {"type": "array", "minItems": 3, "items": {
            "type": "object", "required": ["thu_tu", "viec", "loi_ich_uoc_tinh_vnd", "gia_dinh"]}},
    },
}


def main():
    don, ca = doc_du_lieu()
    ts = tham_so_cod(don, ca)
    u_hv = (ts["p_cod"] - ts["p_tt"]) * ts["R_cod_vnd"] / ts["V_cod_vnd"]

    mp1 = bang_5_2(ca)
    mp2 = [mo_phong_cod(ts, s, u) for s in TY_LE_CHUYEN for u in MUC_UU_DAI]
    uu_tien = thu_tu_uu_tien(ca, ts)

    co_cau = (pd.crosstab(ca["category"], ca["nhom"], normalize="index") * 100).round(1)
    payload = {
        "meta": {"don_vi_tien": "VNĐ",
                 "luu_y": ["Dữ liệu mô phỏng, chỉ minh họa phương pháp",
                           "e, s, u là giả định do người dùng chọn",
                           "Chênh lệch COD/trả trước là quan sát, chưa chứng minh nhân quả",
                           "Kết quả hai mô phỏng không cộng thẳng"]},
        "tong_quan": {"so_don_giao": len(don), "so_ca_tra": len(ca),
                      "ty_le_tra_pct": round(len(ca) / len(don) * 100, 1),
                      "tien_hoan_vnd": round(float(ca["refund_amount_clean"].sum()))},
        "phan_tich": {
            "ty_le_tra": {c: ty_le_theo(don, c)
                          for c in ["payment_method", "category", "order_source", "region"]},
            "nguyen_nhan_theo_nganh": co_cau.reset_index().to_dict("records")},
        "ho_so_cum": pd.read_csv(BASE / "kq_4_3_ho_so_cum.csv").to_dict("records"),
        "giai_phap": luat_giai_phap(don, ca),
        "mo_phong_1": mp1.astype(object).where(mp1.notna(), None).to_dict("records"),
        "mo_phong_2": {"tham_so": {k: round(v, 4) for k, v in ts.items()},
                       "u_hoa_von": round(u_hv, 4), "kich_ban": mp2},
        "uu_tien": uu_tien,
    }
    validate(payload, SCHEMA)

    for ten, obj in (("ecominsight_schema.json", SCHEMA), ("ecominsight_ket_qua.json", payload)):
        (BASE / ten).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                                encoding="utf-8")
    for ten, df in (("kq_5_2_mo_phong_tiet_kiem.csv", mp1),
                    ("kq_5_3_do_nhay_cod.csv", pd.DataFrame(mp2)),
                    ("kq_5_4_thu_tu_uu_tien.csv", pd.DataFrame(uu_tien))):
        df.to_csv(BASE / ten, index=False, encoding="utf-8-sig")

    print("TONG QUAN:", payload["tong_quan"])
    print("\n5.2 - Ca nuoc (trieu VND)")
    nuoc = mp1[mp1[["vung", "nganh"]].isna().all(axis=1)]
    bang = nuoc.pivot(index="nhom", columns="e", values="tiet_kiem_vnd") / 1e6
    print(bang.round(1).to_string())
    print("Tong:", (bang.sum() ).round(1).tolist())
    print("\n5.3 - Tham so:", {k: round(v, 3) for k, v in ts.items()})
    print(f"Uu dai hoa von: {u_hv:.2%} gia tri don")
    for s in TY_LE_CHUYEN:
        print(mo_phong_cod(ts, s, 0.025))
    print("\n5.4 - Uu tien")
    for x in uu_tien:
        print(x["thu_tu"], x["nhom"], x["tien_hoan_vnd"], x["loi_ich_uoc_tinh_vnd"])
    print("\nKiem dinh JSON Schema: PASS")


if __name__ == "__main__":
    main()
