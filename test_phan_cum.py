"""Kiểm thử đối chiếu thuyết minh (Phần 4.3 và 5.1). Chạy: python test_phan_cum.py"""
import ecominsight_phan_cum_luat as ev

returns, delivered = ev.doc_du_lieu(".")
assert (len(delivered), len(returns)) == (1600, 409)
assert round(returns["refund_amount"].sum() / 1e6, 1) == 415.1

# --- Phần 4.3 ---
kq = ev.phan_cum(returns)
assert kq["k_toi_uu"] == 4, kq["k_toi_uu"]
hs = kq["ho_so_cum"].set_index("cum")
assert hs["so_ca"].tolist() == [224, 35, 58, 92]
assert [round(x, 1) for x in hs["tien_hoan_trieu"]] == [148.8, 115.1, 76.4, 74.8]
assert round(hs.loc[2, "ty_le_tien_hoan"] * 100, 1) == 27.7          # cụm 2 chỉ 8,6% ca nhưng 27,7% tiền hoàn
assert round(hs.loc[2, "ty_le_ca"] * 100, 1) == 8.6
assert hs.loc[2, "nhom_chinh"] == "C" and round(hs.loc[2, "ty_le_nhom_chinh"] * 100) == 74

# --- Phần 5.1 ---
gp = ev.luat_giai_phap(returns, delivered)
assert ev.doi_chieu_thuyet_minh(kq, gp) == [], ev.doi_chieu_thuyet_minh(kq, gp)
cod = ev.ty_le_cod_va_tra_truoc(returns, delivered)
assert (round(cod["p_cod"], 1), round(cod["p_tt"], 1)) == (31.7, 20.7)
assert (gp["loai"] == "Theo luật COD").sum() == 8                       # luật COD kích hoạt cho cả 8 ngành
assert gp.iloc[0]["cau_de_xuat"].startswith("Điện tử & Phụ kiện: 62% ca trả do Chất lượng & vận chuyển (64,1 triệu VNĐ)")

print("Tất cả kiểm thử đạt")
print(ev.bang_5_2(gp).to_string(index=False))
