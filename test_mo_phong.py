"""Kiểm thử đối chiếu thuyết minh. Chạy: python test_mo_phong.py"""
import mo_phong as m
import web_mo_phong as w

don, ca = m.doc_du_lieu()
ts = m.tham_so_cod(don, ca)
assert (len(don), len(ca)) == (1600, 409)
tong = sum(m.mo_phong_nhom(ca, g, .2)["tiet_kiem_vnd"] for g in "ABCD")
assert round(tong / 1e6, 1) == 83.0
assert round(m.mo_phong_cod(ts, .2, .025)["loi_ich_rong_vnd"] / 1e6, 1) == 10.8
assert w.cod_thuc_te(don, ts, .2, .025, 0)["loi_ich_thuc_vnd"] == m.mo_phong_cod(ts, .2, .025)["loi_ich_rong_vnd"]
print("Tất cả kiểm thử đạt")
for q in (0, .3, 1):
    k = w.cod_thuc_te(don, ts, .2, .025, q)
    print(q, k["loi_ich_thuc_vnd"], w.khoang_tin_cay(don, .2, .025, q))
print(w.diem_nong(ca, .2)[["region", "category", "nhom", "so_ca", "tiet_kiem"]].head(5).to_string(index=False))
