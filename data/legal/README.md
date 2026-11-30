# Legal texts for retrieval

Put one `.txt` file per document here (e.g. `ND-123-2020.txt`). Each file starts with
metadata lines, then a line `---`, then the text as published:

```
SO_HIEU: 123/2020/NĐ-CP
LOAI: Nghị định
TEN: Quy định về hóa đơn, chứng từ
NGAY_BAN_HANH: 19/10/2020
TINH_TRANG: Còn hiệu lực
NGUON: https://...
---
Chương I
QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
1. ...
a) ...
```

`vidoc/rag.py` cuts each file by Điều; an Điều over ~300 words is cut by Khoản, a long
Khoản by Điểm (keeping its lead-in sentence), and a very short Khoản joins the previous one.
A document whose TINH_TRANG starts with "Hết hiệu lực toàn bộ" is indexed but filtered out
of search. See `tests/fixtures/legal/` for a small example.

A document already contained in an official consolidated text (văn bản hợp nhất) gets the
line `HOP_NHAT_TAI: <số hiệu VBHN>`; it stays in the index for reference but is not searched,
so answers cite the consolidated text instead of two near-identical copies. In this set:
LUAT-KT-88-2015 → 41/VBHN-VPQH, LUAT-TNDN-67-2025 → 113/VBHN-VPQH, ND-320-2025 → 19/VBHN-BTC.
