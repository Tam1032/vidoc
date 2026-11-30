# Văn bản pháp luật cho RAG (data/legal)

Tải ngày 2026-12-01. 19 văn bản, mỗi văn bản một file `.txt` UTF-8: khối thông tin
(`SO_HIEU` … `NGAY_TAI`), dòng `---`, một dòng trống, rồi toàn văn. Danh sách máy đọc
được nằm trong `manifest.json`. Kiểm tra bằng `python scripts/check_legal.py`.

## Văn bản đã tải và tình trạng hiệu lực (tại 01/12/2026)

| File | Số hiệu | Văn bản | Ban hành | Hiệu lực | Tình trạng | Sửa đổi bởi | Thay thế bởi |
|---|---|---|---|---|---|---|---|
| ND-123-2020.txt | 123/2020/NĐ-CP | NĐ quy định về hóa đơn, chứng từ | 2020-10-19 | 2022-07-01 | Hết hiệu lực toàn bộ (từ 01/7/2026) | 41/2022/NĐ-CP; 70/2025/NĐ-CP | 254/2026/NĐ-CP |
| ND-41-2022.txt | 41/2022/NĐ-CP | NĐ sửa NĐ 123/2020 và NĐ 15/2022 | 2022-06-20 | 2022-06-20 | Hết hiệu lực một phần (Điều 1) | | 254/2026/NĐ-CP (Điều 1) |
| ND-70-2025.txt | 70/2025/NĐ-CP | NĐ sửa đổi, bổ sung NĐ 123/2020 | 2025-03-20 | 2025-06-01 | Hết hiệu lực toàn bộ (từ 01/7/2026) | | 254/2026/NĐ-CP |
| ND-254-2026.txt | 254/2026/NĐ-CP | NĐ hướng dẫn Luật Quản lý thuế 108/2025 về hóa đơn điện tử, chứng từ điện tử | 2026-06-30 | 2026-07-01 | Còn hiệu lực | | |
| TT-78-2021.txt | 78/2021/TT-BTC | TT hướng dẫn hóa đơn, chứng từ | 2021-09-17 | 2022-07-01 | Hết hiệu lực toàn bộ (từ 01/6/2025) | | 32/2025/TT-BTC |
| TT-32-2025.txt | 32/2025/TT-BTC | TT hướng dẫn hóa đơn, chứng từ (thay TT 78/2021) | 2025-05-31 | 2025-06-01 | Hết hiệu lực toàn bộ (từ 01/7/2026) | | 91/2026/TT-BTC |
| TT-91-2026.txt | 91/2026/TT-BTC | TT hướng dẫn NĐ 254/2026 về hóa đơn điện tử, chứng từ điện tử | 2026-06-30 | 2026-07-01 | Còn hiệu lực | | |
| TT-96-2015.txt | 96/2015/TT-BTC | TT hướng dẫn thuế TNDN (Điều 4: chi được trừ / không được trừ) | 2015-06-22 | 2015-08-06 | Hết hiệu lực toàn bộ (từ 12/3/2026) | | 20/2026/TT-BTC |
| TT-20-2026.txt | 20/2026/TT-BTC | TT quy định chi tiết Luật Thuế TNDN và NĐ 320/2025 | 2026-03-12 | 2026-03-12 | Còn hiệu lực | | |
| LUAT-TNDN-67-2025.txt | 67/2025/QH15 | Luật Thuế thu nhập doanh nghiệp | 2025-06-14 | 2025-10-01 | Còn hiệu lực | 116/2025/QH15; 127/2025/QH15; 133/2025/QH15; 141/2025/QH15; 143/2025/QH15; 09/2026/QH16 | |
| LUAT-09-2026.txt | 09/2026/QH16 | Luật sửa đổi Luật Thuế TNCN, GTGT, TNDN, TTĐB | 2026-04-24 | 2026-04-24 | Còn hiệu lực | | |
| VBHN-113-2026-VPQH.txt | 113/VBHN-VPQH | Văn bản hợp nhất Luật Thuế TNDN | 2026-05-20 | | Còn hiệu lực | | |
| ND-320-2025.txt | 320/2025/NĐ-CP | NĐ hướng dẫn Luật Thuế TNDN | 2025-12-15 | 2025-12-15 | Còn hiệu lực | 141/2026/NĐ-CP | |
| ND-141-2026.txt | 141/2026/NĐ-CP | NĐ sửa NĐ 68/2026 và NĐ 320/2025 | 2026-04-29 | 2026-01-01 | Còn hiệu lực | | |
| VBHN-19-2026-BTC.txt | 19/VBHN-BTC | Văn bản hợp nhất NĐ 320/2025 (Bộ Tài chính) | 2026-06-04 | | Còn hiệu lực | | |
| TT-40-2017.txt | 40/2017/TT-BTC | TT quy định chế độ công tác phí, chế độ chi hội nghị | 2017-04-28 | 2017-07-01 | Còn hiệu lực | 12/2025/TT-BTC | |
| LUAT-KT-88-2015.txt | 88/2015/QH13 | Luật Kế toán | 2015-11-20 | 2017-01-01 | Còn hiệu lực | 38/2019/QH14; 56/2024/QH15; 108/2025/QH15 | |
| LUAT-56-2024.txt | 56/2024/QH15 | Luật sửa đổi 9 luật, trong đó có Luật Kế toán (Điều 2) | 2024-11-29 | 2025-01-01 | Còn hiệu lực (xem ghi chú) | | |
| VBHN-41-2026-VPQH.txt | 41/VBHN-VPQH | Văn bản hợp nhất Luật Kế toán | 2026-03-16 | | Còn hiệu lực | | |

Tình trạng hiệu lực được xác định từ chính điều khoản hiệu lực trong văn bản gốc:
NĐ 254/2026 Điều 43 (NĐ 123/2020, Điều 1 NĐ 41/2022 và NĐ 70/2025 hết hiệu lực từ
01/7/2026); TT 91/2026 Điều 25 (TT 32/2025 hết hiệu lực); TT 32/2025 Điều 12 (thay
TT 78/2021); TT 20/2026 Điều 10 khoản 6 (thay TT 78/2014 và TT 96/2015). Danh sách
văn bản sửa đổi Luật TNDN, NĐ 320/2025 và Luật Kế toán lấy từ phần mở đầu của văn bản
hợp nhất tương ứng.

**Văn bản nên dùng để trả lời câu hỏi hiện hành:**
- Hóa đơn: NĐ 254/2026 + TT 91/2026.
- Chi phí được trừ (thay cho Điều 4 TT 96/2015): Điều 9 Luật 67/2025 (hoặc VBHN 113),
  Điều 9 và Điều 10 NĐ 320/2025 (hoặc VBHN 19), hồ sơ khoản chi tại Điều 3 TT 20/2026.
  Theo Điều 10 khoản 2 TT 20/2026, khoản chi phát sinh trong kỳ tính thuế 2025 trước
  ngày 12/3/2026 vẫn theo hồ sơ của TT 96/2015.
- Công tác phí: TT 40/2017 **đã sửa bởi TT 12/2025** — file ở đây là bản gốc, chưa có
  phần sửa đổi (xem mục "không tải được").
- Kế toán: VBHN 41/VBHN-VPQH (đã gồm sửa đổi đến Luật QLT 108/2025).

## Mục trong danh sách ban đầu bị sai hoặc đã lỗi thời

| Mục | Ghi trong danh sách | Thực tế |
|---|---|---|
| 1 | NĐ 123/2020/NĐ-CP | Đúng số hiệu nhưng **đã hết hiệu lực từ 01/7/2026**, thay bằng **NĐ 254/2026/NĐ-CP**. Ngoài NĐ 70/2025 còn được sửa bởi NĐ 41/2022/NĐ-CP. |
| 2 | NĐ 70/2025/NĐ-CP | Đúng, nhưng cũng hết hiệu lực từ 01/7/2026 (NĐ 254/2026). |
| 3 | TT 78/2021, "có thể là TT 32/2025" | Đúng là TT 32/2025 thay TT 78/2021 từ 01/6/2025, nhưng **TT 32/2025 lại bị TT 91/2026/TT-BTC thay từ 01/7/2026**. |
| 4 | TT 96/2015/TT-BTC | Đúng số hiệu, **hết hiệu lực từ 12/3/2026**, thay bằng **TT 20/2026/TT-BTC** (áp dụng từ kỳ tính thuế 2025). |
| 5 | "Luật TNDN có thể ban hành năm 2025" | Đúng: Luật 67/2025/QH15, đã được 6 luật sửa đổi (mới nhất Luật 09/2026/QH16). Nghị định hướng dẫn mới nhất: **NĐ 320/2025/NĐ-CP**, sửa bởi **NĐ 141/2026/NĐ-CP**. |
| 6 | TT 40/2017/TT-BTC | Còn hiệu lực, nhưng **đã được sửa bởi TT 12/2025/TT-BTC** (ký 19/3/2025, hiệu lực 04/5/2025). |
| 7 | Luật Kế toán 88/2015/QH13 | Còn hiệu lực, đã sửa bởi Luật QLT 38/2019, Luật 56/2024 và Luật QLT 108/2025 (bổ sung Điều 70a từ 01/7/2026). |
| 8 | Văn bản hợp nhất của Bộ Tài chính | Có: 19/VBHN-BTC (NĐ 320/2025), 35/VBHN-BTC (TT 40/2017 + TT 12/2025, chỉ bản scan). Luật do Văn phòng Quốc hội hợp nhất: 113/VBHN-VPQH (Luật TNDN), 41/VBHN-VPQH (Luật Kế toán). |

## Không tải được hoặc cố ý bỏ qua

| Văn bản | Lý do |
|---|---|
| TT 12/2025/TT-BTC (sửa TT 40/2017) | Không có trên Công báo (đã dò danh mục văn bản Bộ Tài chính) và vanban.chinhphu.vn; thuvienphapluat.vn chặn truy cập tự động. |
| 35/VBHN-BTC (hợp nhất TT 40/2017 + TT 12/2025) | Có trên vanban.chinhphu.vn nhưng chỉ là PDF scan, không có lớp chữ. Không OCR vì máy không có OCR tiếng Việt và OCR sẽ sinh lỗi chữ, trái yêu cầu "không sửa nội dung". Link: https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/8/35-vbhn-btc.pdf |
| 25/VBHN-BTC (2022, hợp nhất NĐ 123/2020) | Bỏ qua: cũ hơn NĐ 70/2025 và văn bản gốc đã hết hiệu lực. |
| 61/VBHN-VPQH (3/2026, hợp nhất Luật TNDN) | Bỏ qua: đã có bản mới hơn 113/VBHN-VPQH. |
| Dự thảo NĐ sửa NĐ 320/2025; dự thảo TT thay TT 40/2017 | Mới là dự thảo (lấy ý kiến 7 và 11/2026), chưa thấy ban hành. |

## Nguồn và cách xử lý

- **vbpl.vn** đã chuyển sang ứng dụng JavaScript: HTML trả về không có toàn văn hay tab
  "Thuộc tính", dữ liệu nạp từ API riêng (không phải trang công khai) nên không dùng.
- **thuvienphapluat.vn** trả trang chặn bot (Cloudflare, HTTP 403) cho mọi trang văn
  bản và tìm kiếm, nên bỏ qua theo hướng dẫn.
- Vì vậy **không có toàn văn HTML**. Toàn văn lấy từ file đăng **Công báo**
  (congbao.chinhphu.vn, bản chính thức): file Word (.docx/.doc) cho 17 văn bản; chỉ
  TT 96/2015 và Luật KT 88/2015 không có bản Word ở mọi nguồn chính thức nên trích từ
  lớp chữ của PDF Công báo. `NGUON` là trang Công báo của văn bản; thuộc tính (số hiệu,
  ngày ban hành, ngày hiệu lực, người ký) đọc từ bảng thuộc tính của trang đó và đối
  chiếu với điều khoản hiệu lực trong văn bản.
- Tải chậm (≥ 2,5 giây/request), không đăng nhập.

Chi tiết xử lý văn bản:
- Mỗi đoạn một dòng nên "Chương", "Mục", "Điều N.", khoản "1.", điểm "a)" luôn ở đầu
  dòng. Ngoại lệ là nội dung trích trong văn bản sửa đổi, bắt đầu bằng dấu `“`.
- Bảng: mỗi hàng một dòng, các ô cách nhau bằng ` | `. Với file `.doc` (đọc bằng
  antiword) một ô nhiều dòng có thể bị tách thành nhiều hàng.
- Đã bỏ: header/số trang Công báo, nhãn chuyên mục Công báo, khối chữ ký cuối văn bản.
  Bản đăng Công báo không có phần "Nơi nhận" của văn bản chính. Cụm "Nơi nhận" vẫn
  còn **bên trong một số mẫu biểu phụ lục**: đó là nội dung của mẫu, được giữ nguyên.
- Giữ nguyên phụ lục và mẫu biểu. Chú thích cuối trang của văn bản hợp nhất giữ dạng
  `[n]` trong câu, và nội dung chú thích ở cuối file (`[n] Điều này được bổ sung…`).
- Ký tự `□` trong mẫu 01/BK-ĐCTT của NĐ 70/2025 là ô đánh dấu dùng font ký hiệu
  không chuyển được thành chữ (bản PDF chính thức cũng hiển thị là ô trống).
- PDF: ghép dòng theo thụt lề đầu đoạn. Công thức tính thuế ở Điều 1 TT 96/2015 bị dàn
  thành một dòng.

## Ghi chú và sai lệch đã phát hiện

- Trang thuộc tính Công báo ghi TT 32/2025 hiệu lực "01/06/2021": sai, Điều 12 Thông tư
  ghi 01/6/2025 (đã dùng ngày này).
- VBHN 113/VBHN-VPQH viết Luật 67/2025 "có hiệu lực kể từ ngày 01 tháng 10 năm 2026",
  trong khi Điều 19 của Luật ghi 01/10/2025. Giữ nguyên văn bản gốc, chỉ ghi chú ở đây.
- NĐ 141/2026 ký 29/4/2026 nhưng hiệu lực hồi tố từ 01/01/2026 (Điều 3); Luật 09/2026
  có hiệu lực từ 24/4/2026, riêng Điều 1–3 từ 01/01/2026.
- Luật 56/2024: ghi "Còn hiệu lực" vì không thấy văn bản nào bãi bỏ. Tuy nhiên Điều 6
  (sửa Luật Quản lý thuế 2019) thực tế không còn áp dụng từ 01/7/2026 khi Luật QLT 2019
  bị thay bằng Luật 108/2025; CSDL quốc gia có thể ghi "Hết hiệu lực một phần".
- NĐ 41/2022: Điều 1 hết hiệu lực theo NĐ 254/2026. Điều 2 sửa NĐ 15/2022 (giảm thuế
  GTGT năm 2022); chưa xác minh được tình trạng của điều này.
- Chưa rà soát được các văn bản đã sửa TT 96/2015 trước năm 2026 (cần lược đồ của
  vbpl/thuvienphapluat). Vì TT 96/2015 đã bị thay toàn bộ nên `SUA_DOI_BOI` để trống.
- Văn bản hết hiệu lực vẫn được giữ để tra cứu lịch sử. Khi đưa vào chỉ mục RAG nên
  lọc hoặc gắn nhãn theo `tinh_trang` để không trả lời bằng quy định cũ.

## Kết quả kiểm tra (`python scripts/check_legal.py`)

14/19 file đạt. 5 file bị báo "LỆCH" vì số dòng bắt đầu bằng `Điều ` khác số Điều thực
tế. Cả 5 đều do nội dung văn bản, không phải lỗi trích xuất:
- ND-320-2025, VBHN-19-2026-BTC: có một đoạn bắt đầu bằng "Điều kiện áp dụng ưu đãi…".
- TT-91-2026: dòng "Điều chỉnh □ Thay thế □" trong mẫu biểu.
- ND-70-2025: dòng mẫu biểu như trên, và "Điều 34b." là điều được trích trong nội dung sửa đổi.
- LUAT-56-2024: "Điều 31b." là điều được trích trong nội dung sửa đổi Luật Chứng khoán.

Mọi file đọc được bằng UTF-8, đã chuẩn hóa NFC, không có ký tự lỗi, không còn chữ rác
website và không còn khối chữ ký. Số Điều chính của mỗi văn bản liên tục từ 1 đến N.
