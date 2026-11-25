# Brief final: FP-Max cho phân cụm (DEKM + Tiki)

Ngày 27/11/2026. Phạm vi: DEKM và Tiki. MvDEC và Intuitive tạm gác.

## 1. Câu hỏi nghiên cứu

> Thêm đặc trưng FP-Max vào bước phân cụm có làm phân cụm tốt hơn không?

## 2. So sánh cái gì

### Văn bản: REUTERS-10K, RCV1-10K, 20NEWS (có nhãn)

| # | Phương pháp | Thuật toán | Đầu vào |
|---|---|---|---|
| 1 | K-Means truyền thống | K-Means | tf-idf gốc |
| 2 | DEKM | K-Means | Embedding DEKM (10 chiều) |
| 3 | **DEKM + FP-Max** | **K-Prototypes** | Embedding DEKM + cột FP-Max (0/1) |

- **Từ dòng 1 lên dòng 2** là cái lợi của học sâu. Paper DEKM đã chứng minh, ở đây mình tái hiện lại.
- **Từ dòng 2 lên dòng 3** là **đóng góp của bài**.
- **Vì sao dùng K-Prototypes:**
  - là thuật toán chuẩn cho dữ liệu liên tục + nhị phân (Huang 1998), nằm trong nhóm tốt nhất ở các benchmark;
  - khi không có cột FP-Max, nó **chính là K-Means**, nên dòng 2 và dòng 3 chỉ khác nhau ở FP-Max;
  - γ dùng giá trị mặc định, không tinh chỉnh.

### Tiki: 1.799 shop × 7 cột số (không nhãn, phần ứng dụng)

| # | Phương pháp | Thuật toán | Đầu vào |
|---|---|---|---|
| 1 | K-Means | K-Means | 7 cột gốc |
| 2 | **K-Means + FP-Max** | **K-Prototypes** | 7 cột gốc + cột FP-Max |

Tiki **không dùng DEKM**: chỉ có 7 cột, trong khi embedding DEKM có 10 chiều. DEKM dành cho dữ liệu nhiều chiều.

## 3. Chọn tham số FP-Max (không dùng nhãn)

- **Lưới 153 tổ hợp:** cách chia bin uniform/quantile/kmeans × 3/5/7 bin × support 0,1–0,9 (bước 0,05).
- **FP-Max (tự chọn):** chọn tổ hợp có silhouette cao nhất.
- **FP-Max + FFS:** thêm dần từng cột FP-Max, giữ cột nào làm silhouette tăng ≥ 0,005.
- **Heatmap 153 tổ hợp:** cho thấy FP-Max giúp ở vùng tham số nào.
- **Giới hạn trên** (tổ hợp tốt nhất theo nhãn): chỉ để tham khảo, ghi rõ trong paper.

## 4. Chỉ số đánh giá

Mọi phương pháp được chấm cùng một cách.

| Dữ liệu | Chỉ số chính | Chỉ số phụ |
|---|---|---|
| Văn bản | **ACC, NMI** (giống paper DEKM) + ARI | Silhouette trên tf-idf gốc. Trung lập giữa DEKM và DEKM + FP-Max (cả hai phân cụm trên embedding). Riêng K-Means truyền thống phân cụm ngay trên tf-idf nên được "sân nhà": silhouette của nó cao hơn DEKM dù ACC thấp hơn nhiều (REUTERS: 3,40 so với 2,33; ACC 55 so với 76) |
| Tiki | Silhouette, DB, CH tính trên **hai không gian**: (a) 7 cột gốc, có lợi cho K-Means; (b) 7 cột + FP-Max, có lợi cho FP-Max | Độ ổn định giữa 10 lần chạy; diễn giải cụm bằng itemset |

**Quy tắc:**
- Silhouette dùng để **chọn** tham số và cột FP-Max.
- ACC/NMI/ARI dùng để **chứng minh** FP-Max tốt hơn.
- Với Tiki: nếu FP-Max thắng **cả trên 7 cột gốc** thì đó là bằng chứng mạnh. Nếu chỉ thắng trên 7 cột + FP-Max thì đó là kết quả dự kiến, không phải bằng chứng.

## 5. Thống kê

- 10 lần chạy (DEKM seed 42–51 với văn bản; seed 0–9 với Tiki).
- Báo trung bình ± độ lệch chuẩn.
- Kiểm định **Wilcoxon theo cặp trên 10 lần chạy, làm riêng cho từng bộ dữ liệu**, rồi hiệu chỉnh Holm.
- Khi so với paper DEKM, báo thêm trung bình 3 seed đầu (đúng số lần như tác giả).

## 6. Bảng chính trong paper (khung)

| Phương pháp | REUTERS ACC / NMI / ARI | RCV1 | 20NEWS |
|---|---|---|---|
| K-Means (tf-idf) | | | |
| DEKM (paper gốc, tham khảo) | 76,28 / 59,06 / – | 67,15 / 46,18 / – | 41,08 / 40,27 / – |
| DEKM (tái hiện) | | | |
| **DEKM + FP-Max (tự chọn)** | **?** | **?** | **?** |
| **DEKM + FP-Max + FFS** | **?** | **?** | **?** |
| *Giới hạn trên* | *?* | *?* | *?* |

## 7. Kết luận nào cũng viết được

| Kết quả | Kết luận |
|---|---|
| Dòng FP-Max > DEKM, có ý nghĩa thống kê | FP-Max cải thiện DEKM |
| Chỉ giới hạn trên > DEKM | FP-Max có tiềm năng, nhưng chọn tham số không dùng nhãn chưa trúng |
| Không hơn | FP-Max không giúp trên embedding đã gọn sẵn. Kèm phần diễn giải cụm trên Tiki |

**Rủi ro:** DEKM đã ép cụm thành hình gọn, tròn. Cột 0/1 có thể phá vỡ hình dạng đó. Kết quả sơ bộ: FP-Max lúc tăng nhẹ, lúc giảm.

## 8. Ngoài phạm vi

- MvDEC.
- Intuitive.
- Các bộ ảnh.
- Đưa FP-Max vào bên trong vòng huấn luyện DEKM.
- Tuyên bố vượt state-of-the-art.

## 9. Việc cần làm

| # | Việc | Trạng thái |
|---|---|---|
| 1 | DEKM 10 seed × 3 bộ (Kaggle GPU) | ✅ Xong, khớp paper |
| 2 | Dòng 2 và 3 trên văn bản, lưới 153 tổ hợp | ⏳ Đang chạy |
| 3 | Dòng 1: K-Means trên tf-idf gốc (cùng 2.000 bài, 10 seed) | Chưa làm. Nhanh |
| 4 | Tiki với lưới 153 tổ hợp (hiện chạy lưới cũ 28 tổ hợp) | Chưa làm. Chạy sau khi UCI xong |
| 5 | Tiki: silhouette/DB/CH trên hai không gian (Euclid trên 7 cột gốc; 7 cột + FP-Max) | Chưa làm. Tính lại từ nhãn đã lưu |
| 6 | Script tổng hợp: tự chọn, FFS, giới hạn trên, Wilcoxon theo seed, heatmap | Chưa làm |
| 7 | Gỡ các job Intuitive khỏi đợt DEKM để tiết kiệm CPU | Đề xuất |
