# Báo cáo: reproduce MvDEC (Table 2, REUTERS)

Ngày chốt: 2026-12-09. Mọi kết quả là chẩn đoán có kiểm soát (`controlled_diagnostic_not_exact_paper_truth`), không phải "exact reproduction".

## 1. Kết luận

**Không reproduce được toàn bộ Table 2 của MvDEC trên REUTERS** bằng bất kỳ cấu hình nào đã thử. Mức DEKM (View1) tái hiện được. Lợi ích của fusion mà paper mô tả (fused cao hơn cả hai view) không xuất hiện.

| Dòng Table 2 | Paper (ACC / NMI) | Kết quả tốt nhất của mình |
|---|---|---|
| View1 | 0.7642 / 0.5999 | Trung bình 0.752 / 0.577 (120 seed full-batch); đạt cả hai ở 8/120 seed |
| View2 | 0.6501 / 0.5129 | Autoencoder DEKM không skip: 3/20 seed đạt cả hai, nhưng View1 cũng yếu đi (trung bình 0.673 / 0.439) |
| Fused | 0.7813 / 0.6141 | 1/120 seed full-batch (seed 138: 0.8332 / 0.6266), nơi fused = View1 |

Không có cấu hình nào cho ra ba dòng cùng lúc, và fused không bao giờ vượt hẳn View1.

## 2. Các hướng đã thử

| Hướng | Quy mô | Kết quả |
|---|---|---|
| View2 theo Fig. 2 (U-Net), mini-batch | 90 seed | 0/90 đạt cả ACC và NMI của hàng Fused; View2 tối đa NMI 0.31 |
| Full-batch | 120 seed | 1/120 (seed 138). Fused = View1 ở 120/120 seed. Fused trung bình 0.752 / 0.577; View2 trung bình 0.46 / 0.17, tối đa 0.63 / 0.36 |
| Chọn checkpoint sớm (early stopping, có nhãn) | 15 seed, 270 checkpoint | 0 checkpoint đạt cả hai; gần nhất 0.7761 / 0.6137 |
| Loss trên trung bình output (Fig. 1 theo nghĩa đen) | 20 seed, 391 checkpoint | 0 đạt; kém hơn Run A (fused NMI trung bình 0.544) |
| View2 U-Net cỡ DEKM (Run H) | 2 nhánh × 10 seed | post_skip: View2 0.52 / 0.31, fused hơn View1 ở 2/10 seed (+0.002); bottleneck: View2 0.43 / 0.11; 0/20 đạt hàng Fused |
| Fusion theo trọng số chọn bằng nhãn (trần) | 20 run × 22 điểm | 0/440 điểm đạt hàng Fused; NMI tốt nhất 0.610 (ACC 0.818), ACC tốt nhất 0.831 (NMI 0.597) |
| View2 là autoencoder DEKM không skip, huấn luyện như View1 | 20 seed | View2 đạt dòng View2 ở 3/20 seed; fused ≈ View1 ≈ View2 (trung bình 0.673 / 0.439, tối đa 0.813 / 0.555); 0/20 đạt hàng Fused |
| Đã bác bỏ từ trước | | Eq. 11 nghĩa đen (sụp, NMI ≤ 0.014), bỏ L1, concat, L2-concat, đổi cách tính NMI/purity, chuẩn hoá input, đổi số mẫu theo Table 1, resample REUTERS |

## 3. Vì sao tin kết luận này

- **Quy mô seed lớn và nhất quán.** Hơn 300 seed trên nhiều cấu hình cho cùng một mẫu: View2 yếu hơn paper nhiều (NMI ≈ 0.17 so với 0.51 ở cấu hình theo Fig. 2) và fused ≈ View1.
- **Khi View2 được làm mạnh lên, fused vẫn không vượt View1.** View2 stem 256 (seed 42) đạt 0.7251 / 0.5341 nhưng fused chỉ 0.591 NMI; autoencoder DEKM cho View2 ngang View1 nhưng fused vẫn chỉ ngang.
- **Hàng Fused đạt được chỉ ở đuôi phân phối.** Seed 138 là 1/120, và đó là hiệu quả của View1 mạnh (0.8334 / 0.6270, vượt xa View1 của paper), không phải của fusion.
- **Trần có nhãn cũng không đủ.** Ngay cả khi dùng nhãn để chọn trọng số fusion, 0/440 điểm đạt hàng Fused.

## 4. Giải thích khả dĩ

- Số trong paper có thể là kết quả của một lần chạy tốt đơn lẻ, không phải trung bình hoặc phân phối theo seed.
- Fig. 2 mô tả View2 cho dữ liệu air-pollution 13 chiều, không rõ kiến trúc View2 cho text; paper và công thức (Eq. 5-11) cũng mâu thuẫn nhau ở vài chỗ.
- Tác giả từ chối chia sẻ code (proprietary), chỉ gửi data, nên không đối chiếu được chi tiết cài đặt.

Đây là suy luận từ bằng chứng, không phải khẳng định rằng paper sai.

## 5. Hạn chế

- Chỉ làm REUTERS. 20NEWS và RCV1 chưa chạy.
- Chưa có bản chạy trên cùng seed với code của tác giả.
- Các cấu hình View2 khác Fig. 2 là suy đoán của mình, không có trong paper.

## 6. Tài liệu và bằng chứng

- Ghi chú trạng thái đầy đủ: `research_notes/2026-12-07-mvdec-reproduction-status.md`.
- Bằng chứng gộp (CSV theo seed, tóm tắt theo nhánh, quỹ đạo checkpoint, sweep fusion): `docs/audit_evidence/mvdec_reuters_2026-12-08/`.
- Script gộp số: `scripts/mvdec_table2_seed_pool.py`; sweep fusion: `scripts/mvdec_fusion_weight_sweep.py`.
