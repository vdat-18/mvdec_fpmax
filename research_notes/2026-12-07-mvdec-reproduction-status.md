# MvDEC: trạng thái reproduce và việc tiếp theo (2026-12-07)

Đọc file này trước khi làm tiếp việc reproduce MvDEC 2025 (Table 2, REUTERS-10K).
Nó tóm tắt: paper sai/mâu thuẫn ở đâu, cái gì đã thử, cái gì chưa, và hai run đang chờ chạy.

Paper: `docs/2025_Multi-view Deep Embedded Clustering- Exploring a new dimension of air pollution.pdf`.
Đích Table 2 (REUTERS, ACC / NMI): View1 0.7642 / 0.5999, View2 0.6501 / 0.5129, fused 0.7813 / 0.6141.

## 1. Kết luận hiện tại

**Verdict (2026-12-09, sau Run H): không reproduce được toàn bộ Table 2 trên REUTERS** bằng bất kỳ cấu hình nào đã thử.
- 90 seed mini-batch: 0/90 đạt cả ACC và NMI. 120 seed full-batch: 1/120 (seed 138, nơi fused = View1). 270 checkpoint early-stopping: 0. Output-average 20 seed / 391 checkpoint: 0.
- Run H (View2 cỡ DEKM, 10 seed, mô hình post_skip): View2 tăng lên 0.52/0.31 (tối đa 0.57/0.43), tốt hơn 0.46/0.17 trước đó nhưng vẫn dưới paper (0.65/0.51). Fused chỉ hơn View1 ở 2/10 seed (+0.002), có seed còn kém hơn (-0.03). 0/10 seed đạt hàng Fused. Dạng bottleneck: View2 0.43/0.11, 0/10.
- Hàng Fused (0.7813/0.6141) chỉ đạt qua seed đuôi 138 (0.8332/0.6266), và đó là hiệu quả của View1, không phải fusion.
- Mẫu paper (View2 ≈ 0.65/0.51, fused > View1 ≈ +0.017 ACC) không xuất hiện ở bất kỳ cấu hình nào. Tiêu chí "số paper nằm trong phân phối theo seed" cũng chỉ đúng cho hàng Fused ở đuôi phân phối.
- Fusion cân bằng thang đo trên latent của H (20 run, trọng số View1 0.0-1.0 bước 0.1, average và concat, chọn bằng nhãn nên là trần): 0/440 điểm đạt Fused 0.7813/0.6141 cùng lúc. NMI tốt nhất 0.610 (ACC 0.818, seed 46), ACC tốt nhất 0.831 (NMI 0.597, seed 47). Vậy chỉnh cách fusion cũng không cứu được hàng Fused trên các latent này. File: `pool_h/fusion_weight_sweep.json`.
- Hướng "View2 huấn luyện giống View1 (cùng init, loss, lịch)": đã được phủ bởi các lần chạy có sẵn, không cần run mới. View2 độc lập kiểu DEKM (View1 đóng băng + View2 pretrain riêng): 20 seed, View2 tốt nhất 0.5697/0.4537; stem rộng 256: View2 0.7251/0.5341 (seed 42, khớp dòng View2 của paper) nhưng fused vẫn 0.591 NMI; Run H: View2 cỡ DEKM 0.52/0.31. Khi View2 mạnh, fused vẫn không vượt View1, nên không còn hướng nào chưa thử mà có cơ sở để kỳ vọng.
- Run cuối (2026-12-09, `vandatzz/mvdec-dekm-plain-autoencoder-view2`, commit `e6404d0`, 20 seed): View2 là autoencoder DEKM không skip, huấn luyện chung như View1. **View2 đạt dòng View2 của paper ở 3/20 seed** (View2 trung bình 0.677/0.447, cao nhất 0.811/0.554; paper 0.6501/0.5129). Nhưng cả hai view cùng yếu đi (View1 trung bình 0.673/0.439), fused ≈ View1 ≈ View2 (fused trung bình 0.673/0.439, cao nhất 0.813/0.555), fused hơn View1 ở 10/20 seed với mức không đáng kể (±0.01), **0/20 seed đạt hàng Fused**. Vậy hai view mạnh ngang nhau cũng không tạo ra mẫu "fused > cả hai" của paper. Bằng chứng: `pool_pa/`.
- **RCV1 (2026-12-09, `datnguyends/mvdec-rcv1-view2-arms`, commit `d9d9d20`, seed 42-46): hàng Fused của paper đạt được.** Run A fused trung bình 0.7157 / 0.5188 (paper 0.7193 / 0.4885): NMI vượt paper ở 5/5 seed, cả ACC lẫn NMI ở 2/5 seed (43, 45; seed 45: 0.7769 / 0.5476). Nhưng fused = View1 ở 5/5 seed, và View1 của mình (0.7156 / 0.5186) cao hơn hẳn dòng View1 của paper (0.6212 / 0.3598, chép từ DEKM_F). View2 Run A yếu (0.37 / 0.11). Vậy đạt số Fused nhưng không có lợi ích fusion. Bằng chứng: `docs/audit_evidence/mvdec_rcv1_2026-12-09/`.
- **Run A chạy lại từ đầu, 3 dataset (2026-12-10, `datnguyends/mvdec-run-a-three-datasets`, commit `d9d9d20`, seed 42-44).** Run A là MvDEC chính thức cho paper FPMax. Kernel bị Kaggle cắt ở trần 12h nên có 8/9 run: 20NEWS seed 44 mới refine 700/1400 vòng. Mỗi seed 20NEWS mất 4-5h, REUTERS và RCV1 khoảng 6 phút. Fused ACC / NMI trung bình:
  - REUTERS 0.7536 / 0.5488 (paper 0.7813 / 0.6141). Seed 42 trùng lần chạy cũ; seed 43 có NMI thấp (0.468).
  - RCV1 0.7000 / 0.5076 (paper 0.7193 / 0.4885). NMI vượt paper ở 3/3 seed.
  - 20NEWS (2 seed) 0.2260 / 0.2098, **thấp hơn cả View1 (0.4048 / 0.3870) lẫn View2 (0.2948 / 0.2545)**.
  - Nguyên nhân 20NEWS (không phải bug: fused đúng bằng `(h1 + h2) / 2`): trên REUTERS và RCV1, độ trải latent của View2 chỉ bằng 0.04-0.06 lần View1, nên trung bình gần như bằng View1. Trên 20NEWS latent View1 co nhỏ (độ trải 0.08-0.12, các dataset khác 0.45-0.66), View2 bằng 0.55-0.77 lần View1. Hai latent 10 chiều có trục không liên quan nhau, cộng theo từng toạ độ làm hỏng cấu trúc của cả hai. Phân cụm lại cùng latent với trọng số View1 0.9 / View2 0.1 cho lại đúng số của View1 (seed 42: 0.387 / 0.371). Trừ trung bình của View2 không đổi kết quả.
  - Hệ quả: phép trung bình Eq. 4 chỉ "an toàn" khi View2 nhỏ tới mức không đóng góp gì.
  - Vì sao View1 co nhỏ trên 20NEWS (từ `training_log.csv`, eigenvalue lớn nhất của không gian fused mỗi vòng refine):
    - Latent co lại ở mọi dataset, vì loss refine được lợi khi thu nhỏ latent. REUTERS và RCV1 dừng sau 17-19 vòng (số điểm đổi cụm dưới ngưỡng 1%), khi eigenvalue đã giảm khoảng 40 lần (REUTERS seed 42: 576 → 13).
    - 20NEWS không bao giờ xuống dưới ngưỡng, nên chạy hết 1400 vòng (vì vậy mất 4-5h mỗi seed), eigenvalue giảm khoảng 1000 lần (488 → 0.5). Số điểm đổi cụm thấp nhất là 295/18846 (1.6%, ngưỡng là 188), sau đó lại tăng lên 2000-3500 khi latent tiếp tục co.
    - DEKM đơn trên 20NEWS (`output/dekm_runs/20news/dekm_2021_.../seed_42`) cũng co (2503 → 8.8) nhưng dừng ở vòng 61 vì số điểm đổi cụm xuống dưới 1%.
    - Suy luận (không có latent theo từng vòng để kiểm chứng): khi View1 co tới cỡ View2, không gian fused bị View2 chi phối dần, gán cụm dao động, nên không hội tụ và View1 co tiếp. Đây là vòng lặp tự củng cố, chỉ xảy ra khi bộ dữ liệu không hội tụ đủ nhanh (20NEWS có 20 cụm).
    - Hướng sửa: giới hạn số vòng refine gần mức DEKM (khoảng 60), hoặc chuẩn hoá thang đo từng view trước khi lấy trung bình. Cả hai đều lệch khỏi mô tả của paper.
  - **Đã chạy hướng giới hạn 60 vòng (2026-12-10, protocol `mvdec_2025_view2_direct_23_split_cap60_windows_v1`, commit `cf44fe1`, Modal T4, seed 42-44, `scripts/modal_run_mvdec.py`): fused hồi phục.** Fused trung bình 0.4106 / 0.4305 (Run A gốc 0.2260 / 0.2098; paper 0.4163 / 0.4543). View1 0.4110 / 0.4301 (paper 0.4120 / 0.4376), View2 0.2294 / 0.2117. Latent View2 chỉ còn bằng 0.08 lần View1, nên fused lại bằng View1 ở 3/3 seed, giống REUTERS và RCV1. Seed 42 vượt ACC paper (0.4259) nhưng NMI vẫn dưới (0.4365); 0/3 seed đạt cả hai. Ở vòng 60, số điểm đổi cụm là 184-309, sát ngưỡng dừng 188. Mỗi seed mất khoảng 22 phút trên T4. Bằng chứng: `docs/audit_evidence/mvdec_run_a_cap60_20news_2026-12-10/per_seed.csv`; output đầy đủ ở `artifacts/modal_out/run_a_cap60_20news/` (git-ignored).
  - Bằng chứng: `docs/audit_evidence/mvdec_run_a_2026-12-10/` (`per_seed.csv`, `fusion_reweight_20news.txt`; `logs/` chỉ có ở máy, bị git-ignore). Output đầy đủ (artifact, weights, log): `artifacts/kaggle_out/run_a_three_datasets/` (git-ignored).
- Bằng chứng gộp: `docs/audit_evidence/mvdec_reuters_2026-12-08/` (pool_f, pool_t, pool_g, pool_h và raw).
- Bản H trên `vandatzz` là bản trùng, không cần chờ.

## 2. Bằng chứng (đã kiểm tra ngày 2026-12-07)

| # | Sự thật | Nguồn |
|---|---|---|
| 1 | Hàng View1 của Table 2 trùng từng chữ số với hàng DEKM_F trong Table III của paper DEKM 2021, ở cả 3 dataset. Tác giả không tự đo View1. | Hai PDF trong `docs/`; MvDEC Sec. 4.1 nói baseline lấy từ paper gốc |
| 2 | So "fused 61.41 > View1 59.99" là so một lần chạy tốt nhất với trung bình 3 lần của nhóm khác. Chênh +1.7 ACC / +1.4 NMI nằm trong dao động seed của DEKM_F (std khoảng 3.5 / 1.4 điểm). | `DEKM_CANONICAL_BASELINE.md` |
| 3 | Trong mọi thí nghiệm, fused gần bằng View1, vì latent View2 nhỏ hơn View1 khoảng 12 lần. | `MVDEC_HYPOTHESIS_TESTS_2026-10-24.md`, `MVDEC_DEKM_CROSS_PAPER_ANALYSIS_2026-10-16.md` |
| 4 | Fig. 2 là ảnh Keras `plot_model`, tức sơ đồ code thật. View1 giống hệt `model_conv` của DEKM release (output `Concatenate([h(10), y(d)])`). View2 là U-Net dense 64-128-256-512-1024, 4 skip, kết thúc bằng **một** `Dense(10 + d, linear)`. Hai output nối thành 2(10 + d). | PDF trang 6; khớp `model_view2` với `VIEW2_DIRECT_JOINT_HEAD_ARCHITECTURE_ID`, b = 64 |
| 5 | Eq. 5-11 là văn mô tả, không phải code. L3 = Tr(VᵀS_wV) = Tr(S_w) = L2 khi V trực giao. Chạy Eq. 11 đúng nghĩa đen thì sụp (NMI ≤ 0.014). | `research_notes/2026-12-05-mvdec-sec5-data-crosscheck.md` (protocol sweep) |
| 6 | "Single view" là mô hình chạy riêng: Table 5 có cột DEKM và cột "Proposed single-view method" tách nhau. | PDF trang 14 |
| 7 | Dữ liệu không phải vấn đề: file REUTERS tác giả gửi trùng byte với DEKM release. File lưu ở chuẩn (1/d)‖x‖² = 1; code DEKM chia tiếp về norm 1. | `research_notes/2026-12-05-mvdec-author-data-received.md` |
| 8 | Lỗi khác trong paper: Table 1 ghi REUTERS-10K có 210 mẫu; text trỏ "Eq. (6)" cho phép trung bình (đúng là Eq. 4); "smallest eigenvalue" mâu thuẫn với "last dimension". | PDF trang 6, 8 |

Số theo seed trên embedding đã lưu (`output/dekm_f_bundles`, `output/dekm_bundles`; KMeans n_init=20,
random_state=0, nên lệch nhẹ so với số trong manifest gốc):

| REUTERS | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| DEKM_F | 0.738 / 0.559 | 0.760 / 0.582 | 0.746 / 0.577 |
| DEKM | 0.759 / 0.592 | 0.810 / 0.600 | 0.746 / 0.581 |

## 3. Đã làm (đừng làm lại)

Chi tiết từng thí nghiệm nằm ở `MVDEC_HYPOTHESIS_TESTS_2026-10-24.md` và
`research_notes/2026-12-05-mvdec-sec5-data-crosscheck.md`.

- DEKM / DEKM_F baseline: đã reproduce, đóng băng.
- 50 seed của mô hình joint từ đầu (S2): fused NMI cao nhất 0.5765.
- Chọn checkpoint tốt nhất bằng nhãn, chọn seed tốt nhất, đổi cách tính NMI, purity: không đạt.
- Fusion: Eq. 4 average, concat, L2-concat, RMS-average, trọng số chọn bằng nhãn: trần NMI 0.594.
- View1 đóng băng (DEKM_F seed 42) + View2 nhiều biến thể: fused ≈ View1 (0.7557 / 0.5932).
- View2 độc lập với bottleneck 10D sau skip, 20 seed: View2 tốt nhất 0.5697 / 0.4537.
- View2 stem rộng 256: View2 0.7251 / 0.5341 (seed 42), fused vẫn 0.591.
- Eq. 11 nghĩa đen, mini-batch, đổi eigen direction, bỏ / giảm L1, chuẩn hoá input theo text,
  số mẫu theo Table 1, resample REUTERS: không đạt.
- Kiến trúc Fig. 2 nghĩa đen + vòng lặp DEKM release (`mvdec_2025_view2_direct_23_split_v1`),
  **chỉ seed 42**: View1 0.7592 / 0.6001, View2 0.3777 / 0.0976, fused 0.7592 / 0.6001.
  Đây là fused NMI cao nhất từng có.
- Xin code tác giả: bị từ chối (proprietary), chỉ nhận được data. Câu hỏi "View1 frozen hay joint"
  đã soạn ngày 2026-12-05 (`research_notes/2026-12-05-mvdec-method-question-email.md`); repo chưa ghi
  nhận thư trả lời nào.

## 4. Chưa làm

| Việc | Ghi chú |
|---|---|
| Run B: U-Net Fig. 2 head chạy độc lập, seed 42-51 | Xong 05:28 ngày 2026-12-08 trên `datnguyends/mvdec-figure2-head-view2`; kết quả ở "Kết quả Run B" |
| Run C: Run A thêm seed 52-91 | Xong 22:14 ngày 2026-12-07 trên `datnguyends/mvdec-figure2-head-fused-s52-91`; kết quả gộp ở "Kết quả Run C" |
| Run E: Run A thêm seed 92-131 | Xong sáng 2026-12-08 trên `vandatzz/mvdec-figure2-head-fused-s92-131`; notebook `notebooks/mvdec_2025_figure2_head_fused_reuters_seeds92_131_kaggle.ipynb`; kết quả gộp ở "Kết quả Run E" |
| Nhiều seed cho DEKM_F đứng riêng (hơn 3 seed) | Cần để biết đuôi phân phối có chạm 0.78 / 0.61 không |
| 20NEWS seed 44 của Run A (1400 vòng) | Bị cắt ở trần 12h. Không cần chạy lại: bản giới hạn 60 vòng đã có đủ 3 seed (xem mục 1) |
| Bản 20NEWS cho paper FPMax | **Đã chọn (2026-12-10): bản giới hạn 60 vòng**, gần paper nhất. Trong bài phải ghi rõ đã giới hạn số vòng refine |
| Air-pollution (Sec. 5, Table 4-5) | CSV tác giả gửi đúng schema 3765 × 13 nhưng không ra được số của paper; cần dựng lại pipeline địa lý |

## 5. Hai run trên Kaggle (2026-12-07): cả A và B đã xong

- Run A: kernel `vandatzz/mvdec-figure2-head-fused` (version 1, T4), commit `848c12d`. **Xong.**
- Run B: kernel `vandatzz/mvdec-figure2-head-view2` (version 2, T4), commit `3341661`. **Xong**, kết quả ở mục "Kết quả Run B" bên dưới (lần chạy lại này cho số trùng với lần chạy trước).
- Xem trạng thái: `kaggle kernels status <kernel>`; tải kết quả: `kaggle kernels output <kernel> -p <thư mục>`.

### Kết quả Run A (REUTERS, seed 42-51, ACC / NMI)

| | mean | std | min | max | paper |
|---|---|---|---|---|---|
| fused ACC | 0.7583 | 0.0228 | 0.7117 | 0.8037 | 0.7813 |
| fused NMI | 0.5569 | 0.0483 | 0.4685 | 0.6053 | 0.6141 |
| View2 ACC (trong mô hình fused) | 0.4270 | 0.0576 | 0.3299 | 0.5129 | 0.6501 |
| View2 NMI (trong mô hình fused) | 0.1438 | 0.0480 | 0.0799 | 0.2222 | 0.5129 |

- Fused bằng View1 ở cả 10 seed (lệch tối đa 0.0004): View2 không đóng góp.
- Không seed nào đạt cả ACC lẫn NMI của paper (0/10).
- ACC của paper nằm trong khoảng min-max; NMI của paper cao hơn max 0.0088. Tiêu chí ở mục 1 vì vậy
  **mới đạt một nửa**: gần nhưng chưa reproduce được hàng fused.
- Output tải về: `artifacts/kaggle_out/fused/` (git-ignored).

Cả hai chạy trên Kaggle GPU, REUTERS, seed 42-51, mỗi notebook in bảng theo seed, mean / std / min / max
và số seed đạt cả ACC lẫn NMI của paper.

**Run A — hàng fused.**
`notebooks/mvdec_2025_figure2_head_fused_reuters_seeds42_51_kaggle.ipynb`
- Protocol có sẵn `mvdec_2025_view2_direct_23_split_v1`, commit `848c12d` (đã push). Không cần sửa code.
- Kaggle: GPU, internet, không cần dataset. Khoảng 6 phút mỗi seed.
- Cách đọc: nếu 0.7813 / 0.6141 nằm trong khoảng min-max của fused thì giả thuyết ở mục 1 đứng vững.
  Nếu max NMI vẫn dưới khoảng 0.60 thì giả thuyết yếu đi, thử hai biến thể ở mục 4.

**Run B — hàng View2.**
`notebooks/mvdec_2025_figure2_head_single_view2_reuters_seeds42_51_kaggle.ipynb`
- Protocol mới `mvdec_2025_frozen_dekm_f_s42_view1_independent_dekm_figure2_head_view2_seed_sweep_release_l2_v1`:
  giống `INDEPENDENT_DEKM_VIEW2_SEED_SWEEP_PROTOCOL`, chỉ đổi View2 sang head của Fig. 2.
- Code đã commit + push (`3341661`), notebook đã ghim commit này.
- Kaggle: GPU, internet, dataset `vandatzz/dekmf-s42-checkpoint`.
- Cách đọc: chỉ nhìn cột `view2_*`. View1 luôn là checkpoint seed 42 nên cột fused không phải mục tiêu.
- Lưu ý: với head này, latent View2 không nhận gradient trong pretraining (nó là phép chiếu tuyến tính
  ngẫu nhiên của lớp ẩn cuối). Kết quả chưa đoán được.

Code đã sửa cho Run B (commit `3341661`):
- `src/pipeline/mvdec_contract.py`: ID mới, thêm vào `INDEPENDENT_DEKM_VIEW2_PROTOCOL_IDS` và
  `SEED42_CHECKPOINT_SEED_SWEEP_PROTOCOL_IDS`.
- `src/representation_learning/MVDEC_dense.py`: định nghĩa protocol, đăng ký, tên method;
  `view2_representation_trainable_variables` nay chấp nhận model không có lớp `view2_reconstruction`.
- `src/pipeline/data.py`: kiến trúc và method cho loader.
- `tests/test_mvdec_contract.py`, `tests/test_mvdec_independent_view2.py`: test mới.

Đã kiểm: 199 test pass (`test_mvdec_independent_view2`, `test_mvdec_contract`, `test_mvdec_architecture`,
`test_data`, `test_mvdec_preprocessing`); cú pháp hai notebook; regex đọc kết quả khớp log thật của seed 42.
**Chưa kiểm:** chưa chạy thử protocol mới từ đầu đến cuối (cần checkpoint View1 và GPU).

### Run C và Run D (chuẩn bị 2026-12-07, chưa chạy)

Mục tiêu: hàng fused của Table 2 nằm trong phân phối theo seed của mô hình Fig. 2 (tiêu chí ở mục 1).
Cả hai notebook copy kết quả từng seed sang `/kaggle/working` ngay khi seed xong, và in số seed đạt cả
ACC lẫn NMI của paper cùng số seed có fused NMI cách View1 dưới 0.001.

**Run C — thêm 40 seed cho Run A.**
`notebooks/mvdec_2025_figure2_head_fused_reuters_seeds52_91_kaggle.ipynb`
- Protocol `mvdec_2025_view2_direct_23_split_v1`, ghim cùng commit `848c12d` với Run A. Không cần sửa code.
- Kaggle: GPU, internet, không cần dataset. Khoảng 4 giờ (40 × 6 phút).
- Kernel `vandatzz/mvdec-figure2-head-fused-s52-91` (private), đẩy từ `artifacts/kaggle_push/mvdec-figure2-head-fused-s52-91/`.
  Tải kết quả: `kaggle kernels output vandatzz/mvdec-figure2-head-fused-s52-91 -p artifacts/kaggle_out/fused-s52-91`.
- Cách đọc: một seed đạt 0.7813 / 0.6141 cùng lúc thì hàng fused nằm trong phân phối của Run A.

**Run D — Run A bỏ L1, và Run A full-batch.**
`notebooks/mvdec_2025_figure2_head_no_l1_full_batch_reuters_seeds42_51_kaggle.ipynb`
- `mvdec_2025_view2_direct_23_split_no_l1_v1`: Run A với trọng số L1 = 0 khi refinement (DEKM bỏ decoder).
- `mvdec_2025_view2_direct_23_split_full_batch_v1`: Run A refine bằng batch toàn bộ dữ liệu (kiểu DEKM_F).
- Mỗi protocol chỉ khác Run A đúng một thiết lập; test
  `test_direct_joint_head_no_l1_and_full_batch_change_one_setting` kiểm điều này.
- `PINNED_COMMIT` đang là chỗ trống: commit + push code rồi điền hash trước khi chạy.
- Cách đọc: biến thể nào làm fused khác View1 (cột cuối) thì View2 bắt đầu đóng góp; so max fused với
  Run A.

Code cho Run D:
- `src/pipeline/mvdec_contract.py`: hai ID mới.
- `src/representation_learning/MVDEC_dense.py`: hai protocol (dựng từ `PUBLIC_DIRECT_JOINT_HEAD_PROTOCOL`),
  đăng ký, tên method.
- `tests/test_mvdec_preprocessing.py`: test mới.
- Không thêm vào loader `src/pipeline/data.py`: loader đó kiểm chặt trọng số L1 = 1 và batch 256 cho họ
  protocol này, còn notebook đọc kết quả từ log. Nếu cần audit local các artifact Run D thì phải mở rộng loader.

Đã kiểm: 200 test pass (`test_mvdec_preprocessing`, `test_mvdec_independent_view2`, `test_mvdec_contract`,
`test_mvdec_architecture`, `test_data`); mọi cell code của hai notebook biên dịch được; cell tổng hợp chạy
trên log thật của Run A cho đúng số ở mục 5. **Chưa kiểm:** chưa chạy hai protocol mới trên GPU.

### Kết quả Run D (xong 2026-12-07, kernel `vandatzz/mvdec-figure2-head-no-l1-full-batch`)

REUTERS, seed 42-51, commit `ceaf321`. Output: `artifacts/kaggle_out/no-l1-full-batch/` (git-ignored).

| Nhánh | fused ACC mean / max | fused NMI mean / max | View2 ACC / NMI mean | Đạt cả 0.7813 / 0.6141 | fused NMI cách View1 < 0.001 |
|---|---|---|---|---|---|
| Run A (gốc) | 0.7583 / 0.8037 | 0.5569 / 0.6053 | 0.4270 / 0.1438 | 0/10 | 10/10 |
| Bỏ L1 (`..._no_l1_v1`) | 0.7582 / 0.8010 | 0.5573 / 0.6095 | 0.4382 / 0.1454 | 0/10 | 10/10 |
| Full-batch (`..._full_batch_v1`) | 0.7527 / 0.8121 | 0.5603 / 0.6139 | 0.4373 / 0.1526 | 0/10 | 10/10 |

- Cả hai thay đổi đều không làm View2 đóng góp: fused vẫn bằng View1 ở 20/20 seed.
- View2 trong mô hình joint vẫn yếu (NMI khoảng 0.15, paper 0.5129). Bỏ L1 hay đổi batch không phải chỗ tắc.
- Phân phối fused của ba nhánh gần như trùng nhau, nên chúng là cùng một mô hình về mặt kết quả.
- Lưu ý vận hành: Kaggle nay mount dataset ở `/kaggle/input/datasets/<owner>/<slug>`; notebook Run B tìm bằng `rglob` nên không ảnh hưởng.

### Kết quả Run B (xong 2026-12-08: View1 = DEKM_F seed 42 đóng băng, View2 Fig. 2 head train độc lập, seed 42-51)

| Dòng | ACC mean ± std / max | NMI mean ± std / max | Paper (ACC / NMI) |
|---|---|---|---|
| View1 (đóng băng) | 0.7557 / 0.7557 | 0.5932 / 0.5932 | 0.7642 / 0.5999 |
| View2 | 0.4304 ± 0.0507 / 0.5004 | 0.1472 ± 0.0579 / 0.2162 | 0.6501 / 0.5129 |
| Fused | 0.7557 ± 0.0001 / 0.7558 | 0.5931 ± 0.0002 / 0.5933 | 0.7813 / 0.6141 |

- View2 train độc lập vẫn yếu như trong mô hình joint (NMI 0.15 so với 0.15 ở Run A/C). Vậy View2 yếu là do chính kiến trúc View2 theo Fig. 2, không phải do train joint hay do View1 lấn át.
- Fused vẫn bằng View1 ở 10/10 seed (|ΔNMI| ≤ 0.0005): View2 yếu thì phép trung bình Eq. 4 không đổi được cụm của View1.

### Kết quả Run C (xong 2026-12-07, gộp với Run A: 50 seed, 42-91)

| Dòng | ACC mean ± std / max | NMI mean ± std / max | Paper (ACC / NMI) | Seed đạt cả hai |
|---|---|---|---|---|
| View1 | 0.7547 ± 0.0163 / 0.8039 | 0.5780 ± 0.0310 / 0.6131 | 0.7642 / 0.5999 | 2/50 (seed 72, 81) |
| View2 | 0.4393 ± 0.0618 / 0.5673 | 0.1567 ± 0.0539 / 0.3041 | 0.6501 / 0.5129 | 0/50 |
| Fused | 0.7548 ± 0.0162 / 0.8037 | 0.5780 ± 0.0309 / 0.6131 | 0.7813 / 0.6141 | 0/50 |

- Fused bằng View1 (|ΔNMI| < 0.001) ở 49/50 seed.
- Seed tốt nhất (72) đạt fused 0.7658 / 0.6131: NMI chỉ thiếu 0.001, nhưng ACC thiếu 0.016. Có 1 seed đạt ACC fused, 0 seed đạt NMI fused.
- Dòng View1 của paper nằm trong phân phối (2/50 seed đạt cả hai), khớp câu paper rằng View1 "giống DEKM_F".
- Dòng View2 của paper nằm ngoài hẳn phân phối: max NMI 0.30 so với 0.51.
- Dòng Fused của paper nằm ở mép trên của phân phối nhưng chưa seed nào đạt. Vì fused ≈ View1, muốn đạt dòng Fused thì cần View2 đóng góp thật, điều mô hình đúng Fig. 2 không làm được.

### Kết quả Run E (xong 2026-12-08, gộp Run A + C + E: 90 seed, 42-131)

Chỉ tải `per_seed_metrics.csv` và log về `artifacts/kaggle_out/fused-s92-131/` (chưa tải weight).

| Dòng | ACC mean ± std / max | NMI mean ± std / max | Paper (ACC / NMI) | Đạt ACC | Đạt NMI | Đạt cả hai |
|---|---|---|---|---|---|---|
| View1 | 0.7541 ± 0.0163 / 0.8147 | 0.5781 ± 0.0278 / 0.6174 | 0.7642 / 0.5999 | 10 | 19 | 6/90 |
| View2 | 0.4501 ± 0.0624 / 0.5673 | 0.1644 ± 0.0569 / 0.3062 | 0.6501 / 0.5129 | 0 | 0 | 0/90 |
| Fused | 0.7541 ± 0.0163 / 0.8146 | 0.5782 ± 0.0277 / 0.6173 | 0.7813 / 0.6141 | 2 (seed 51, 96) | 2 (seed 95, 124) | 0/90 |

- Fused bằng View1 (|ΔNMI| < 0.001) ở 89/90 seed.
- Từng chỉ số của dòng Fused nay đều nằm trong khoảng min-max, nhưng chưa seed nào đạt cả hai cùng lúc.
  Seed gần nhất: 124, fused 0.7724 / 0.6173 (NMI vượt, ACC thiếu 0.0089).
- Hai seed ACC cao (51: 0.8037 / 0.5589, 96: 0.8146 / 0.5843) có NMI thấp; hai seed NMI cao có ACC khoảng 0.77.
  Tương quan ACC-NMI theo seed là 0.62. Khoảng cách Mahalanobis của điểm paper tới tâm đám mây là 1.7
  (13/90 seed nằm xa tâm hơn), nên điểm paper nằm trong đám mây, ở góc trên phải.
- Nhánh full-batch của Run D (chỉ 10 seed) có seed 48 đạt 0.7760 / 0.6139: gần điểm paper nhất trong mọi run.

## 6. Bản đồ kịch bản (2026-12-08)

| Kịch bản | Trạng thái |
|---|---|
| Dòng View1 chép từ paper DEKM (trung bình 3 lần chạy của nhóm khác) | Đã xác nhận, cả 3 dataset |
| Số mẫu ở Table 1 (210, 2000) là lỗi in | Đã xác nhận: 78.13% của 210 và 41.63% của 2000 không phải số nguyên mẫu; chạy thử 210 mẫu cũng không ra |
| Fused = lần chạy tốt nhất, ACC và NMI lấy từ hai lần chạy khác nhau | Khớp ở 90 seed (max 0.8146 / 0.6173) |
| Fused = lần chạy tốt nhất, ACC và NMI cùng một lần chạy | Chưa đạt: 0/90, gần nhất thiếu 0.9 điểm ACC |
| Fused = checkpoint tốt nhất chọn bằng nhãn trong lúc train | Chưa thử trên mô hình Fig. 2 head (mới thử trên S2: chỉ lệch vài phần mười điểm) |
| Fused nhánh full-batch, nhiều seed hơn | Chưa thử quá 10 seed |
| View2 theo đúng Fig. 2 cho ra dòng View2 của paper | Bác bỏ: 0/90, max NMI 0.31 so với 0.51. Fig. 2 là ví dụ cho dữ liệu air-pollution 13 chiều |
| View2 cho text có kiến trúc khác Fig. 2 (bottleneck thật, lớp rộng) | Đạt dòng View2 theo từng seed ở vài biến thể, nhưng fused vẫn bằng View1 |
| Fusion có cân bằng thang đo hai view (RMS, z-score) | Hậu kiểm một lần (seed 42): 0.8232 / 0.6084. Cân bằng ngay khi train (`..._l2norm_average_v1`, seed 42) thì hỏng: 0.5334 / 0.3302. Không có trong paper |
| Loss tái tạo tính trên trung bình hai output (đọc Fig. 1 theo nghĩa đen) | Code xong 2026-12-08, chưa chạy (xem "Kịch bản output-average"); hậu kiểm K-Means trên output trung bình cho 0.5473 / 0.4351 |
| Dữ liệu, chuẩn hoá input, cách tính NMI, purity, Eq. 11 nghĩa đen, bỏ L1, concat | Đã bác bỏ (mục 3 và `MVDEC_HYPOTHESIS_TESTS_2026-10-24.md`) |

### Run F và Run T (đẩy lên Kaggle 2026-12-08 khoảng 10:30, chưa có kết quả)

Cả bốn kernel ghim commit `ceaf321` (không sửa code) và bật `MVDEC_LABEL_TRAJECTORY_LOG`, nên mỗi seed có thêm
ACC / NMI ở từng lần refresh K-Means (`trajectory/*.jsonl`, `trajectory_summary.csv`).

| Run | Kernel | Nội dung |
|---|---|---|
| F1 | `datnguyends/mvdec-figure2-head-full-batch-s52-91` | Nhánh full-batch, seed 52-91 |
| F2 | `vandatzz/mvdec-figure2-head-full-batch-s92-131` | Nhánh full-batch, seed 92-131 |
| F3 | `datnguyends/mvdec-figure2-head-full-batch-s132-171` | Nhánh full-batch, seed 132-171 |
| T | `vandatzz/mvdec-figure2-head-trajectory-top` | Chạy lại các seed gần paper nhất: Run A (124, 95, 72, 74, 60, 71, 48, 121, 111, 117, 96, 51), bỏ L1 (48, 42), full-batch (48) |

- Notebook: `notebooks/mvdec_2025_figure2_head_full_batch_reuters_seeds{52_91,92_131,132_171}_kaggle.ipynb` và
  `notebooks/mvdec_2025_figure2_head_trajectory_top_seeds_reuters_kaggle.ipynb`.
- Tải kết quả (không tải weight): `kaggle kernels output <kernel> -p artifacts/kaggle_out/<slug> --file-pattern '\.(csv|log|jsonl)$'`.
- Cách đọc: một seed (F) hoặc một checkpoint (F, T) đạt fused 0.7813 / 0.6141 cùng lúc thì dòng Fused nằm trong
  phân phối của mô hình. Nếu 130 seed full-batch và 90 seed mini-batch đều không đạt thì kết luận là dòng Fused
  chỉ khớp theo từng chỉ số.

**Kết quả Run T (xong 2026-12-08 13:08):** 15 seed, 270 checkpoint. **0/270 checkpoint đạt cả hai**, 0/15 seed
có checkpoint nào đạt. 32 checkpoint đạt ACC, 11 checkpoint đạt NMI, nhưng không cái nào đạt cả hai. Gần nhất là
full-batch seed 48, bước 120: 0.7761 / 0.6137 (thiếu ACC 0.0052). Run A seed 124 chạm NMI 0.6199 nhưng ACC tối đa
0.7732. Seed 51 / 96 có ACC 0.81 nhưng NMI ≤ 0.586. Vậy chọn checkpoint sớm (early stop) cũng không cho ra dòng
Fused. File: `artifacts/kaggle_out/mvdec-figure2-head-trajectory-top/.../trajectory_checkpoints.csv`.

### Kịch bản output-average (Run G: code commit `4ec495b`; chờ slot GPU trên Kaggle, chưa có kết quả)

Ý tưởng: Fig. 1 và Sec. 3.2 nói lấy trung bình "outputs" của hai model. Nếu tác giả lấy trung bình cả vector
`[latent, reconstruction]` của hai view rồi giữ nguyên loss của code DEKM, thì loss tái tạo tính trên
reconstruction trung bình và hai view pretrain chung trong một model. Đây là cách sửa ít dòng nhất từ code DEKM.
Eq. 5 thì ghi mỗi view một loss riêng, nên đây là chỗ text và công thức mâu thuẫn.

- `mvdec_2025_view2_direct_23_split_output_average_v1`: Run A, đổi đúng một thiết lập (`reconstruction_target`).
- `mvdec_2025_view2_direct_23_split_output_average_no_l1_v1`: thêm bỏ L1 khi refinement (vòng lặp DEKM thuần).
- Code: `src/pipeline/mvdec_contract.py` (2 ID, 2 hằng `RECONSTRUCTION_TARGET_*`);
  `src/representation_learning/MVDEC_dense.py` (field `reconstruction_target`, `train_base_output_average`,
  nhánh trong `release_reconstruction_greedy_losses`, đăng ký protocol). Manifest của protocol cũ không đổi.
- Test mới: `tests/test_mvdec_losses.py` (loss trên output trung bình; pretrain chung lưu được weight hai view),
  `tests/test_mvdec_preprocessing.py::test_direct_joint_head_output_average_arms_change_only_reconstruction`.
- Đã kiểm: 336 test MvDEC pass trên máy local. **Chưa kiểm:** chưa chạy protocol từ đầu đến cuối (máy local
  không có file REUTERS).
- Notebook: `notebooks/mvdec_2025_figure2_head_output_average_reuters_seeds42_51_kaggle.ipynb`, seed 42-51 cho
  cả hai nhánh. Ghim commit `4ec495b`. Kernel `vandatzz/mvdec-figure2-head-output-average`; tải kết quả về
  `artifacts/kaggle_out/mvdec-figure2-head-output-average` như Run F.

**Kết quả F1+F2+F3 đủ 120 seed full-batch (F2 xong 2026-12-08 15:31): F2 không thêm seed nào đạt. Tổng vẫn 1/120
(chỉ seed 138); fused = View1 ở 120/120 seed; fused trung bình 0.752 / 0.577; View2 trung bình 0.46 / 0.17, tối
đa 0.63 / 0.36.** Đoạn dưới là số tạm khi mới có 80 seed:

**Kết quả tạm F1 + F3 (80 seed full-batch, xong 2026-12-08 khoảng 14:50):** **1/80 seed đạt cả hai:
seed 138, fused 0.8332 / 0.6266** (4 checkpoint cuối, bước 100-130, đều đạt). Nhưng đây không phải dòng Table 2:
fused = View1 (0.8334 / 0.6270, vượt xa View1 paper 0.7642 / 0.5999), View2 chỉ 0.59 / 0.35 (paper 0.6501 / 0.5129).
Paper có fused > View1 khoảng +0.017 ACC; mô hình này không bao giờ cho fused > View1. Seed 147 gần đạt: 0.7785 / 0.6239.
Trung bình fused 0.753 / 0.579, tức seed 138 là seed đuôi phân phối (khoảng 1/80).

**Kết quả Run G (xong 2026-12-08 15:00):** 2 nhánh × 10 seed (42-51). **0/20 seed và 0/391 checkpoint đạt cả
hai.** Output-average kém hơn Run A: fused NMI trung bình 0.544 (Run A khoảng 0.60), không seed nào đạt NMI 0.6141.
Gần nhất là no-L1 seed 48: 0.7753 / 0.6020. View2 vẫn chỉ khoảng 0.08-0.09 NMI, fused = View1 ở cả 20 seed.
Vậy cách hiểu "lấy trung bình output rồi tính một loss" không phải cách tác giả dùng.

### Kịch bản View2 cỡ DEKM (Run H: commit `0db3311`, đẩy lên Kaggle 13:52, đang chờ GPU)

Ý tưởng: Fig. 2 vẽ View2 cho dữ liệu air-pollution 13 chiều. Với text, dòng View2 của Table 2 gần bằng DEKM
(20NEWS 40.86 so với 41.08, RCV1 62.35 so với 62.12), nên View2 cho text có thể là U-Net cùng độ rộng DEKM
(500-500-2000, mỗi lớp encoder có một skip sang decoder) thay vì khung 64-1024 của Fig. 2.

- `mvdec_2025_view2_dekm_width_unet_bottleneck_v1`: latent nằm giữa encoder và decoder, như DEKM. Rủi ro: skip
  có thể đi vòng qua latent (bản bottleneck với khung Fig. 2 từng cho View2 NMI 0.10).
- `mvdec_2025_view2_dekm_width_unet_post_skip_v1`: latent nằm sau skip cuối, reconstruction phải đi qua latent.
  Cùng kiểu với bản stem 256 từng đạt dòng View2 ở seed 42.
- Ngoài kiến trúc View2, mọi thiết lập giống Run A. Độ rộng lấy từ `view1_filters`.
- Code: `src/pipeline/mvdec_contract.py` (2 ID kiến trúc, 2 ID protocol); `src/representation_learning/MVDEC_dense.py`
  (`dekm_width_unet_view2`, `_load_view2_weights`, 2 protocol). Không thêm vào loader `src/pipeline/data.py`
  (giống Run D; notebook đọc kết quả từ log).
- Test mới: `tests/test_mvdec_architecture.py::test_dekm_width_view2_mirrors_view1_with_skips`,
  `tests/test_mvdec_preprocessing.py::test_dekm_width_view2_arms_change_only_view2_architecture`.
- Notebook: `notebooks/mvdec_2025_dekm_width_view2_reuters_seeds42_51_kaggle.ipynb` (kernel dự kiến
  `datnguyends/mvdec-dekm-width-view2`), seed 42-51 cho cả hai nhánh. Ghim commit `0db3311`; chờ slot GPU.
- Hạn chế: đây là suy đoán từ số liệu, paper không mô tả kiến trúc này. Nếu khớp thì chỉ là một cách dựng cho ra
  số gần paper, không chứng minh tác giả đã làm vậy. Lần thử stem 256 (View1 đóng băng, seed 42) đã đạt dòng
  View2 nhưng fused vẫn 0.591, nên khả năng fused đạt paper không cao.

### Script gộp số (2026-12-08)

`scripts/mvdec_table2_seed_pool.py` (logic ở `src/pipeline/mvdec_seed_pool.py`, test `tests/test_mvdec_seed_pool.py`)
đọc các `per_seed_metrics.csv` và `trajectory_checkpoints.csv`, in bảng theo nhánh (mean / std / max, số seed đạt
ACC, NMI, cả hai; số seed fused bằng View1), các seed gần dòng Fused nhất, và lưu `per_seed_pooled.csv`,
`arm_summary.csv`, `trajectory_summary.csv` vào thư mục `--output`. Bằng chứng cuối sẽ lưu ở
`docs/audit_evidence/mvdec_reuters_2026-12-08/`. Chạy thử trên Run A/C/D/E cho đúng số ở trên (90 seed run_a,
0 seed đạt cả hai; gần nhất full-batch seed 48 thiếu 0.0053).

Đã kiểm: 344 test MvDEC pass (`tests/test_mvdec_*.py`, `tests/test_data.py`, `tests/test_recluster_mvdec.py`).
**Chưa kiểm:** chưa chạy hai protocol View2 cỡ DEKM từ đầu đến cuối (máy local không có file REUTERS).

## 7. Quy ước cần biết

- Chủ repo yêu cầu: không chạy run / job, không sửa code khi chưa được cho phép. Hỏi trước.
- Quy tắc chung của repo là "paper nói sao nghe vậy". Hai run trên đi theo **Fig. 2 và code DEKM** thay
  vì Eq. 11, vì text và hình mâu thuẫn và Eq. 11 nghĩa đen bị sụp. Chủ repo đã đồng ý ngày 2026-12-07.
- Mọi kết quả ở đây là `controlled_diagnostic_not_exact_paper_truth`. Không gọi là "exact reproduction".
- Không chọn seed, checkpoint hay tham số bằng nhãn rồi đưa vào protocol. Số "best" chỉ để định vị số
  của paper trong phân phối.
