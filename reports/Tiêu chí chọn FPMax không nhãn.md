# Thay silhouette tf-idf bằng tiêu chí đo được

**Tóm tắt ngắn.** Silhouette cosine trên tf-idf thô cho khoảng 0,024 với mọi cấu hình. Con số này gần 0 không phải do lỗi code. Trên dữ liệu văn bản thưa và nhiều chiều, mọi tài liệu đều "xa nhau gần như bằng nhau", nên silhouette của bất kỳ cách chia cụm nào cũng dồn về 0. Vì vậy nó không phân biệt được 153 cấu hình FP-Max. Hướng nên làm là **giữ nguyên ý tưởng "chấm điểm trong một không gian cố định, không chứa cột FP-Max"**, nhưng đổi sang thước đo nhạy hơn. Theo thứ tự ưu tiên: (1) các tiêu chí kiểu trọng tâm của Zhao–Karypis (I2/n, H2) và Cohesion Ratio trên tf-idf đã chuẩn hóa; (2) một bộ chỉ số nhỏ (silhouette, Calinski–Harabasz, G+/Tau) tính trong không gian LSA khoảng 100 chiều; (3) gộp thứ hạng của các chỉ số này; (4) độ ổn định chỉ dùng làm "cửa lọc", không dùng để chọn người thắng; (5) độ mạch lạc chủ đề (NPMI) chỉ để kiểm tra phụ. Không tài liệu nào chứng minh các tiêu chí này đúng trên REUTERS, RCV1 hay 20NEWS. Vì vậy cần một quy trình đăng ký trước: chọn tiêu chí trên REUTERS, đóng băng, rồi mới chạy trên các bộ khác. Cũng cần nói rõ: kết quả hiện có trên REUTERS cho thấy FP-Max thua baseline ở 9/10 seed. Một tiêu chí tốt hơn không đảm bảo FP-Max sẽ thắng. Kết luận "giữ baseline" cũng là một kết quả hợp lệ.

## Bối cảnh: những gì đã có và chưa có

Bảng dưới chỉ ghi những số đã thật sự có. RCV1, 20NEWS và Tiki **chưa chạy**.

| Bộ dữ liệu | Cách chọn | ACC | NMI | ARI | Ghi chú |
|---|---|---|---|---|---|
| REUTERS (không FFS) | Baseline: K-Prototypes trên DEKM | 75,4 ± 2,3 | 54,8 | 60,8 | |
| REUTERS (không FFS) | FP-Max chọn bằng silhouette tf-idf | 74,2 | 54,0 | 58,4 | thua 9/10 seed |
| RCV1, 20NEWS, Tiki | — | — | — | — | chưa chạy |

Silhouette tf-idf của cả hai cách đều khoảng 0,024. Có thêm một lưu ý về "oracle" (giới hạn trên khi được nhìn nhãn). Oracle hiện tại được tính theo từng chữ ký itemset. Thực chất đó là lần chạy tốt nhất trong số rất nhiều lần chạy, nên nó **bị thổi phồng**. Muốn so sánh công bằng, oracle nên là cấu hình có ACC trung bình qua 10 seed cao nhất. Báo cáo này dùng định nghĩa đó ở phần quy trình.

## Silhouette gần 0 vì văn bản thưa làm khoảng cách "đều nhau"

Trước hết, vài thuật ngữ. **Silhouette** của một điểm bằng (b − a)/max(a, b). Trong đó a là khoảng cách trung bình tới các điểm cùng cụm, còn b là khoảng cách trung bình tới cụm gần nhất khác. Giá trị gần 1 là tốt, gần 0 là "không rõ thuộc cụm nào". **tf-idf** là cách biểu diễn tài liệu thành một vector rất dài, mỗi chiều là một từ, và hầu hết các ô bằng 0.

Vấn đề nằm ở hình học của không gian nhiều chiều. Khi số chiều lớn, khoảng cách tới điểm gần nhất và điểm xa nhất gần như bằng nhau. Hiện tượng này gọi là **tập trung khoảng cách** ([Beyer và cộng sự, ICDT 1999](https://link.springer.com/chapter/10.1007/3-540-49257-7_15)). Ngoài ra còn hiện tượng **hub**: một số ít điểm trở thành "hàng xóm" của rất nhiều điểm khác. Đây là tính chất cố hữu của dữ liệu nhiều chiều, không phải do mẫu ([Radovanović và cộng sự, JMLR 2010](https://jmlr.org/papers/v11/radovanovic10a.html)). Hub nằm gần tâm cụm. Chúng kéo khoảng cách giữa các cụm lại gần nhau, và điều này đã được chỉ ra riêng cho silhouette ([Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)).

Bằng chứng trực tiếp nhất đến từ ví dụ phân cụm văn bản của scikit-learn trên 20 Newsgroups. Ở đó silhouette trên tf-idf thô chỉ là **0,007** dù ARI đạt 0,203. Sau khi giảm chiều bằng LSA, silhouette là **0,030** với ARI 0,317. Tài liệu nói rõ mọi giá trị đều gần 0 "vì định nghĩa của nó cần đo khoảng cách" ([scikit-learn](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)). Nghĩa là con số 0,024 của dự án nằm đúng vùng bình thường. Tệ hơn, trong thí nghiệm tổng hợp, silhouette còn *giảm* khi số chiều tăng, trong khi ARI cho thấy K-means *tốt hơn*. Hai thước đo đi ngược chiều nhau ([Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)). Trong nghiên cứu về phân cụm sâu, silhouette cosine tính trên dữ liệu thô chỉ có tương quan Spearman **0,30** với NMI (phương pháp JULE). Chỉ số Davies–Bouldin trên dữ liệu thô còn ra **−0,66**, tức là sai chiều ([Wang & Ye 2024](https://arxiv.org/html/2403.14830v1)).

Từ đây có một suy luận (chưa đo trên dữ liệu của dự án). Với khoảng 2000 tài liệu, hầu hết khoảng cách cosine nằm trong dải hẹp gần 1. Nên a ≈ b với gần như mọi tài liệu. Các cấu hình FP-Max thường chỉ đổi nhãn một phần nhỏ tài liệu. Vì vậy chênh lệch silhouette giữa các cấu hình có thể nhỏ hơn cả nhiễu giữa các lần khởi tạo K-Prototypes. Đây là lý do silhouette "không chọn được gì".

Điểm quan trọng: **cách làm hiện tại đã công bằng.** Không gian tf-idf thô không chứa cột FP-Max nào. Baseline và 153 cấu hình được chấm trên cùng tài liệu, cùng khoảng cách, chỉ khác nhãn cụm. Vấn đề không phải là thiên vị. Vấn đề là thước đo quá kém nhạy. Do đó cách sửa đúng là giữ không gian trung lập, nhưng đổi thước đo hoặc làm không gian bớt thưa.

## Năm tiêu chí xếp theo mức đáng thử

Bảng sau tóm tắt. Phần dưới giải thích từng tiêu chí, cách tính và điểm yếu.

| Hạng | Tiêu chí | Tính ở đâu | Vai trò | Cần chạy K-Prototypes mới? |
|---|---|---|---|---|
| 1 | I2/n, H2 (Zhao–Karypis), Cohesion Ratio | tf-idf chuẩn hóa L2 | Tiêu chí chính | Không, chỉ cần nhãn cụm đã có |
| 2 | Silhouette + Calinski–Harabasz + G+/Tau | LSA ~100 chiều, chuẩn hóa lại | Tiêu chí chính thay thế | Không |
| 3 | Gộp thứ hạng (Borda) của 1 và 2 | các không gian trung lập | Cách kết hợp | Không |
| 4 | Độ ổn định khi lấy mẫu con | không gian của từng cấu hình | Chỉ làm cửa lọc | Có, rất nhiều lần chạy |
| 5 | NPMI + độ đa dạng từ khóa | văn bản gốc | Kiểm tra phụ | Không |

### Hạng 1: tiêu chí trọng tâm của Zhao–Karypis và Cohesion Ratio

Ý tưởng: thay vì so từng cặp tài liệu (như silhouette), ta cộng tất cả tài liệu trong một cụm thành một vector tổng D_r. Với tài liệu đã chuẩn hóa độ dài 1, độ dài ‖D_r‖ đo cụm "chặt" đến đâu. Các tiêu chí được định nghĩa như sau ([Zhao & Karypis, TR 01-040](https://conservancy.umn.edu/handle/11299/215490)):

| Tiêu chí | Công thức | Hướng tốt |
|---|---|---|
| I2 | Σ_r ‖D_r‖ = tổng cosine của mỗi tài liệu với tâm cụm của nó | càng lớn càng tốt |
| E1 | Σ_r n_r · D_rᵀD / ‖D_r‖ (D là vector tổng cả tập) | càng nhỏ càng tốt |
| H2 | I2 / E1 (vừa chặt trong cụm, vừa tách khỏi toàn tập) | càng lớn càng tốt |

Trên 15 bộ văn bản, gồm hai bộ Reuters-21578, I2 và H2 cho lời giải tốt nhất hoặc chỉ kém tốt nhất dưới 2%. H2 cho kết quả chung tốt nhất. Tiêu chí SSE (kiểu K-means) kém hơn 19–35% về entropy ([Zhao & Karypis](https://conservancy.umn.edu/handle/11299/215490)). **Cohesion Ratio** là một biến thể đơn giản: độ tương đồng cosine trung bình trong cụm chia cho độ tương đồng trung bình của mọi cặp. Một nghiên cứu năm 2025 (chưa bình duyệt) thấy nó có tương quan với NMI cao nhất trong các chỉ số nội tại, trên sáu bộ văn bản ngắn gồm 20 Newsgroups ([Neveditsin và cộng sự 2025](https://arxiv.org/html/2511.19350)).

Cách tính rất rẻ. Gọi Xn là tf-idf đã chuẩn hóa từng dòng, M là ma trận one-hot nhãn cụm. Khi đó `Dr = M.T @ Xn`, `nr = M.sum(0)`, `D = Xn.sum(0)`. Tiếp theo `I2 = norm(Dr, axis=1).sum()`, báo cáo I2/n, và `H2 = I2/E1`. Độ tương đồng trong cụm (bỏ cặp tự thân) là (‖D_r‖² − n_r)/(n_r(n_r − 1)).

Vì sao có thể nhạy hơn silhouette? Đây là suy luận của nhóm ghi chú, chưa được trích dẫn hay đo. Các tiêu chí này gộp cả cụm thành một vector trước khi đo, nên nhiễu của từng cặp tài liệu triệt tiêu nhau.

Điểm yếu cần biết. Thứ nhất, bằng chứng của Zhao–Karypis là khi dùng các tiêu chí này làm *hàm mục tiêu để tối ưu*. Nó chưa chứng minh *giá trị* của tiêu chí tương quan với chất lượng thật giữa các cách chia khác nhau. Thứ hai, các tiêu chí này có xu hướng cho ra cụm lệch kích thước ([Zhao & Karypis](https://conservancy.umn.edu/handle/11299/215490)). Nên luôn báo kèm phân bố kích thước cụm. Thứ ba, số cụm K phải cố định giữa các cấu hình. Dự án đã đáp ứng điều này.

### Hạng 2: bộ chỉ số trong không gian LSA

**LSA** (phân tích ngữ nghĩa ẩn) nén tf-idf xuống khoảng 100 chiều bằng TruncatedSVD, rồi chuẩn hóa lại độ dài từng dòng. Không gian mới bớt thưa, nhưng vẫn không chứa cột FP-Max nào. Vì vậy nó vẫn trung lập. Trong ví dụ của scikit-learn, LSA chỉ giữ 18,4% phương sai nhưng vẫn cải thiện mọi chỉ số ngoài ([scikit-learn](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)).

Trong không gian này, nên tính một bộ nhỏ. Lý do chọn từng chỉ số:

| Chỉ số | Vì sao chọn | Nguồn |
|---|---|---|
| Silhouette (Euclid trên vector đã chuẩn hóa, tương đương cosine) | Luôn nằm trong nhóm tốt ở các benchmark lớn | [Simpson và cộng sự 2025](https://arxiv.org/html/2511.05983) |
| Calinski–Harabasz (CH) | Tốt khi K cố định; tốt hơn ở dữ liệu nhiều chiều | [Simpson và cộng sự 2025](https://arxiv.org/html/2511.05983) |
| G+ và Tau | Ít bị ảnh hưởng bởi số chiều nhất | [Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf) |

Benchmark năm 2025 so sánh 26 chỉ số nội tại trên hàng chục nghìn bộ dữ liệu tổng hợp. Khi số cụm cố định, nhóm tốt gồm Wemmert–Gancarski, WB, CH, DBCV và PBM. Davies–Bouldin và Dunn không bao giờ là lựa chọn ưu tiên. Lời khuyên chung của nghiên cứu này là dựa vào một nhóm chỉ số đáng tin, không dựa vào một chỉ số duy nhất ([Simpson và cộng sự 2025](https://arxiv.org/html/2511.05983)). Lưu ý: benchmark này không có dữ liệu văn bản. Với K cố định, WB chỉ là một phép biến đổi của CH, nên không cần tính cả hai (suy luận từ định nghĩa).

Cách tính: `silhouette_score(Z, L)` và `calinski_harabasz_score(Z, L)` có sẵn trong scikit-learn. G+ và Tau dùng thứ tự của khoảng cách, không dùng độ lớn. Với 2000 tài liệu có khoảng 2 triệu cặp. Chia các cặp thành "cùng cụm" và "khác cụm", sắp xếp nhóm "khác cụm", rồi dùng `np.searchsorted` để đếm số cặp "cùng cụm nhưng xa hơn cặp khác cụm". Không bao giờ dựng ma trận đầy đủ. Công thức G+ và Tau trong ghi chú lấy từ định nghĩa sách giáo khoa, chưa được đối chiếu lại từng dòng. Cần kiểm tra với tài liệu gói clusterCrit trước khi cài đặt.

Điểm yếu: chưa có nguồn nào chứng minh chỉ số trong không gian LSA tương quan với ARI tốt hơn chỉ số trên tf-idf thô. Ví dụ scikit-learn chỉ cho thấy *một* cách chia tốt hơn, không phải một nghiên cứu tương quan. Kết quả cũng có thể phụ thuộc số chiều LSA. Vì vậy nên thử 50, 100 và 200 chiều và kiểm tra thứ hạng có ổn định không ([Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)).

### Hạng 3: gộp thứ hạng thay vì tin một chỉ số

Mỗi chỉ số có thang đo khác nhau, nên không cộng trực tiếp được. Cách đơn giản là **Borda**: với mỗi chỉ số, xếp hạng 154 ứng viên (153 cấu hình cộng baseline), đổi dấu để "lớn là tốt", rồi lấy hạng trung bình. Trong nghiên cứu phân cụm sâu, chấm một cách chia trên *nhiều* không gian rồi lấy trung bình ("pooled") nâng tương quan Spearman của silhouette với NMI từ **0,30 lên 0,69**. Phiên bản có trọng số (ACE) đạt **0,79** ([Wang & Ye 2024](https://arxiv.org/html/2403.14830v1)). Ở đây nên gộp trên các không gian trung lập (tf-idf chuẩn hóa, LSA với vài số chiều).

Điểm yếu: chưa có nghiên cứu phân cụm sâu nào đánh giá việc gộp hạng nhiều chỉ số với ACC/NMI. Ngoài ra, thí nghiệm của Wang & Ye là trên ảnh, và các không gian của họ khác nhau do siêu tham số huấn luyện, không phải do thêm cột đặc trưng.

### Hạng 4: độ ổn định chỉ dùng làm cửa lọc

**Độ ổn định** đo xem một cấu hình có cho cùng kết quả khi dữ liệu bị xáo nhẹ hay không. Cách làm chuẩn: lấy nhiều mẫu con (ví dụ 80% số dòng), phân cụm từng mẫu, so các kết quả trên các dòng chung bằng ARI, rồi lấy trung bình. Nên trừ đi mức ổn định của nhãn bị hoán vị ngẫu nhiên để có mốc so sánh ([von Luxburg 2010](https://arxiv.org/abs/1007.1075)).

Lý thuyết lại khá bi quan. Với mẫu lớn, độ ổn định chỉ phụ thuộc việc hàm mục tiêu có một cực tiểu duy nhất hay không, không phụ thuộc lời giải có đúng hay không. Ví dụ, dữ liệu phân bố đều không có cụm nào vẫn "ổn định" với mọi K ([Ben-David, von Luxburg & Pál 2006](https://cs.uwaterloo.ca/~shai/sober.pdf)). Consensus clustering còn tìm ra cụm "ổn định" ngay trên dữ liệu không có cụm ([Şenbabaoğlu và cộng sự 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4145288)). Chính von Luxburg đề xuất loại bỏ lời giải hoàn toàn không ổn định, và lưu ý rằng lời giải ổn định nhất thường là lời giải đơn giản nhất ([von Luxburg 2010](https://arxiv.org/abs/1007.1075)).

Áp vào dự án (suy luận): các cấu hình có min_support cao sinh rất ít cột itemset. Chúng gần như chính là baseline, nên thừa hưởng độ ổn định của baseline. Do đó, chọn "cấu hình ổn định nhất" sẽ kéo về "không dùng FP-Max". Cách dùng hợp lý là cửa lọc: bỏ các cấu hình kém ổn định hơn baseline, rồi chọn trong số còn lại bằng tiêu chí hạng 1–3. Tiêu chí này tốn kém: cần B mẫu con × 153 cấu hình × 10 seed lần chạy K-Prototypes mới. Đó là lý do nó xếp hạng 4.

### Hạng 5: độ mạch lạc chủ đề chỉ để kiểm tra phụ

**NPMI** đo các từ khóa hàng đầu của một cụm có hay xuất hiện cùng nhau không. Từ khóa của cụm có thể lấy bằng c-TF-IDF ([Grootendorst 2022](https://arxiv.org/abs/2203.05794)). gensim tính được qua `CoherenceModel(topics=..., coherence='c_npmi')` ([gensim](https://radimrehurek.com/gensim/models/coherencemodel.html)). Nhưng chỉ số này được kiểm chứng với *đánh giá của con người*, không phải với NMI. Kết quả của nó còn phụ thuộc số từ khóa N ([Lau & Baldwin 2016](https://aclanthology.org/N16-1057/)). Nó cũng chưa được kiểm chứng cho các mô hình mới ([Hoyle và cộng sự 2021](https://arxiv.org/abs/2107.02173)). Một cụm khổng lồ toàn từ phổ biến như "said", "pct" có thể được điểm cao (suy luận). Nếu dùng, nên báo kèm độ đa dạng từ khóa (tỷ lệ từ không trùng giữa các cụm).

## Bốn cái bẫy khi chọn trong 153 cấu hình

### Bẫy 1: chấm điểm trong không gian có chứa chính cột FP-Max

Nếu tính silhouette (Gower hoặc khoảng cách K-Prototypes) trên [DEKM | cột FP-Max], thì các cột đang được đánh giá lại nằm trong thước đo. Cách chia cụm theo đúng các cột itemset sẽ được điểm cao, dù không gần chủ đề thật hơn. Tiêu chí kiểu tách biệt cụm còn tự tăng khi thêm chiều, ngay cả khi cụm không đổi ([Dy & Brodley 2004](https://jmlr.org/papers/v5/dy04a.html)). **Chi phí K-Prototypes** cũng không dùng được để so giữa cấu hình. Thêm cột nhị phân chỉ làm cộng thêm chi phí. Vì vậy baseline (không có cột nào) luôn có chi phí thấp nhất (suy luận từ công thức của [Huang 1998](https://doi.org/10.1023/A:1009769707641)).

### Bẫy 2: so chỉ số giữa các không gian khác nhau

scikit-learn nói rõ không nên so silhouette giữa các không gian có số chiều khác nhau ([scikit-learn](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)). Wang & Ye chứng minh rằng kể cả khi chỉ số đúng trong từng không gian riêng, việc so mỗi ứng viên trong không gian riêng của nó ("paired") không đảm bảo xếp hạng đúng. Trong một thí nghiệm, cách "paired" còn cho tương quan **−0,12** với NMI ([Wang & Ye 2024](https://arxiv.org/html/2403.14830v1)). Mỗi cấu hình FP-Max có số cột khác nhau, nên cách "paired" đặc biệt nguy hiểm ở đây.

### Bẫy 3: không gian DEKM một mình thiên vị baseline

Nghe thì có vẻ chấm trên DEKM 10 chiều là công bằng, vì nó không có cột FP-Max. Nhưng baseline chính là K-Prototypes tối ưu trong đúng không gian đó, và DEKM được huấn luyện để hợp với K-means. Bất kỳ cách chia nào bị cột FP-Max "kéo lệch" sẽ trông tệ hơn ở đây, nhất là với chỉ số dựa trên tổng bình phương như CH (suy luận). Kết luận: DEKM-only có thể là một góc nhìn phụ, nhưng không được là tiêu chí chính. tf-idf và LSA không có vấn đề này, vì không mô hình nào trong dự án tối ưu trực tiếp trên chúng.

### Bẫy 4: độ ổn định và đồng thuận kéo về baseline, và chọn "max của nhiễu"

Chọn cấu hình đồng thuận nhiều nhất với các cấu hình khác (trung bình NMI với cả tập, theo [Strehl & Ghosh 2002](https://www.jmlr.org/papers/v3/strehl02a.html)) sẽ chọn cấu hình "điển hình nhất". Nếu phần lớn cấu hình gần baseline, nó sẽ chọn cấu hình gần baseline. Cách kiểm chứng của Strehl & Ghosh giả định các thành viên là bản sao nhiễu *độc lập* của sự thật. Ở đây mọi cấu hình trong một seed dùng chung một embedding DEKM, nên sai số của chúng liên quan với nhau. Chọn theo độ giống baseline thì luôn ra "không làm gì" (suy luận).

Ngoài ra còn một bẫy thống kê (suy luận, chưa có nguồn riêng cho CVI). Khi chọn cái tốt nhất trong 153 ứng viên bằng một thước đo nhiễu, ta dễ chọn trúng một cấu hình chỉ "may mắn". Cách phòng: lấy trung bình chỉ số qua seed. Và chỉ chọn FP-Max khi nó thắng baseline rõ ràng trong một kiểm định ghép cặp qua 10 seed (ví dụ Wilcoxon trên giá trị chỉ số từng seed). Nếu không thắng thì giữ baseline.

## Quy trình đăng ký trước: chọn trên REUTERS, đóng băng, kiểm tra trên bộ khác

Mục tiêu: nhãn thật chỉ được dùng để *đánh giá tiêu chí*, không dùng để *chọn cấu hình*. Phê bình trong ngành nói rõ: dùng NMI/ARI/ACC để chọn siêu tham số là làm rò rỉ thông tin giám sát vào bài toán không giám sát ([Saha và cộng sự 2026](https://arxiv.org/html/2601.00963)). Ở quy trình dưới, nhãn REUTERS vẫn được dùng một lần, ở cấp "chọn tiêu chí". Điều này phải được ghi rõ trong bài.

Mọi bước dưới đây là **đề xuất**. Bước nào cần tính toán mới đều phải được bạn cho phép trước.

| Bước | Làm gì | Dùng nhãn? |
|---|---|---|
| 0. Viết trước | Ghi vào một file và commit (có mã hash) trước khi tính bất cứ gì: danh sách 3–5 tiêu chí ứng viên (hạng 1–3, có thể thêm 5), cách tính chính xác (số chiều LSA, seed SVD, chuẩn hóa), cách gộp, luật quyết định, và ngưỡng thành công. | Không |
| 1. Tính tiêu chí trên REUTERS | Với baseline và 153 cấu hình, ở cả 10 seed, tính các tiêu chí từ nhãn cụm đã có. Việc này chỉ cần được nếu nhãn cụm từng cấu hình đã được lưu. Nếu chưa, phải chạy lại. | Không |
| 2. Đánh giá tiêu chí | Với từng seed: tương quan Spearman giữa tiêu chí và ACC/NMI/ARI qua 154 ứng viên. Thêm "regret": ACC của cấu hình được chọn trừ ACC của oracle trung bình-qua-seed (không dùng oracle theo chữ ký itemset, vì nó bị thổi phồng). Thêm tỷ lệ thắng baseline. | Có (chỉ REUTERS) |
| 3. Chọn và đóng băng | Chọn đúng một tiêu chí theo luật đã viết ở bước 0 (ví dụ: Spearman trung vị cao nhất, nếu hòa thì chọn cái rẻ hơn). Ghi lại và commit. Không sửa sau bước này. | Không |
| 4. Áp dụng | Chạy tiêu chí đã đóng băng trên RCV1, 20NEWS (và Tiki nếu có), kèm luật "chỉ chọn FP-Max nếu thắng baseline có ý nghĩa qua seed, không thì giữ baseline". | Không |
| 5. Báo cáo | Báo ACC/NMI/ARI của lựa chọn cuối, so với baseline và oracle trung bình. Báo cả khi kết quả xấu. | Có (chỉ để báo cáo) |

Vài điểm cần quyết định trước khi bắt đầu. Thứ nhất, hãy định nghĩa "thành công" trước. Ví dụ: Spearman trung vị qua seed lớn hơn 0 trên REUTERS, và trên bộ kiểm tra thì không thua baseline ở đa số seed. Thứ hai, chỉ có một bộ dev (REUTERS), nên dễ "khớp quá" với REUTERS. Giữ danh sách ứng viên ngắn (3–5) để giảm rủi ro này. Khi RCV1 có kết quả, có thể làm thêm vòng "bỏ một bộ ra" (chọn trên hai bộ, kiểm tra trên bộ thứ ba) như phân tích phụ. Thứ ba, nên ghi trước một kết quả chấp nhận được: "tiêu chí chọn baseline ở hầu hết seed". Điều này phù hợp với dữ liệu REUTERS hiện có, nơi FP-Max thua 9/10 seed. Nếu muốn kiểm tra đồng thuận có chỉ đơn giản là "gần baseline" hay không, hãy tính tương quan riêng phần sau khi đã khống chế độ giống baseline (AMI với baseline).

## Kết luận

Silhouette tf-idf thất bại vì nó đo sai cách, không phải vì nó đo sai chỗ. Không gian tf-idf trung lập là điểm mạnh của thiết kế hiện tại và nên giữ. Cái cần thay là thước đo dựa trên từng cặp tài liệu, vốn bị tập trung khoảng cách xóa sạch tín hiệu. Thay bằng thước đo gộp theo trọng tâm cụm (I2, H2) hoặc tính trong không gian LSA bớt thưa. Theo hướng ngược lại, mọi tiêu chí "cảm giác tự nhiên" khác đều có thiên vị riêng: tính trong không gian có FP-Max thì tự khen mình, tính trong DEKM thì khen baseline, còn ổn định và đồng thuận thì kéo về "không làm gì".

Điều quan trọng nhất là thứ tự công việc. Hiện chưa có tiêu chí nào được kiểm chứng trên dữ liệu văn bản kiểu này. Vì vậy câu hỏi đúng không phải "tiêu chí nào tốt nhất theo sách", mà là "tiêu chí nào, khi được chọn công khai trên REUTERS và đóng băng, vẫn đứng vững trên RCV1 và 20NEWS". Nếu câu trả lời là tiêu chí luôn chọn baseline, thì đó chính là bằng chứng trung thực rằng FP-Max chưa giúp được gì trong thiết lập này. Kết quả đó đáng báo cáo hơn một con số thắng nhờ chọn cấu hình bằng nhãn.
