# HƯỚNG DẪN & KỊCH BẢN THUYẾT TRÌNH ĐỒ ÁN CS419 (VIETLAW IR)

**Định hướng trình bày theo `teacher_notes.md` (Mục II.1):**
- Tập trung vào **nhận xét, lập luận và hướng giải quyết ở thời điểm hiện tại**.
- Trình bày **ngắn gọn nhưng KHÔNG bỏ qua kiến thức nền tảng** (trả lời rõ: *biểu diễn tài liệu & truy vấn như thế nào? công thức xếp hạng bắt nguồn từ đâu? vì sao chọn phương pháp đang dùng?*).
- Mọi ví dụ minh họa ở Mục 2, 3, 4 đều lấy **trực tiếp từ dữ liệu `datasets/vbpl`** (`qid=1`, `doc=598`, `qid=2933`).

---

## CẤU TRÚC SLIDE ĐỀ XUẤT (12–14 SLIDE, ~12–15 PHÚT)

### Slide 1: Giới thiệu Đồ án (1đ)
- **Bài toán:** Tìm kiếm Văn bản Quy phạm Pháp luật Việt Nam (`datasets/vbpl`: 3.090 VBPL, 3.053 câu hỏi tự nhiên, VB dài tới 190.223 từ, TB 6.689 từ) và đối chứng trên chuẩn **Cranfield**.
- **Luồng kiến trúc hệ thống (`pipeline.py`):** `TermStrategy` $\rightarrow$ `Index` (`inv` / `pos`) $\rightarrow$ `RankingModel` (`tfidf` / `bm25` / `bm25-pos`) $\rightarrow$ `Evaluator` (`MAP, P, R, F1`).
- **Thông điệp chính:** Đưa độ chính xác `MAP` trên VBPL từ **`0,1839`** (baseline) lên **`0,8020`** (**gấp 4,4 lần**, `Test 80% = 0,8035`), và trên **Cranfield (`cran`)** từ `0,3052` lên **`0,3262`** nhờ `BM25PRF` (`Slide-07-01`).

---

### Slide 2–4: Mục 2 – Chọn Term tiếng Việt & Lý giải (3đ)
- **Kiến thức nền tảng ngắn gọn:**
  - *Luật Zipf* & *Lực phân giải của từ (van Rijsbergen)*: loại stopword tần số quá cao, giữ term chuyên ngành.
  - Đặc thù tiếng Việt: ranh giới từ không phải khoảng trắng; văn bản pháp luật có nhiều văn bản NFD (332/3.090) và mã hiệu văn bản (`100/2019/NĐ-CP`).
- **2 phương pháp so sánh trên tiếng Việt (`vbpl`) và 2 phương pháp riêng cho tiếng Anh (`cranfield`):**
  1. **`vi-syllable`:** Chuẩn hóa NFC + bảo toàn mã hiệu VBPL + tách tiếng + lọc `VI_STOPWORDS` (giữ 77,54% token thô, 16,06 triệu token, $\Delta=5.197{,}7$).
  2. **`vi-word` (`pyvi` CRF + `VI_ABBREV`):** Chuẩn hóa NFC + masking bảo toàn mã hiệu + chuẩn hóa 25 từ viết tắt pháp lý phổ quát (`BH, BHXH, CCCD, UBND, VN...`) + tách từ ghép `_` + lọc `VI_STOPWORDS` (từ vựng 47.476, nén xuống 9,70 triệu token, $\Delta=3.137{,}9$).
  3. **Nhánh Cranfield (`porter` vs `snowball`):** Đối chiếu Porter Stemmer (1980) với Snowball Stemmer (Porter2) + bảo toàn cụm khoa học gạch nối (`high-speed`, `boundary-layer`).
- **Lập luận tại sao `vi-word` thắng (`MAP BM25: 0,7505` vs `0,6486`):**
  - *Ví dụ thực tế `qid=1`:* `"từ thiện"` $\rightarrow$ `vi-syllable` bị stopword xóa chữ `"từ"`, còn mỗi `"thiện"` (`df=829`); `vi-word` ghép thành `"từ_thiện"` (`df=56`), bảo toàn hoàn toàn ngữ nghĩa và tăng tốc truy vấn gấp 2 lần.
  - *Ví dụ thực tế `VI_ABBREV`:* `qid=2009` (*"làm CCCD"*) nhảy vọt từ **Rank 878 $\rightarrow$ Rank 7**; `qid=765` (*"rút tiền BH"*) nhảy vọt từ **Rank 333 $\rightarrow$ Rank 36**.

---

### Slide 5–7: Mục 3 – Mô hình & Công thức Xếp hạng (3.5đ)
- **Trả lời đủ 3 câu hỏi nền tảng theo rubric II.1:**
  1. *Biểu diễn tài liệu & truy vấn như thế nào?*
     - **VSM (`TF-IDF Cosine`):** Biểu diễn thành vector thực trong không gian $|V|$ chiều, trọng số $w_{t,d} = (1+\log_{10} tf_{t,d})\log_{10}(N/df_t)$, so khớp bằng góc Cosine $\frac{\langle \vec{d}, \vec{q}\rangle}{\|\vec{d}\|_2\|\vec{q}\|_2}$.
     - **Mô hình Xác suất (`Okapi BM25`):** Xếp hạng theo tỷ số odds $O(R=1 \mid d, q)$ dưới nguyên lý PRP. Công thức bắt nguồn từ xấp xỉ **2-Poisson** (mô hình hóa tần số từ ở tập liên quan vs không liên quan) kết hợp chuẩn hóa độ dài tài liệu $\frac{|d|}{\Delta}$ ($k_1=1{,}2, b=0{,}75$).
  2. *Vì sao chọn BM25 & mở rộng BM25-Pos cho VBPL?*
     - VBPL có phương sai độ dài cực lớn (61 – 190.223 từ). Chuẩn hóa Euclid $\|\vec{d}\|_2$ trong TF-IDF Cosine **phạt quá nặng** các Nghị định/Bộ luật dài (kết quả thực nghiệm: `vi-word` BM25 đạt **`0,7453`** so với TF-IDF chỉ **`0,3559`**).
- **Ví dụ thực tế tính đối chiếu (`qid=2933`):** *"Trách nhiệm của cổ đông, nhà đầu tư sở hữu chứng chỉ lưu ký..."*
  - `doc=1153` (Nghị định 155/2020, $|d|=87.992$, $\|\vec{d}\|_2=90{,}42$) bị TF-IDF đẩy xuống **Rank 66** (`0,0761`), thua thông tư ngắn `doc=942` (`0,1771`, $\|\vec{d}\|_2=25{,}39$).
  - `BM25` đưa `1153` lên **Rank 2** (`19,77`), nhưng vẫn thua `3079` (`19,86`) đúng `0,085` điểm vì túi từ không biết thứ tự chữ. `BM25-Positional` cộng điểm lân cận đưa `1153` lên **Rank 1** (`24,79`)!

---

### Slide 8–9: Mục 4 – Lập chỉ mục & Xử lý Truy vấn (3.5đ)
- **Thuật toán & Cấu trúc dữ liệu:**
  - **`InvertedIndex`:** Dictionary $(t, df_t)$ + Posting $(docid, tf)$ $\rightarrow$ Quét Term-at-a-Time (15s cho 3.053 câu hỏi `vi-word`).
  - **`PositionalIndex`:** Lưu thêm vị trí $[pos_1, pos_2, \dots]$ nén bằng **Gap Encoding + Variable-Byte** (chỉ tốn **27,16 MiB**, nhỏ hơn giới hạn 99 MiB) $\rightarrow$ Cho phép giao cụm từ bằng hai con trỏ ($1 \le p_2 - p_1 \le 4$) và tái xếp hạng top-100 ứng viên BM25 (`BM25-Pos`: 57,5s, **MAP tăng từ `0,7453` $\rightarrow$ `0,7978`**).
- **Ví dụ thực tế (`qid=2933`, cụm `[chứng_chỉ, lưu, ký]`):**
  - `doc=1153`: Khớp chính xác vị trí liên tiếp **179 lần** (ví dụ `584->585->586`, `859->860->861`).
  - `doc=3079` & `doc=942`: **0 lần** khớp cụm liên tiếp (chỉ đứng xa nhau).

---

### Slide 10–12: Mục 5 – Thực nghiệm, Đánh giá & Trường hợp Tốt/Xấu (2đ)
- **Slide 10 (Cranfield bắt buộc):** Trình bày đủ 4 chỉ số `MAP, P, R, F1` trên `cran` (`TF-IDF` 0,2735 | `LM-Dir` 0,2645 | `BM25` 0,3052 | `BM25-Pos` 0,3060 | **`BM25-PRF` 0,3262**, `11pt = 0,3517`) và `full` (`BM25` 0,2583 $\rightarrow$ **`snowball + BM25-PRF` 0,2707**). Nhấn mạnh `BM25PRF` (`Slide-07-01`) cực hiệu quả khi mỗi truy vấn có nhiều tài liệu liên quan.
- **Slide 11 (VBPL toàn cục & kiểm chứng không rò rỉ dữ liệu):** Tiến hóa MAP trên 3.053 truy vấn (và `Test 80% / 5-Fold`): `porter+tfidf` (0,0455) $\rightarrow$ `porter+bm25` (0,1839) $\rightarrow$ `vi-syllable+tfidf` (0,2354) $\rightarrow$ `vi-word+tfidf` (0,3566) $\rightarrow$ `vi-syllable+bm25` (0,6486) $\rightarrow$ `vi-syllable+lm-dir` (0,7122) $\rightarrow$ `vi-word+bm25` (0,7505) $\rightarrow$ `vi-word+lm-dir` (**0,7717**, nhanh 17s chỉ dùng `InvertedIndex`) $\rightarrow$ **`vi-word+bm25-pos` (`0,8020`, `Test 80% = 0,8035`)**. Giải thích vì sao `BM25PRF` bị *topic drift* trên VBPL (0,6688 / 0,7516) do mỗi truy vấn chỉ có 1,02 văn bản đúng.
- **Slide 12 (Diễn giải ca Tốt & ca Xấu trên VBPL):**
  - *Ca Tốt (`qid=2933`, `qid=1462`, `qid=2312`):* Tách từ ghép + chuẩn hóa độ dài BM25 + kiểm tra thứ tự cụm từ giải quyết triệt để văn bản dài hàng trăm ngàn ký tự.
  - *Ca Xấu tiêu biểu:*
    1. `qid=939` (*"Phạt cọc gấp đôi"* vs Bộ luật Dân sự 3008 dùng *"đặt cọc ... tương đương"*, `cọc=0, gấp=0`): **Khoảng trống đồng nghĩa / văn phong khẩu ngữ**.
    2. `qid=765` (*"Làm 5 tháng rút tiền BH?"* vs NĐ 115 `753` dùng *"hưởng bảo hiểm xã hội một lần"*, `bh=0, rút_tiền=0`, số `5` bị lọc): **Từ viết tắt & mất số điều kiện**.
    3. `qid=1377` (`doc=2281`) & `qid=944` (`doc=1954`): **Giới hạn của dữ liệu nguồn** (Thông tư chỉ cào phần văn bản ban hành thiếu quy định kèm theo; hoặc trộn tiêu đề/thân văn bản).
- **Hướng khắc phục sắp tới:** Mở rộng từ điển đồng nghĩa/viết tắt pháp lý + bảo toàn số có đơn vị + Re-ranking ngữ nghĩa (Dense Retrieval).
