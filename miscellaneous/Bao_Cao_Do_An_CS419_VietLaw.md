# ĐỒ ÁN MÔN HỌC CS419 – TRUY XUẤT THÔNG TIN
## Hệ thống Tìm kiếm Văn bản Quy phạm Pháp luật Việt Nam (VietLaw IR)

**Repository:** `CS419-VietLaw` (`feat/vietlaw-ir`)  
**Ngữ liệu thử nghiệm:** VBPL tiếng Việt (`datasets/vbpl`, 3.090 văn bản, 3.053 truy vấn) & Cranfield chuẩn (`datasets/cranfield`)

---

## CHƯƠNG 1. GIỚI THIỆU ĐỒ ÁN

### 1.1. Đặt vấn đề và mục tiêu đề tài
Trong lĩnh vực pháp lý Việt Nam, khối lượng văn bản quy phạm pháp luật (VBPL) như Luật, Bộ luật, Nghị định, Thông tư, Quyết định ngày càng lớn, nội dung dài và chứa nhiều thuật ngữ chuyên ngành kết hợp với ký hiệu văn bản đặc thù (ví dụ `100/2019/NĐ-CP`, `155/2020/NĐ-CP`). Khi người dân hoặc chuyên viên pháp lý đặt câu hỏi bằng ngôn ngữ tự nhiên (ví dụ: *"Việc sử dụng tài sản công của cơ quan để quyên góp từ thiện có trái quy định của pháp luật không?"*), hệ thống truy xuất thông tin cần xác định chính xác văn bản chứa điều khoản điều chỉnh thay vì chỉ khớp rời rạc các âm tiết phổ biến.

Đồ án tập trung giải quyết bài toán **Tìm kiếm Văn bản Pháp luật Việt Nam (Domain-Specific Text Retrieval)** trên ngữ liệu thực tế `vbpl` và kiểm chứng song song trên nhánh tiếng Anh độc lập với bộ ngữ liệu chuẩn `cranfield`, với 4 trọng tâm nghiên cứu và đối chiếu:
1. **Chọn Term đa ngôn ngữ (Mục 2):** Trên tiếng Việt (`vbpl`), so sánh tách âm tiết (`vi-syllable`) và tách từ ghép CRF (`vi-word` dùng `pyvi`, tích hợp chuẩn hóa Unicode NFC, bảo toàn mã hiệu VBPL và chuẩn hóa từ viết tắt pháp lý phổ quát `VI_ABBREV`), đối chiếu với baseline `porter`. Trên tiếng Anh (`cranfield`), so sánh `PorterTerms` (`porter`) và `SnowballTerms` (`snowball`, Porter2 kết hợp bảo toàn cụm từ gạch nối khoa học).
2. **Mô hình và công thức xếp hạng (Mục 3):** So sánh 3 họ mô hình kinh điển từ bài giảng — **Mô hình Không gian Vector (`TF-IDF Cosine`)**, **Mô hình Xác suất 2-Poisson (`Okapi BM25`, mở rộng vị trí `BM25-Positional` và phản hồi giả `BM25-PRF`)**, và **Mô hình Ngôn ngữ Uni-gram (`LM-Dirichlet`)**.
3. **Lập chỉ mục và xử lý truy vấn (Mục 4):** Tự cài đặt thủ công và so sánh **Chỉ mục Đảo ngược (`InvertedIndex`)** với **Chỉ mục Vị trí nén Variable-Byte (`PositionalIndex`)** cùng thuật toán giao cụm từ hai con trỏ.
4. **Đánh giá và phân tích lỗi (Mục 5):** Đo lường bắt buộc theo **MAP, P, R, F1** (cùng `11pt MAP`, kiểm chứng độ ổn định `Val 20% / Blind Test 80%` và `5-Fold` không rò rỉ dữ liệu) trên cả **Cranfield** và **VBPL**, đồng thời diễn giải các trường hợp tốt và xấu từ dữ liệu thực tế.

### 1.2. Khảo sát ngữ liệu thử nghiệm
Hai bộ ngữ liệu đọc-chỉ (`datasets/`) trong đồ án có đặc trưng thống kê thực nghiệm như sau:

| Ngữ liệu | Ngôn ngữ & Miền | Số tài liệu ($N$) | Số truy vấn (đã gán nhãn) | Độ dài TL trung bình (từ khoảng trắng) | Số TL liên quan TB / truy vấn | Thang đo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cranfield` (`--collection cran`)** | Tiếng Anh, Hàng không | 1.398 | 225 (225) | ~91,1 (sau xử lý `porter`) | — | Nhị phân |
| **`cranfield` (full hỗn hợp)** | Tiếng Anh, Đa bộ chuẩn | 24.610 | 594 (543) | ~41,2 (sau xử lý `porter`) | — | Nhị phân |
| **`vbpl` (Zalo Legal QA)** | Tiếng Việt, Pháp luật | 3.090 | 3.053 (3.053) | 6.689,0 (min 61 – max 190.223) | 1,02 (min 1 – max 2) | Nhị phân |

Đặc điểm nổi bật của `vbpl` ảnh hưởng trực tiếp tới thiết kế mô hình:
- **Văn bản rất dài và phân tán độ dài cực lớn:** Tài liệu ngắn nhất chỉ 61 từ (thông tư ban hành quy định kèm theo), trong khi Bộ luật/Nghị định chi tiết lên tới 190.223 từ (`avg = 6.689` từ/văn bản), dài gấp >70 lần Cranfield.
- **Tồn tại nhiễu mã hóa Unicode:** Có 332/3.090 tài liệu ở dạng tổ hợp NFD (không chuẩn NFC); nếu không chuẩn hóa NFC, cùng một chữ tiếng Việt như *"thông tư"* sẽ tạo ra 2 term tách biệt trong từ điển.
- **Truy vấn dạng câu hỏi tự nhiên:** Độ dài trung bình 19,0 từ (từ 4 đến 44 từ), xuất hiện nhiều từ nghi vấn (*như thế nào, bao nhiêu, có ... không, được quy định*) và cụm từ khóa pháp lý đa âm tiết (*chứng chỉ lưu ký, tài sản công, giấy phép lái tàu*).
- **Văn bản có cấu trúc cố định theo thể thức:** Theo quy định về thể thức văn bản quy phạm pháp luật [11], mỗi văn bản gồm ba phần: *mở đầu*, *nội dung* và *kết thúc*, có thể kèm *phụ lục*. Các thành phần của phần mở đầu và kết thúc lặp lại gần như nguyên văn ở hầu hết văn bản trong `vbpl` (bảng dưới; tỷ lệ đếm trên 3.090 văn bản).

| Phần | Thành phần | Công dụng pháp lý | Tỷ lệ văn bản có |
| :--- | :--- | :--- | :---: |
| Mở đầu | Quốc hiệu, tiêu ngữ | Xác định văn bản của Nhà nước CHXHCN Việt Nam | 75,7% |
| | Tên cơ quan ban hành | Cho biết ai ban hành, thẩm quyền đến đâu | — |
| | Số, ký hiệu | Định danh duy nhất, dùng để viện dẫn | 74,2% (dòng "Số: …") |
| | Địa danh, ngày ban hành | Mốc thời gian ban hành | 69,8% |
| | Tên văn bản (loại + trích yếu) | Tóm tắt nội dung điều chỉnh | 100% (dòng tiêu đề) |
| | Căn cứ ban hành ("Căn cứ…", "Theo đề nghị của…") | Cơ sở pháp lý và thẩm quyền ban hành | 99,4% |
| Nội dung | Phần, chương, mục, điều, khoản, điểm | Các quy phạm: ai phải làm gì, được làm gì | 100% |
| Kết thúc | Chức vụ, họ tên, chữ ký người có thẩm quyền | Xác nhận văn bản có giá trị pháp lý | 57,4% ("KT.", "TM.", "TL.") |
| | Dấu | Xác thực văn bản | 0% (văn bản số chỉ ghi "(Đã ký)") |
| | Nơi nhận | Gửi tới cơ quan thi hành, lưu trữ | 22,8% |
| Đính kèm | Phụ lục, mẫu biểu | Có giá trị như văn bản chính | 26,0% |

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

### 2.1. Phân tích văn bản và Chọn Term
Theo định nghĩa của môn học [1, Slide 02], **term** là đơn vị cơ bản biểu diễn nội dung tài liệu theo một quan điểm phân tích cụ thể. Với số lượng tài liệu lớn, ma trận term-document rất thưa; theo **Luật Zipf** ($f_k \times r_k \approx c$) [1, Slide 03; 5] và mô hình **lực phân giải của từ** (*resolving power*) của van Rijsbergen [6], những từ có tần số cực cao (từ chức năng/ngữ pháp) xuất hiện ở hầu hết mọi tài liệu nên không có khả năng phân biệt tài liệu liên quan, trong khi các cụm danh từ chuyên ngành nằm ở vùng tần số trung bình đóng vai trò quyết định độ chính xác.

Đặc thù tiếng Việt là ngôn ngữ đơn lập: ranh giới từ không trùng với khoảng trắng như tiếng Anh. Một cụm từ ghép 2 tiếng (*tài_sản, công_chứng, bảo_hiểm*) mang nghĩa thống nhất và lực phân giải cao hơn nhiều so với từng tiếng rời (*tài, sản, công, chứng*) [1, Slide 02, 13].

### 2.2. Mô hình Không gian Vector (VSM) và TF-IDF Cosine
Trong Mô hình Không gian Vector [2, 3], mỗi tài liệu $d$ và câu truy vấn $q$ được biểu diễn thành vector trọng số thực trong không gian $|V|$ chiều: $\vec{d} = (w_{1,d}, \dots, w_{|V|,d})$ và $\vec{q} = (w_{1,q}, \dots, w_{|V|,q})$. Trọng số TF-IDF theo chuẩn bài giảng sử dụng log tần số cục bộ kết hợp độ nghịch đảo tần số tài liệu:
$$w_{t,d} = (1 + \log_{10} tf_{t,d}) \cdot \text{idf}_t, \quad \text{với } \text{idf}_t = \log_{10}\left(\frac{N}{df_t}\right)$$
Độ tương đồng giữa $d$ và $q$ được đo bằng **độ đo Cosine** [1, Slide 13; 2]:
$$\cos(\vec{d}, \vec{q}) = \frac{\langle \vec{d}, \vec{q} \rangle}{\|\vec{d}\|_2 \cdot \|\vec{q}\|_2} = \frac{\sum_{t \in d \cap q} w_{t,d} \cdot w_{t,q}}{\sqrt{\sum_{i \in d} w_{i,d}^2} \cdot \sqrt{\sum_{j \in q} w_{j,q}^2}}$$
Việc chuẩn hóa Euclid $\|\vec{d}\|_2$ ngăn tài liệu dài thắng thế chỉ nhờ tổng tần số lớn, nhưng lại dễ phạt quá nặng các văn bản pháp luật tổng hợp rất dài vốn chứa nhiều điều khoản về các chủ đề khác nhau.

### 2.3. Mô hình Xác suất (BIM, 2-Poisson) và Okapi BM25
Xuất phát từ **Nguyên tắc Xếp hạng Xác suất (PRP)** [1, Slide 06; 2], ta xếp hạng tài liệu theo tỷ số odds $O(R=1 \mid d, q) = \frac{P(d \mid R=1, q) P(R=1 \mid q)}{P(d \mid R=0, q) P(R=0 \mid q)}$. Với giả thiết độc lập nhị phân (BIM), điểm xếp hạng quy về tổng trọng số Robertson–Sparck Jones (xấp xỉ $\text{IDF}_t$) trên các term đồng xuất hiện [1, Slide 06].

Để mô hình hóa **tần số xuất hiện ($tf$)** và **chiều dài tài liệu ($|d|$)** thực tế hơn so với BIM nhị phân, mô hình **2-Poisson** giả định số lần xuất hiện của một term tuân theo phân phối Poisson ở hai nhóm tài liệu *liên quan (elite)* và *không liên quan* [1, Slide 07; 7]. Xấp xỉ công thức 2-Poisson cùng chuẩn hóa độ dài tương đối cho ra hàm **Okapi BM25** [1, Slide 07; 7, 8]:
$$\text{BM25}(d, q) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{tf(t,d) \cdot (k_1 + 1)}{tf(t,d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\Delta}\right)}$$
Trong đó $\Delta = \text{avgdl}$ là chiều dài trung bình của tập tài liệu, $k_1 \in [1.2, 2.0]$ kiểm soát mức độ bão hòa của $tf$ (tần số tăng cao dần tiệm cận ngưỡng $(k_1+1)$ thay vì tăng tuyến tính), và $b \approx 0.75$ điều tiết mức phạt độ dài so với trung bình $\Delta$. Trọng số $\text{IDF}(t)$ được làm trơn chống âm theo chuẩn Robertson:
$$\text{IDF}(t) = \ln\left(1 + \frac{N - df(t) + 0.5}{df(t) + 0.5}\right)$$

### 2.4. Chỉ mục Đảo ngược và Chỉ mục Vị trí
Để tránh quét toàn bộ $N$ cột của ma trận term-document thưa khi truy vấn [1, Slide 03]:
- **Chỉ mục Đảo ngược (`InvertedIndex`):** Gồm *Từ điển (Dictionary)* lưu $(t, df_t)$ và *Danh sách posting* lưu các cặp $(docid, tf_{t,d})$ sắp tăng dần theo `docid`. Chỉ mục này đủ cho truy vấn túi từ (BOW) như TF-IDF và BM25 nhưng mất hoàn toàn thông tin thứ tự từ.
- **Chỉ mục Vị trí (`PositionalIndex`):** Mở rộng mỗi phần tử posting thành $(docid, tf_{t,d}, [pos_1, pos_2, \dots, pos_{tf}])$, lưu vị trí xuất hiện của term trong tài liệu [2]. Cấu trúc này cho phép xử lý truy vấn cụm từ chính xác (*phrase query*) và truy vấn lân cận (*proximity query* trong cửa sổ $k$) bằng phép giao hai con trỏ trên danh sách vị trí. Để tránh phình to bộ nhớ trên ngữ liệu dài như VBPL, danh sách vị trí tăng dần được mã hóa khoảng cách (*gap encoding*: $g_1 = pos_1, g_i = pos_i - pos_{i-1}$) kết hợp nén **Variable-Byte** [2].

### 2.5. Các độ đo đánh giá hệ truy xuất thông tin
Với tập đánh giá nhị phân $R_i$ cho truy vấn $q_i$ và danh sách xếp hạng $SR_i$ trả về [1, Slide 04]:
- **Precision ($P$), Recall ($R$), $F_1$** trên toàn bộ tập kết quả trả về của mỗi truy vấn và lấy trung bình trên các truy vấn có nhãn:
  $$P_i = \frac{|SR_i \cap R_i|}{|SR_i|}, \qquad R_i = \frac{|SR_i \cap R_i|}{|R_i|}, \qquad F_{1,i} = \frac{2 P_i R_i}{P_i + R_i}$$
- **Mean Average Precision (MAP):** Trung bình cộng của Average Precision ($AP_i$) tại mỗi vị trí $k$ tìm thấy tài liệu liên quan:
  $$AP_i = \frac{1}{|R_i|} \sum_{k=1}^{|SR_i|} P_i@k \cdot \mathbb{I}(d_k \in R_i), \qquad \text{MAP} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} AP_i$$
- **11-point Interpolated MAP:** Trung bình độ chính xác nội suy $Pint_r = \max_{r' \ge r} Pre_{r'}$ tại 11 mốc độ phủ $r \in \{0.0, 0.1, \dots, 1.0\}$ (top-1000).
- Ngoài 4 độ đo bắt buộc trên toàn kết quả (`MAP, P, R, F1`), đồ án bổ sung **`P@1, P@5, R@10, F1@10`** nhằm phản ánh chất lượng xếp hạng top-k thực tế khi người dùng chỉ xem vài văn bản đầu (vì trên toàn kết quả không cắt ngưỡng, `BM25`/`TF-IDF` trả về gần như toàn bộ tập tài liệu khớp từ khóa nên $P$ và $F_1$ toàn cục bị kéo về $\approx 0{,}001$).

---

## CHƯƠNG 3. PHƯƠNG PHÁP ĐỀ XUẤT VÀ THUẬT TOÁN CỦA ĐỀ TÀI

### 3.1. Chiến lược chọn Term tiếng Việt (`ViSyllableTerms` vs `ViWordTerms`)

#### a) Vấn đề của baseline `PorterTerms` trên tiếng Việt
Baseline `PorterTerms` (`terms/terms.py`) chỉ bắt chuỗi `[a-z0-9]+` sau khi chuyển chữ thường. Khi áp dụng lên tiếng Việt có dấu, toàn bộ chữ cái có dấu bị cắt làm dấu phân cách: cụm *"quyết định"* biến thành `['quy', 'nh']`, *"vi phạm hành chính"* biến thành `['vi', 'ph', 'nh', 'ch', 'nh']`. Điều này làm sụp đổ phân biệt ngữ nghĩa và gây nhiễu từ điển.

#### b) Hai phương pháp chọn term tiếng Việt đề xuất và lý giải
Chúng tôi thiết kế và so sánh hai chiến lược chọn term chuyên biệt cho tiếng Việt kế thừa `TermStrategy`:

1. **`ViSyllableTerms` (`vi-syllable` — Term là âm tiết/tiếng tiếng Việt):**
   - *Quy trình xử lý:* (1) Chuẩn hóa Unicode **NFC** (khắc phục 332 văn bản NFD trong `vbpl`); (2) Chuyển chữ thường; (3) Trích xuất token bằng biểu thức chính quy ưu tiên **bảo toàn mã hiệu văn bản pháp luật** (`\d+/\d{4}/[^\W\d_][^\W_]*(?:-[^\W_]+)*`, giữ nguyên khối như `100/2019/nđ-cp`, `01/2009/tt-bnn` thay vì xé lẻ năm/số hiệu) cùng các tiếng chữ/số; (4) Loại bỏ stopword tiếng Việt (`VI_STOPWORDS` trong `terms/vi_stopwords.py`), token 1 ký tự và số nguyên thuần túy.
   - *Lý giải:* Tốc độ phân tích cực nhanh (~15,6 giây cho toàn bộ 3.090 văn bản dài 20,7 triệu tiếng), không phụ thuộc mô hình tách từ, bám sát quy trình chuẩn *Tiếng trong tiếng Việt* ở Slide 02.

2. **`ViWordTerms` (`vi-word` — Term là từ tiếng Việt qua Word Segmentation + Chuẩn hóa viết tắt):**
   - *Quy trình xử lý:* (1) Chuẩn hóa **NFC**; (2) Nhận diện và tạm thay thế (masking) các mã hiệu VBPL bằng khóa tạm (`lcode0x`) để tránh bị tách/biến đổi; (3) Mở rộng các **từ viết tắt pháp lý phổ quát** độc lập miền (`VI_ABBREV`, gồm 25 ký hiệu công khai như `BH -> bảo hiểm`, `BHXH -> bảo hiểm xã hội`, `CCCD -> căn cước công dân`, `VN -> việt nam`, `UBND -> ủy ban nhân dân`, `GPLX -> giấy phép lái xe` — thiết lập từ tri thức pháp lý phổ thông, không nhìn nhãn test); (4) Tách từ bằng mô hình CRF **`ViTokenizer.tokenize`** (`pyvi`) ghép từ đa âm tiết bằng dấu `_` (ví dụ `tài_sản`, `cơ_quan`, `pháp_luật`, `bảo_hiểm`); (5) Chuyển chữ thường, khôi phục mã hiệu VBPL, loại bỏ dấu câu, số thuần và `VI_STOPWORDS`.
   - *Lý giải:* Trong tiếng Việt pháp lý, phần lớn khái niệm là **từ ghép/thuật ngữ** (`quyên_góp`, `từ_thiện`, `bảo_hiểm`, `cổ_đông`). Gộp thành từ giúp giảm tính đa nghĩa của từng tiếng đơn, tránh việc lọc stopword vô tình xóa mất thành phần của từ ghép, thu gọn danh sách posting và xử lý đồng nhất chữ viết tắt giữa người hỏi với văn bản luật.

3. **Hai chiến lược chọn Term riêng cho nhánh tiếng Anh (`cranfield`):**
   - **`PorterTerms` (`porter`):** Tách từ ASCII `[a-z0-9]+`, bỏ stopword tiếng Anh và stem bằng **Porter Stemmer** (1980) [4].
   - **`SnowballTerms` (`snowball`):** Sử dụng **Snowball Stemmer (Porter2)** theo `Slide-02-01` (trang 8) kết hợp bảo toàn các cụm thuật ngữ khoa học gạch nối (`high-speed`, `boundary-layer` $\rightarrow$ giữ cả cụm `high-speed`, `boundari-layer` lẫn các thành phần đã stem).

#### c) Thống kê tỷ lệ chọn term và Ví dụ thực tế trên `vbpl`

| Chiến lược Term | Số lượng từ vựng ($\|V\|$) | Tổng số term sau lọc trên `vbpl` | Độ dài TB tài liệu ($\Delta$) | Tỷ lệ term giữ lại so với token thô (20.714.053) | Tốc độ lập chỉ mục |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `porter` (Baseline ASCII) | 16.637 | 12.299.157 | 3.980,3 | 59,38% (mất dấu tiếng Việt) | ~12s |
| **`vi-syllable`** | **30.983** | **16.061.041** | **5.197,7** | **77,54%** | **19,26s** (1 luồng) |
| **`vi-word` (`pyvi` + `VI_ABBREV`)** | **47.476** | **9.696.236** | **3.137,9** | **46,81%** (số từ ghép; nén 39,6% số token so với âm tiết) | **316,0s** (6 luồng) |

**Ví dụ minh họa trực tiếp từ dữ liệu `datasets/vbpl` (Truy vấn `qid=1` và Văn bản `doc=598`):**
- **Truy vấn `qid=1`:** *"Việc sử dụng tài sản công của cơ quan để quyên góp từ thiện có trái quy định của pháp luật không?"*
  - `porter`: `['vi', 'ng', 'ng', 'quan', 'quy', 'thi', 'tr', 'quy', 'nh', 'ph', 'lu', 'kh', 'ng']` → Hỏng toàn bộ các từ có dấu như *tài sản, từ thiện, trái, định*.
  - `vi-syllable`: `['việc', 'sử', 'dụng', 'tài', 'sản', 'công', 'cơ', 'quan', 'quyên', 'góp', 'thiện', 'trái', 'quy', 'định', 'pháp', 'luật']` → Nhận thấy **`"từ"`** trong *"từ thiện"* bị xóa vì trùng với giới từ *"từ"* trong danh sách stopword! Hệ quả: từ khóa còn lại là `"thiện"` khớp nhiễu với `df = 829` văn bản (như *"hoàn thiện"*, *"cải thiện"*).
  - `vi-word`: `['việc', 'sử_dụng', 'tài_sản', 'công', 'cơ_quan', 'quyên_góp', 'từ_thiện', 'trái', 'quy_định', 'pháp_luật']` → Tách từ trước khi lọc stopword bảo toàn nguyên vẹn **`"từ_thiện"`** (`df = 56`, tăng mạnh lực phân giải!) đồng thời gom `tài_sản`, `cơ_quan`, `quyên_góp`, `pháp_luật`.
- **Bảo toàn mã hiệu trong `doc=598` (*Nghị định số 100/2019/NĐ-CP*):** Cả `vi-syllable` và `vi-word` đều trích xuất nguyên vẹn term `100/2019/nđ-cp` thay vì bị xé thành `['100', '2019', 'nđ', 'cp']`.

#### d) Loại bỏ các phần không mang nội dung trước khi chọn term
Dựa trên cấu trúc văn bản ở mục 1.2, trước khi tách từ, hệ thống loại bỏ các thành phần của phần mở đầu và kết thúc không giúp phân biệt văn bản, kể cả các thành phần gây nhiễu hoặc ít giá trị. Phần mở đầu chỉ được xét trong đoạn trước chương hoặc điều đầu tiên, để không xóa nhầm nội dung các điều luật.

| Thành phần | Xử lý | Lý do |
| :--- | :---: | :--- |
| Quốc hiệu, tiêu ngữ | Xóa | Giống hệt nhau ở mọi văn bản nên không phân biệt được văn bản này với văn bản khác. |
| Tên cơ quan ban hành | Xóa (ít giá trị) | Đã có trong ký hiệu văn bản (`TT-BTC` = Bộ Tài chính); một cơ quan ban hành hàng trăm văn bản nên phân biệt kém. |
| Số, ký hiệu | **Giữ** | Mỗi văn bản một số hiệu; câu hỏi nêu số hiệu thì khớp đúng văn bản ngay. |
| Địa danh, ngày ban hành | Xóa | "Hà Nội, ngày… tháng… năm…" có ở gần như mọi văn bản; người hỏi hiếm khi hỏi theo ngày ký. |
| Tên văn bản | **Giữ** | Cô đọng đúng chủ đề văn bản, trùng nhiều với từ ngữ trong câu hỏi. |
| Căn cứ ban hành | Xóa (gây nhiễu) | Liệt kê tên và số hiệu các văn bản *khác*: hỏi về luật A thì mọi văn bản "căn cứ luật A" đều khớp nhầm. |
| Phần nội dung | **Giữ** | Câu trả lời cho câu hỏi nằm ở đây. |
| Chức vụ, họ tên, chữ ký | Xóa | Tên người ký và chức vụ không liên quan nội dung; người hỏi không tìm theo người ký. |
| Nơi nhận | Xóa | Danh sách cơ quan mang tính thủ tục ("Như trên; Lưu: VT"), làm văn bản khớp nhầm với câu hỏi có tên cơ quan. |
| Phụ lục, mẫu biểu | **Giữ** | Có nhiều chỗ trống vô nghĩa, nhưng câu hỏi về "mẫu đơn", "biểu phí" lại cần đúng phần này; có văn bản mà phần quy định chi tiết nằm ở phần đính kèm (xem trường hợp `qid=1377`, mục 5.3). |

Các thành phần bị xóa chiếm khoảng 2,75% số ký tự của toàn ngữ liệu. Tỷ lệ nhỏ vì mỗi thành phần chỉ dài vài dòng, nhưng chúng lặp lại ở hầu hết văn bản; riêng với các văn bản ngắn dạng "ban hành kèm theo", phần mở đầu và kết thúc có thể chiếm hơn một nửa văn bản. Bước này phải chạy trước tách từ và lọc stopword: các thành phần trên được nhận diện theo khối, còn stopword nằm xen trong câu và là một phần của từ ghép (*từ* trong *từ thiện*, *và* trong *Bộ Nông nghiệp và Phát triển nông thôn*), nên lọc stopword quá sớm sẽ làm hỏng bước tách từ.

---

### 3.2. Mô hình Truy xuất và Công thức Xếp hạng (`TF-IDF Cosine` vs `BM25` & `BM25-Positional`)

#### a) Đối chiếu lý thuyết và công thức
1. **Mô hình VSM – `TFIDF` (`query/query.py`):**
   Biểu diễn tài liệu và truy vấn bằng vector TF-IDF chuẩn hóa độ dài L2:
   $$w_{t,d} = (1 + \log_{10} tf_{t,d}) \cdot \log_{10}\left(\frac{N}{df_t}\right), \qquad \text{Score}_{\text{VSM}}(d, q) = \frac{\sum_{t \in q \cap d} w_{t,d} \cdot w_{t,q}}{\|\vec{d}\|_2 \cdot \|\vec{q}\|_2}$$
   *Ưu điểm:* Cài đặt đơn giản, chuẩn hóa góc vector. *Hạn chế trên VBPL:* Mẫu số $\|\vec{d}\|_2$ tỷ lệ với $\sqrt{\text{số từ phân biệt}}$ trong tài liệu; văn bản pháp luật đồ sộ nhiều chương mục có $\|\vec{d}\|_2$ rất lớn khiến điểm cosine bị kéo tụt trước các thông tư ngắn chỉ chứa vài lần lặp ngẫu nhiên của từ khóa.

2. **Mô hình 2-Poisson – `BM25` & mở rộng vị trí `BM25Positional` (`query/query.py`):**
   Áp dụng hàm Okapi BM25 với $k_1 = 1{,}2$, $b = 0{,}75$:
   $$\text{Score}_{\text{BM25}}(d, q) = \sum_{t \in q} \ln\left(1 + \frac{N - df_t + 0{,}5}{df_t + 0{,}5}\right) \cdot \frac{tf_{t,d} \cdot 2{,}2}{tf_{t,d} + 1{,}2\left(0{,}25 + 0{,}75 \cdot \frac{|d|}{\Delta}\right)}$$
   Để khắc phục hạn chế mất thứ tự từ của túi từ (khi các cụm danh từ pháp lý dài hơn 2 tiếng như *chứng chỉ lưu ký* vẫn bị `pyvi` tách thành `['chứng_chỉ', 'lưu', 'ký']`), **`BM25Positional`** thực hiện hai pha:
   - *Pha 1:* Chấm điểm toàn bộ tài liệu khớp bằng `BM25`.
   - *Pha 2:* Lấy top `rerank_k = 100` ứng viên tốt nhất, dùng thuật toán hai con trỏ tính tần số lân cận có thứ tự cho từng cặp term liên tiếp $(q_i, q_{i+1})$ trong cửa sổ $W = 4$:
     $$ptf(q_i, q_{i+1}, d) = \sum_{1 \le p_2 - p_1 \le 4} \frac{1}{p_2 - p_1}$$
     sau đó đưa qua hàm bão hòa BM25 với trọng số cặp $\text{IDF}_{\text{cặp}} = \frac{\text{IDF}(q_i) + \text{IDF}(q_{i+1})}{2}$ và cộng trọng số $\alpha = 0{,}5$:
     $$\text{Score}_{\text{BM25-Pos}}(d, q) = \text{Score}_{\text{BM25}}(d, q) + \alpha \sum_{i=1}^{|q|-1} \text{IDF}_{\text{cặp}}(q_i, q_{i+1}) \cdot \frac{ptf \cdot (k_1 + 1)}{ptf + k_1(1 - b + b \frac{|d|}{\Delta})}$$

3. **Mô hình Ngôn ngữ Uni-gram – `LMDirichlet` (`query/query.py`, `Slide-08-01`):**
   Mỗi tài liệu $d$ được xem như một mô hình ngôn ngữ sinh từ $M_d$ với làm trơn **Dirichlet Prior** [1, Slide 08; 10] ($\mu = 2000$, $p(t \mid D) = F_t / \sum_{v \in V} F_v$):
   $$p(t \mid M_d) = \frac{tf_{t,d} + \mu \cdot p(t \mid D)}{|d| + \mu}, \qquad \text{RSV}_{\text{LM}}(d, q) = \sum_{t \in q \cap d} \ln\!\left(1 + \frac{tf_{t,d}}{\mu \cdot p(t \mid D)}\right) + |q| \cdot \ln\!\left(\frac{\mu}{|d| + \mu}\right)$$

4. **Phản hồi liên quan giả – `BM25PRF` (`query/query.py`, `Slide-07-01`):**
   Theo quy trình Pseudo-Relevance Feedback [1, Slide 07; 8], pha 1 lấy top $M = 5$ tài liệu đứng đầu làm tập giả định liên quan, tính **Robertson Offer Weight** $\text{OW}(t) = r_t \cdot w_{\text{RSJ}}(t)$ cho các term đồng xuất hiện ($r_t \ge 2$, $df_t \le 0{,}25N$), chọn top $E = 10$ term mở rộng câu truy vấn với hệ số giảm chấn $\beta = 0{,}25$ để chạy pha 2.

#### b) Ví dụ tính tay từ dữ liệu thực tế `vbpl` (`qid=2933`)
- **Truy vấn `qid=2933`:** *"Trách nhiệm của cổ đông, nhà đầu tư sở hữu chứng chỉ lưu ký được quy định như thế nào?"*
- **Term (`vi-word`):** `['trách_nhiệm', 'cổ_đông', 'nhà', 'đầu_tư', 'sở_hữu', 'chứng_chỉ', 'lưu', 'ký', 'quy_định']` ($N = 3.090$, $\Delta = 3.134{,}98$, $\|\vec{q}\|_2 = 1{,}8427$).
- Xét 3 văn bản thực tế từ kết quả chạy `vbpl-vi-word`:
  - **`doc=1153` (Tài liệu đúng – Ground Truth):** *Nghị định 155/2020/NĐ-CP Hướng dẫn Luật Chứng khoán*, $|d| = 87.992$, $\|\vec{d}\|_2 = 90{,}4211$.
  - **`doc=942` (Nhiễu ngắn – Rank 1 của TF-IDF):** *Thông tư 131/2010/TT-BTC Quy chế góp vốn mua cổ phần*, $|d| = 3.532$, $\|\vec{d}\|_2 = 25{,}3893$.
  - **`doc=3079` (Nhiễu dài – Rank 1 của BM25):** *Thông tư 98/2020/TT-BTC Quản lý quỹ đầu tư chứng khoán*, $|d| = 46.886$, $\|\vec{d}\|_2 = 84{,}9998$.

Bảng đóng góp điểm từng term thực tế (trích xuất trực tiếp từ chỉ mục `vbpl-vi-word`):

| Term $t$ | $df_t$ | $\text{idf}_{10}$ | $\text{idf}_{\text{BM25}}$ | $tf_{1153}$ ($w_{\text{tfidf}}$ / $\text{bm25}$) | $tf_{942}$ ($w_{\text{tfidf}}$ / $\text{bm25}$) | $tf_{3079}$ ($w_{\text{tfidf}}$ / $\text{bm25}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `trách_nhiệm` | 2.964 | 0,0181 | 0,0418 | 197 (0,0596 / 0,0814) | 38 (0,0466 / 0,0889) | 171 (0,0585 / 0,0851) |
| `cổ_đông` | 113 | 1,4369 | 3,3044 | 534 (5,3560 / 6,9377) | 42 (3,7693 / 7,0492) | 275 (4,9419 / 6,9234) |
| `nhà` | 1.092 | 0,4517 | 1,0400 | 376 (1,6150 / 2,1424) | 117 (1,3860 / 2,2626) | 769 (1,7554 / 2,2478) |
| `đầu_tư` | 1.332 | 0,3655 | 0,8414 | 1.111 (1,4785 / 1,8095) | 142 (1,1520 / 1,8342) | 2.050 (1,5757 / 1,8388) |
| `sở_hữu` | 822 | 0,5751 | 1,3239 | 441 (2,0959 / 2,7530) | 25 (1,3790 / 2,7671) | 175 (1,8650 / 2,7003) |
| `chứng_chỉ` | 643 | 0,6817 | 1,5693 | 543 (2,5462 / 3,2973) | 6 (1,2123 / 2,8323) | 504 (2,5241 / 3,3608) |
| `lưu` | 1.167 | 0,4229 | 0,9736 | 773 (1,6443 / 2,0734) | 1 (0,4229 / 0,9257) | 251 (1,4377 / 2,0307) |
| `ký` | 2.259 | 0,1360 | 0,3134 | 966 (0,5421 / 0,6716) | 2 (0,1770 / 0,4160) | 364 (0,4845 / 0,6643) |
| `quy_định` | 3.080 | 0,0014 | 0,0034 | 1.144 (0,0057 / 0,0073) | 64 (0,0040 / 0,0073) | 844 (0,0055 / 0,0074) |
| **Tổng TF-IDF Cosine** | — | — | — | **0,0761 (Rank 66)** | **0,1771 (Rank 1)** | **0,0762 (Rank 64)** |
| **Tổng BM25** | — | — | — | **19,7737 (Rank 2)** | **18,1834** | **19,8584 (Rank 1)** |
| **Tổng BM25-Pos** | — | — | — | **24,7856 (Rank 1)** | **21,4576** | **23,7070 (Rank 4+)** |

**Diễn giải phép tính:**
1. *Vì sao TF-IDF thất bại (Rank 66)?* Dù văn bản đúng `1153` chứa *"cổ_đông"* 534 lần và *"chứng_chỉ"* 543 lần, tích vô hướng $\langle \vec{d}_{1153}, \vec{q} \rangle = 12{,}68$ cao gấp ~1,53 lần $\langle \vec{d}_{942}, \vec{q} \rangle = 8{,}29$, nhưng khi chia cho $\|\vec{d}_{1153}\|_2 = 90{,}4211$ thì chỉ còn $0{,}0761$, thua xa văn bản ngắn `942` vốn chỉ có $\|\vec{d}_{942}\|_2 = 25{,}3893$ ($0{,}1771$).
2. *Vì sao BM25 cứu được lên Rank 2 nhưng vẫn thua `3079` ở Rank 1?* BM25 khử được bẫy độ dài nhờ mẫu số $tf + k_1(1 - b + b|d|/\Delta)$, đẩy `1153` (`19,7737`) vượt hẳn `942` (`18,1834`). Tuy nhiên, do không xét vị trí, Thông tư quỹ `3079` (chứa *"chứng chỉ hành nghề"* + *"lưu ký tài sản quỹ"* rời rạc) đạt `19,8584`, nhỉnh hơn `1153` đúng `0,085` điểm.
3. *Cách `BM25-Positional` đưa `1153` lên Rank 1:* Ở pha tái xếp hạng vị trí, `1153` chứa 179 cụm liên tiếp `chứng_chỉ -> lưu -> ký` và chuỗi `trách_nhiệm -> cổ_đông -> nhà -> đầu_tư -> sở_hữu`, nhận thêm $+5{,}012$ điểm lân cận (tổng **24,7856**), bỏ xa `3079` (`23,7070`, không có cụm *"chứng chỉ lưu ký"* nào)!

---

### 3.3. Cấu trúc Chỉ mục và Thuật toán Xử lý Truy vấn (`InvertedIndex` vs `PositionalIndex`)

#### a) Thuật toán lập chỉ mục và nén Variable-Byte
Cả hai lớp trong `source-code/index/index.py` đều lập chỉ mục 1-pass từ cặp `(docid, text)` giữ thứ tự tài liệu:
- **`InvertedIndex`:** Lưu `{term: [(docid, tf), ...]}` và `_doc_len`.
- **`PositionalIndex`:** Ghi nhận danh sách vị trí tăng dần `[pos_1, pos_2, ...]` khi duyệt token; áp dụng **mã hóa khoảng cách (Gap Encoding)** và nén **Variable-Byte (`_vbyte_encode_gaps`)** (mỗi số gap tách 7 bit/byte, bit 7 làm cờ kết thúc `0x80`). Nhờ vậy, `vbpl-vi-word-pos.pkl` chứa trọn vẹn 9,68 triệu vị trí trên 3.090 văn bản chỉ nặng **27,16 MiB** (dưới xa giới hạn 99 MiB của GitHub).

#### b) Thuật toán xử lý truy vấn (Term-at-a-Time & Two-Pointer Positional Intersection)
- **Với `InvertedIndex` (`TFIDF`, `BM25`):** Duyệt từng term $t \in q$ (*Term-at-a-Time*), tra danh sách posting $(docid, tf)$, cộng dồn điểm vào bảng băm tích lũy `acc[docid]`, cuối cùng sắp xếp giảm dần theo điểm. Chi phí tỷ lệ với $\sum_{t \in q} df_t$.
- **Với `PositionalIndex` (`phrase_search` và `BM25Positional`):**
  - *Truy vấn cụm từ chính xác / cửa sổ $k$ (`phrase_search`):* Giao hai danh sách posting đã sắp thứ tự tài liệu bằng hai con trỏ $(i, j)$; với mỗi `docid` chung, giải mã VByte và chạy phép giao hai con trỏ vị trí (`_intersect_positions`) tìm mọi cặp $1 \le pos_b - pos_a \le \text{max\_gap}$. Độ phức tạp tuyến tính $O(|P_1| + |P_2| + \text{len}(pos))$.
  - *Tối ưu Pha 2 của `BM25Positional`:* Thay vì tìm kiếm nhị phân lặp lại cho từng cặp $(t_1, t_2)$ trên 100 ứng viên hàng đầu (từng gây tốn >20 phút CPU ở bản nháp), thuật toán quét tuyến tính một lượt trên danh sách posting của các term truy vấn, chỉ giải mã VByte khi `docid` thuộc tập `top_set` (100 ứng viên top BM25), rút ngắn toàn bộ 3.053 truy vấn `vbpl-vi-word` xuống chỉ **50,0 giây** (~18,8 ms/câu).

#### c) Ví dụ minh họa thực tế từ `vbpl` (`qid=2933`: cụm `"chứng_chỉ lưu ký"`)
Trích từ `vbpl-vi-word-pos.pkl`:
- **`doc=1153`:** `chứng_chỉ`: `[..., 584, 597, 859, 870, ...]`, `lưu`: `[..., 585, 598, 607, 860, 871, ...]`, `ký`: `[..., 586, 599, 608, 861, 872, ...]` → Giao vị trí $(584 \to 585 \to 586)$, $(597 \to 598 \to 599)$, $(859 \to 860 \to 861)$ cho **179 lần khớp cụm chính xác**.
- **`doc=3079`:** `chứng_chỉ`: `[236, 252, 270, 305, 341, 355, ...]`, `lưu`: `[139, 142, 557, 595, ...]`, `ký`: `[140, 143, 234, 242, 248, 558, ...]` → Hai từ `lưu -> ký` đứng cạnh nhau (`139->140`), nhưng `chứng_chỉ` không bao giờ đứng trước `lưu` trong cửa sổ $W=4$ → **0 lần khớp cụm 3 từ**.
- **`doc=942`:** `chứng_chỉ`: `[527, 536, 540, 544, 1354, 1393]`, `lưu`: `[3523]`, `ký`: `[405, 3449]` → Không hề đồng xuất hiện gần nhau → **0 lần khớp cụm**.

---

## CHƯƠNG 4. CÀI ĐẶT CHƯƠNG TRÌNH

Chương trình tuân thủ chặt chẽ cấu trúc thư mục và quy tắc cài đặt thủ công trong `RULES.md`:

| Tệp mã nguồn | Thành phần cài đặt | Chức năng chính |
| :--- | :--- | :--- |
| [`source-code/terms/vi_stopwords.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/terms/vi_stopwords.py) | `VI_STOPWORDS`, `VI_ABBREV` | Tập từ dừng tiếng Việt đơn/ghép và 25 từ viết tắt pháp lý phổ quát (`BH`, `BHXH`, `CCCD`, `UBND`, `VN`...). |
| [`source-code/terms/terms.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/terms/terms.py) | `PorterTerms`, `SnowballTerms`, `ViSyllableTerms`, `ViWordTerms` | 2 chiến lược chọn term tiếng Anh (`porter` vs `snowball`) và 2 chiến lược tiếng Việt (`vi-syllable` vs `vi-word`). |
| [`source-code/index/index.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/index/index.py) | `InvertedIndex`, `PositionalIndex`, `_vbyte_encode_gaps`, `_intersect_positions` | Lập chỉ mục thủ công lưu tại `index/storage/*.pkl` (tất cả $< 35\text{ MiB}$), hỗ trợ truy vấn từ đơn và giao cụm từ vị trí. |
| [`source-code/query/query.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/query/query.py) | `TFIDF`, `BM25`, `LMDirichlet`, `BM25Positional`, `BM25PRF` | Cài đặt thủ công 5 mô hình xếp hạng theo slide CS419 (VSM, 2-Poisson BM25, Dirichlet LM, Proximity & PRF). |
| [`source-code/pipeline.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/pipeline.py) | `Dataset`, `Pipeline` | Kết nối thống nhất `TermStrategy`, `InvertedIndex`/`PositionalIndex` và `RankingModel`. |
| [`source-code/eval/eval.py`](file:///D:/New%20folder/CS419-VietLaw/source-code/eval/eval.py) | `Evaluator`, `Report`, CLI `--terms --model --index` | Chấm điểm đầy đủ `MAP, P, R, F1, 11pt MAP` trên mọi bộ dữ liệu và xuất từng truy vấn ra `miscellaneous/runs/*.tsv`. |

---

## CHƯƠNG 5. THỰC NGHIỆM, ĐÁNH GIÁ VÀ PHÂN TÍCH LỖI

### 5.1. Kết quả đánh giá bắt buộc trên bộ ngữ liệu chuẩn Cranfield (`MAP, P, R, F1`)
Chạy trực tiếp qua `eval/eval.py` trên cả hai chiến lược tiếng Anh (`porter` vs `snowball`, lưu chi tiết tại `miscellaneous/runs/`):

| Tập Cranfield | Term | Chỉ mục | Mô hình | MAP | P (toàn DS) | R (toàn DS) | F1 (toàn DS) | 11pt MAP | Test 80% MAP | 5-Fold MAP | Dung lượng |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cran` (225 Q) | `porter` | `inv` | `tfidf` | 0,2735 | 0,0084 | 0,9601 | 0,0166 | 0,2935 | 0,2778 | 0,2735 ± 0,0269 | 0,75 MiB |
| `cran` (225 Q) | `porter` | `inv` | `lm-dir` | 0,2645 | 0,0084 | 0,9601 | 0,0166 | 0,2838 | 0,2578 | 0,2645 ± 0,0433 | 0,75 MiB |
| `cran` (225 Q) | `porter` | `inv` | `bm25` | 0,3052 | 0,0084 | 0,9601 | 0,0166 | 0,3295 | 0,3069 | 0,3052 ± 0,0394 | 0,75 MiB |
| `cran` (225 Q) | `porter` | `pos` | `bm25-pos` | 0,3060 | 0,0084 | 0,9601 | 0,0166 | 0,3281 | 0,3112 | 0,3060 ± 0,0341 | 1,12 MiB |
| **`cran` (225 Q)** | **`porter`** | **`inv`** | **`bm25-prf`** | **0,3262** | 0,0069 | **0,9878** | 0,0137 | **0,3517** | **0,3331** | **0,3262 ± 0,0366** | 0,75 MiB |
| `cran` (225 Q) | `snowball` | `inv` | `bm25` | 0,3003 | 0,0084 | 0,9601 | 0,0165 | 0,3243 | 0,3016 | 0,3003 ± 0,0356 | 0,80 MiB |
| `cran` (225 Q) | `snowball` | `inv` | `bm25-prf` | 0,3206 | 0,0069 | 0,9871 | 0,0137 | 0,3447 | 0,3273 | 0,3206 ± 0,0416 | 0,80 MiB |
| `full` (543 Q) | `porter` | `inv` | `tfidf` | 0,2013 | 0,0043 | 0,9530 | 0,0070 | 0,2159 | — | — | 7,10 MiB |
| `full` (543 Q) | `porter` | `inv` | `lm-dir` | 0,2372 | 0,0043 | 0,9530 | 0,0070 | 0,2532 | — | — | 7,10 MiB |
| `full` (543 Q) | `porter` | `inv` | `bm25` | 0,2583 | 0,0043 | 0,9530 | 0,0070 | 0,2754 | — | — | 7,10 MiB |
| `full` (543 Q) | `porter` | `pos` | `bm25-pos` | 0,2578 | 0,0043 | 0,9530 | 0,0070 | 0,2748 | — | — | 10,26 MiB |
| `full` (543 Q) | `porter` | `inv` | `bm25-prf` | 0,2702 | 0,0017 | 0,9855 | 0,0034 | 0,2879 | — | — | 7,10 MiB |
| **`full` (543 Q)** | **`snowball`** | **`inv`** | **`bm25-prf`** | **0,2707** | 0,0017 | **0,9869** | 0,0034 | **0,2884** | — | — | 7,27 MiB |

*Nhận xét trên Cranfield:* Trên bộ `cran` (truy vấn có nhiều tài liệu liên quan chia sẻ chặt thuật ngữ hàng không), **`BM25PRF`** nâng MAP lên **`0,3262`** (`+2,10%` so với `BM25`, Recall đạt `0,9878`, `11pt MAP = 0,3517`). Trên tập `full` (24.610 văn bản đa chủ đề), **`SnowballTerms + BM25PRF`** đạt cao nhất (**MAP `0,2707`**), trong khi `LMDirichlet` ($\mu = 2000$) vượt `TF-IDF` `+3,59%` trên `full` nhưng bị làm trơn quá mức trên bản tóm tắt ngắn 91 từ của `cran`.

### 5.2. Kết quả đánh giá trên ngữ liệu chính VBPL (3.090 văn bản, 3.053 truy vấn)
*(Mọi mô hình đều không giám sát, không đọc `qrels.json` khi lập chỉ mục hay xếp hạng; kèm kiểm chứng ổn định `Test 80%` = 2.443 câu và `5-Fold` với `seed=42`)*

| Chiến lược Term | Chỉ mục | Mô hình | MAP | P (toàn DS) | R (toàn DS) | F1 (toàn DS) | 11pt MAP | Test 80% MAP | 5-Fold MAP | Thời gian | Dung lượng |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `porter` (baseline) | `inv` | `tfidf` | 0,0455 | 0,0005 | 0,9934 | 0,0009 | 0,0453 | 0,0437 | 0,0455 ± 0,0041 | 16,3s | 2,82 MiB |
| `porter` (baseline) | `inv` | `bm25` | 0,1839 | 0,0005 | 1,0000 | 0,0008 | 0,1840 | 0,1861 | 0,1839 ± 0,0128 | 38,8s | 2,82 MiB |
| `vi-syllable` | `inv` | `tfidf` | 0,2354 | 0,0003 | 1,0000 | 0,0007 | 0,2356 | 0,2349 | 0,2354 ± 0,0195 | 28,1s | 10,65 MiB |
| `vi-syllable` | `inv` | `bm25` | 0,6486 | 0,0003 | 1,0000 | 0,0007 | 0,6490 | 0,6455 | 0,6486 ± 0,0196 | 30,7s | 10,65 MiB |
| `vi-syllable` | `inv` | `lm-dir` | 0,7122 | 0,0003 | 1,0000 | 0,0007 | 0,7125 | 0,7104 | 0,7122 ± 0,0180 | 38,2s | 10,65 MiB |
| `vi-syllable` | `pos` | `bm25-pos` | 0,7493 | 0,0003 | 1,0000 | 0,0007 | 0,7497 | 0,7436 | 0,7493 ± 0,0156 | 167,7s | 34,33 MiB |
| `vi-word` (+`VI_ABBREV`) | `inv` | `tfidf` | 0,3566 | **0,0011** | 0,9995 | **0,0016** | 0,3569 | — | — | 17,3s | 11,33 MiB |
| `vi-word` (+`VI_ABBREV`) | `inv` | `bm25` | 0,7505 | **0,0011** | 0,9995 | **0,0016** | 0,7508 | 0,7527 | 0,7505 ± 0,0129 | **17,1s** | 11,33 MiB |
| `vi-word` (+`VI_ABBREV`) | `inv` | `lm-dir` | 0,7717 | **0,0011** | 0,9995 | **0,0016** | 0,7721 | 0,7722 | 0,7717 ± 0,0196 | **17,1s** | 11,33 MiB |
| **`vi-word` (+`VI_ABBREV`)** | **`pos`** | **`bm25-pos`** | **0,8020** | **0,0011** | 0,9995 | **0,0016** | **0,8023** | **0,8035** | **0,8020 ± 0,0131** | **45,5s** | **27,16 MiB** |
| `vi-word` (+`VI_ABBREV`) | `inv` | `bm25-prf` | 0,6688 | 0,0010 | **0,9998** | 0,0014 | 0,6694 | 0,6723 | 0,6688 ± 0,0213 | 38,4s | 11,33 MiB |
| `vi-word` (+`VI_ABBREV`) | `pos` | `bm25-prf` | 0,7516 | 0,0010 | **0,9998** | 0,0014 | 0,7522 | 0,7538 | 0,7516 ± 0,0172 | 111,1s | 27,16 MiB |

**Các phát hiện định lượng chính từ thực nghiệm:**
1. **Tác động của chọn Term tiếng Việt và `VI_ABBREV`:** Chuyển từ `porter` sang `vi-syllable` tăng MAP trên `BM25` từ `0,1839` lên `0,6486` (+46,47%). Chuyển tiếp sang `vi-word` kết hợp `VI_ABBREV` đưa `BM25` lên `0,7505` (+10,19% MAP so với âm tiết), đồng thời **tăng tốc độ truy vấn ~2 lần** và **giảm dung lượng Positional Index 20,9%** (27,16 MiB vs 34,33 MiB). Riêng `VI_ABBREV` nâng `vi-word + bm25-pos` từ `0,7978` vượt ngưỡng **`0,8020`** (`Test 80% = 0,8035`).
2. **Tác động của Mô hình Xếp hạng (`TF-IDF` vs `BM25` vs `LM-Dirichlet`):** Trên ngữ liệu VBPL dài ($\Delta = 3.138$ từ), **`LMDirichlet`** ($\mu = 2000$) đạt **`0,7122`** trên `vi-syllable` (+6,36% so với `BM25`) và **`0,7717`** trên `vi-word` (+2,12% so với `BM25`) chỉ dùng `InvertedIndex` trong 17,1 giây — vượt trội hơn hẳn `TF-IDF` (`0,3566`) nhờ cơ chế làm trơn theo phân phối nền toàn tập không phạt quá mức văn bản dài.
3. **Tác động của Chỉ mục Vị trí (`PositionalIndex`):** Ràng buộc thứ tự cụm từ đưa **`vi-word + bm25-pos`** đạt đỉnh toàn hệ thống **MAP `0,8020`** (`11pt MAP = 0,8023`).
4. **Phân tích đối nghịch của `BM25PRF` trên Cranfield vs VBPL (Topic Drift):** `BM25PRF` tăng mạnh MAP trên Cranfield (+2,10% trên `cran`, +1,24% trên `full`) vì mỗi câu hỏi Cranfield có nhiều tài liệu liên quan đồng nhất chủ đề. Ngược lại trên VBPL, mỗi câu hỏi trung bình chỉ có **1,02 tài liệu đúng**, nên trong top 5 văn bản phản hồi giả có tới 4 văn bản nhiễu dài hàng nghìn từ gây **trôi chủ đề (topic drift)**, khiến Recall nhích lên `0,9998` nhưng MAP giảm từ `0,8020` xuống `0,7516`.
5. **Giải thích giá trị $P$ và $F_1$ trên toàn tập kết quả:** Vì `Evaluator` tính $P, R, F_1$ trên toàn danh sách xếp hạng (~2.797–3.057 văn bản khớp phép tuyển OR khi $|R_i| \approx 1{,}02$), $P$ toàn cục dao động `0,0003–0,0011`. Dù vậy, `vi-word` vẫn nâng $P$ và $F_1$ toàn cục lên **gấp 2–3 lần** `vi-syllable`.

### 5.3. Diễn giải các trường hợp Tốt và Xấu trên VBPL

#### A. Các trường hợp Tốt (Rank 1 ở hệ thống tốt nhất `vi-word + bm25-pos`)
1. **`qid=2933` (`doc=1153`, Nghị định 155/2020/NĐ-CP):** *"Trách nhiệm của cổ đông, nhà đầu tư sở hữu chứng chỉ lưu ký được quy định như thế nào?"*
   - *Diễn tiến thứ hạng:* `porter+bm25` = Rank **2.278** $\rightarrow$ `vi-word+tfidf` = Rank **66** $\rightarrow$ `vi-word+bm25` = Rank **2** $\rightarrow$ `vi-word+bm25-pos` = **Rank 1** ($AP = 1{,}0000$).
   - *Nguyên nhân thành công:* Văn bản chứa 179 lần chính xác chuỗi `chứng_chỉ lưu ký` và ngữ cảnh `cổ_đông -> nhà đầu_tư -> sở_hữu`, giúp `BM25Positional` tách hẳn khỏi tài liệu nhiễu `3079` (*Thông tư quản lý quỹ*) nơi các từ này chỉ đứng rời rạc.
2. **`qid=1462` (`doc=2919`, Nghị định 82/2020/NĐ-CP):** *"Tổ chức không có chức năng tư vấn pháp luật mà hoạt động tư vấn pháp luật thì sẽ bị phạt bao nhiêu?"*
   - *Diễn tiến thứ hạng:* `porter` = **2.128** $\rightarrow$ `tfidf` = **78** $\rightarrow$ `bm25` = **6** $\rightarrow$ `bm25-pos` = **Rank 1**.
   - *Nguyên nhân thành công:* `vi-word` giữ đúng cụm `tư_vấn`, `chức_năng`, `pháp_luật` (cụm *"tư vấn pháp luật"* được định khung trong cửa sổ vị trí 2 từ), vượt qua các nghị định xử phạt ngắn ở lĩnh vực khác (`3027`, lĩnh vực khoa học công nghệ).
3. **`qid=2312` (`doc=598`, Nghị định 100/2019/NĐ-CP):** *"Sử dụng giấy phép lái tàu giả, bị phạt đến 6 triệu đồng?"*
   - *Diễn tiến thứ hạng:* `porter` = **2.136** $\rightarrow$ `tfidf` = **56** $\rightarrow$ `bm25` = **2** $\rightarrow$ `bm25-pos` = **Rank 1**.
   - *Nguyên nhân thành công:* Nghị định 100/2019 dài 320.394 ký tự nên bị TF-IDF Cosine phạt nặng trước Thông tư phí lệ phí `1465` (dài 7.737 ký tự). BM25 cân bằng lại độ dài và cụm vị trí *"giấy_phép lái tàu"* đưa `598` lên hạng đầu.

#### B. Các trường hợp Xấu (Bỏ sót hoặc Rank > 200 ngay cả với `vi-word + bm25-pos`)
1. **Khoảng trống từ đồng nghĩa và văn phong đời thường (`qid=939`, `doc=3008` Bộ luật Dân sự 91/2015/QH13, Rank 238):**
   - *Truy vấn:* *"Phạt cọc gấp đôi thì có đúng quy định pháp luật?"*
   - *Chẩn đoán thực tế từ chỉ mục:* Trong Bộ luật Dân sự `3008`, hai term **`cọc`** và **`gấp`** có **`tf = 0`** hoàn toàn! Bộ luật sử dụng thuật ngữ chuẩn *"đặt_cọc"* (`tf = 17`) và diễn đạt quy phạm *"một khoản tiền tương đương giá trị tài sản đặt cọc"* (`tương_đương`, `tf = 7`) thay cho cụm khẩu ngữ *"phạt cọc gấp đôi"*. Trong khi đó, Nghị định `3067` (biên giới quốc gia) có từ *"phạt"* (164 lần) và *"cọc"* (trong *cọc mốc*, 5 lần) nên leo lên Rank 1.
2. **Từ viết tắt kết hợp mất thông tin số lượng (`qid=765`, `doc=753` Nghị định 115/2015/NĐ-CP về BHXH; và `qid=2009`, `doc=2699` Thông tư 60/2021/TT-BCA về CCCD):**
   - *Truy vấn `qid=765`:* *"Làm 5 tháng có được rút tiền BH?"* — Trước khi thêm `VI_ABBREV`, `753` đứng ở **Rank 333** vì `bh=0, rút_tiền=0`; sau khi chuẩn hóa `BH -> bảo_hiểm`, `753` nhảy vọt **297 bậc lên Rank 36** (vẫn chưa lên Rank 1 do khác biệt từ vựng *"rút tiền"* vs *"hưởng bảo hiểm xã hội một lần"* và con số `5` bị lọc).
   - *Truy vấn `qid=2009`:* *"Nam để tóc dài thì có được làm CCCD không?"* — Sau khi chuẩn hóa `CCCD -> căn_cước công_dân`, `2699` nhảy vọt **871 bậc từ Rank 878 lên Rank 7**.
3. **Văn bản ban hành tách rời Phụ lục/Quy định đính kèm (`qid=1377`, `doc=2281` Thông tư 40/2012/TT-BGDĐT, Bị bỏ sót `-1`):**
   - *Truy vấn:* *"Những ai được miễn thi thực hành kỹ năng quân sự?"*
   - *Chẩn đoán thực tế từ văn bản:* `doc=2281` chỉ chứa phần **văn bản ban hành gồm 3 Điều** (2.128 ký tự: *"Điều 1. Ban hành kèm theo Thông tư này Quy định tổ chức dạy, học..."*), không kèm theo nội dung Quy định chi tiết phía sau — toàn bộ các term *"miễn, thi, thực hành, kỹ năng, quân sự"* đều vắng mặt trong văn bản đã cào, khiến mọi mô hình từ khóa đều không thể khớp.
4. **Nhiễu dữ liệu gán nhãn/trích xuất trong tập nguồn VBPL (`qid=944`, `doc=1954`, Rank 1.964):**
   - *Truy vấn:* *"Ai có thẩm quyền phê duyệt Điều lệ Hiệp hội công chứng viên VN?"*
   - *Chẩn đoán:* Dữ liệu `1954` bị trộn phần tiêu đề của Nghị định thành lập văn phòng công chứng ở Thừa Thiên Huế với phần thân của *Quyết định 40/2021/QĐ-UBND về giám định tư pháp*, hoàn toàn không chứa *"điều lệ"* hay *"hiệp hội"*, dẫn tới thứ hạng thấp ở tất cả các mô hình (và có cả yếu tố viết tắt `"VN"` vs `"Việt Nam"`).

---

## CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Đồ án đã cài đặt hoàn chỉnh và đánh giá khách quan (không giám sát, không rò rỉ nhãn, kiểm chứng ổn định `Test 80%` và `5-Fold`) toàn bộ chuỗi truy xuất thông tin trên cả hai nhánh **Cranfield tiếng Anh** (`porter` vs `snowball`) và **VBPL tiếng Việt** (`vi-syllable` vs `vi-word + VI_ABBREV`), so sánh `InvertedIndex` vs `PositionalIndex` nén Variable-Byte cùng 5 mô hình theo đúng slide bài giảng (`TFIDF`, `BM25`, `LMDirichlet`, `BM25Positional`, `BM25PRF`). Trên **VBPL**, cấu hình **`vi-word + PositionalIndex + BM25Positional`** đạt đỉnh **MAP `0,8020`** (`Test 80% = 0,8035`, `11pt MAP = 0,8023`, tăng **+61,81%** so với baseline `porter+bm25`), trong khi trên **Cranfield**, **`BM25PRF`** đạt đỉnh **MAP `0,3262`** (`cran`) và **`0,2707`** (`full`).

**Hướng cải tiến rút ra trực tiếp từ phân tích lỗi:**
1. Mở rộng **từ điển đồng nghĩa pháp lý – khẩu ngữ** (ví dụ `cọc -> đặt_cọc`, `rút_tiền -> hưởng một_lần`) và giữ lại số ngắn gắn đơn vị thời gian/mức phạt (`5 tháng`, `6 triệu`).
2. Kết hợp **Hybrid Search** (BM25/LM-Dirichlet + Dense Bi-encoder tiếng Việt/Anh trên chỉ mục HNSW theo `Slide-05-02`) để giải quyết triệt để nhóm câu hỏi diễn đạt lại hoàn toàn (paraphrase).

---

## TÀI LIỆU THAM KHẢO

[1] Nguyễn Trọng Chỉnh. *Bài giảng môn Truy xuất Thông tin (CS419): Chương 1 – Dẫn nhập, Chương 2 – Đánh giá hệ truy xuất thông tin, Chương 4 – Mô hình xác suất, Chương 5 – Search Engine, Đề tài đồ án*. Trường Đại học Công nghệ Thông tin, ĐHQG-HCM (`slides/`).  
[2] Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.  
[3] Salton, G., Wong, A., & Yang, C. S. (1975). A vector space model for automatic indexing. *Communications of the ACM*, 18(11), 613–620.  
[4] Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137.  
[5] Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.  
[6] van Rijsbergen, C. J. (1979). *Information Retrieval* (2nd ed.). Butterworths.  
[7] Robertson, S. E., & Walker, S. (1994). Some simple effective approximations to the 2-Poisson model for probabilistic weighted retrieval. *Proceedings of SIGIR '94*, pp. 232–241.  
[8] Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.  
[9] Tran, V. T. (2017). *PyVi: Vietnamese Tokenizer (CRF-based Word Segmentation)*. https://github.com/trungtv/pyvi  
[10] Zhai, C., & Lafferty, J. (2001). A study of smoothing methods for language models applied to ad hoc information retrieval. *Proceedings of SIGIR '01*, pp. 334–342.  
[11] Chính phủ (2016). *Nghị định số 34/2016/NĐ-CP quy định chi tiết một số điều và biện pháp thi hành Luật Ban hành văn bản quy phạm pháp luật* (sửa đổi, bổ sung bởi Nghị định số 154/2020/NĐ-CP).
