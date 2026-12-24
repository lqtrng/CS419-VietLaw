# Pipeline đã chốt (theo slide mục 4)

Chốt ngày 2026-12-25. Mọi số đo trên vbpl: 3.090 tài liệu, 3.053 truy vấn.

## Tổng quan

1. **Nhánh lexical:** BM25, rồi rerank theo vị trí.
2. **Nhánh semantic:** xếp hạng bằng vector, rồi rerank bằng cross-encoder.
3. **Kết hợp hai nhánh:** RRF với **w = 0.5**.

## Chọn term: `best-strat`

Tên cũ là `vi-legal`. Các strat khác giữ lại để so sánh. Các bước:

1. Bỏ phần thủ tục của văn bản: quốc hiệu, căn cứ ban hành, chữ ký, nơi nhận.
2. Giữ nguyên số hiệu văn bản, mở rộng từ viết tắt.
3. Tách từ và nhận diện tên riêng bằng VnCoreNLP.
4. Ghép thuật ngữ theo từ điển pháp luật.
5. Bỏ stopword, số thuần túy và term một ký tự.

## Nhánh lexical

**Bước 1. BM25:** duyệt posting của từng term, cộng dồn điểm cho từng tài liệu.

**Bước 2. Rerank theo vị trí**, trên 100 tài liệu đứng đầu. Với mỗi cặp term liền kề (q_i, q_{i+1}) của câu truy vấn:

    ptf_i = tổng 1 / (p_{i+1} - p_i),  với 1 <= p_{i+1} - p_i <= 4
    score(d, q) = BM25(d, q) + α · tổng ptf_i · (k + 1) / (ptf_i + K_d)

- α = 0.5; K_d = k(1 - b + b·|d|/avgdl) như trong BM25.
- Không nhân idf của cặp term.

**Chỉ mục:** dùng positional index. Tắt positional nghĩa là brute force: quét từng term của 100 tài liệu đầu để tìm vị trí. Kết quả phải giống hệt, chỉ khác chi phí.

| | Inverted (brute force) | Positional |
|---|---|---|
| Tạo chỉ mục (không gồm tách term) | 0.52 giây | 1.46 giây |
| Dung lượng | 12.6 MB | 27.7 MB |
| Mỗi truy vấn | 20.1 ms | 3.4 ms |
| MAP | 0.8034 | 0.8034 |

Brute force cần lưu thêm 35 MB tài liệu đã tách term. Thời gian truy vấn được đo trước khi bỏ idf của cặp term.

## Nhánh semantic

**Bước 1. Vector:** chia tài liệu thành đoạn theo điều luật, mã hóa bằng BGE-M3 (1024 chiều). Điểm của tài liệu là cosine cao nhất trong các đoạn của nó.

**Bước 2. Rerank bằng cross-encoder** (bge-reranker-v2-m3), trên 50 tài liệu đứng đầu. Mỗi tài liệu chỉ được đọc qua một đoạn: đoạn có cosine cao nhất.

## Kết hợp hai nhánh: RRF

    RRF(d) = w / (k + rank_lexical(d)) + (1 - w) / (k + rank_semantic(d)),  k = 60, w = 0.5

w = 0.5 là RRF gốc: hai nhánh có trọng số bằng nhau.

| Cấu hình | MAP |
|---|---|
| Lexical (BM25 + rerank vị trí) | 0.8034 |
| Semantic (chưa rerank bằng cross-encoder) | 0.8730 |
| RRF, w = 0.25 | 0.8888 |
| **RRF, w = 0.5 (đã chốt)** | **0.8657** |

Hai dòng RRF trộn lexical với semantic chưa qua cross-encoder. Chưa đo MAP của pipeline đầy đủ có cross-encoder trên toàn bộ truy vấn.

## Code trên `main` còn lệch với bản chốt

- Chưa có `best-strat`, chế độ brute force và công thức bỏ idf.
- RRF đang để w mặc định là 0.25, chưa phải 0.5.
- Cross-encoder chạy sau khi trộn hai nhánh, không phải trong nhánh semantic như slide.
