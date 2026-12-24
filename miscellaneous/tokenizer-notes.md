# Ghi chú tokenizer cho vbpl

## Pipeline dự định

1. **Xóa phần không liên quan:** quốc hiệu "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập – Tự do – Hạnh phúc", dòng gạch `____`, và các phần rác khác.
2. **Áp thuật ngữ vbpl:** dùng từ điển `source-code/terms/documents.parquet` (thư viện pháp luật; 17.091 dòng, 16.701 dòng có `term_name_vi`, kèm `definition_vi` và `area_name_vi`). Khớp các thuật ngữ nhiều chữ rồi ghép lại thành một term.
3. **NER.**
4. **Tách từ:** VnCoreNLP.

## Setup VnCoreNLP (đã thử chạy, 2026-12-20)

- Cần Java 1.8+. Máy đang có OpenJDK 25.
- Cài: `pip install py_vncorenlp`. Chạy được trên Python 3.13 (kéo theo pyjnius).
- Model: `py_vncorenlp.download_model(save_dir=<đường dẫn tuyệt đối>)`, gồm jar và `models/`, khoảng 140MB. Không commit được (repo giới hạn 99MB/file).
- Dùng:
  ```python
  seg = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=<abs>)
  seg.word_segment(text)
  ```
  NER cần `["wseg", "pos", "ner"]` và gọi `annotate_text`.
- Lưu ý:
  - `__init__` gọi `os.chdir(save_dir)` và không đổi lại, nên phải dùng đường dẫn tuyệt đối.
  - JVM chỉ khởi tạo một lần mỗi process. Heap mặc định `-Xmx2g`.
  - Load model mất 0.2 giây, tách một câu ngắn mất 0.07 giây.
  - Chạy 3MB trong một lần gọi thì treo hơn 9 phút (không rõ nguyên nhân), nên phải chia nhỏ input. Tách trước rồi cache kết quả.

## Kết quả thử

- **Câu thường** "tao đi học về gặp con bé hàng xóm": ra `tao đi học về gặp con_bé hàng_xóm`, NER toàn `O`.
- **Điều 2, Thông tư 01/2009/TT-BNN:**
  - Ghép tốt: Uỷ_ban_nhân_dân, tuần_tra, canh_gác, điếm_canh, đội_trưởng.
  - Bỏ sót: "Hàng năm", "đội phó", "cấp xã".
  - Tự đổi "Ủy" thành "Uỷ", nên query và doc phải đi qua cùng một pipeline.
  - NER: không có nhãn nào. "Uỷ ban nhân dân" là tên chung, không được gắn ORG.
- **Phần đầu Thông tư 01/2009/TT-BNN:**
  - NER chỉ bắt được Hà_Nội[LOC] và "Bộ Nông_nghiệp và Phát_triển nông_thôn"[ORG] khi viết thường.
  - Bỏ sót: tên bộ viết HOA, "Chính_phủ", tên luật ("Luật Đê_điều"). NER không có nhãn cho văn bản pháp luật.
  - Chữ in hoa làm hỏng tách từ: `XÃ_HỘI_CHỦ_NGHĨA_VIỆT_NAM`, `I_QUY_ĐỊNH`. Dòng `____` bị tách thành 24 token `_`. Đây là lý do cần bước 1.
  - Số hiệu văn bản như `01/2009/TT-BNN` và `113/2007/NĐ-CP` được giữ nguyên thành một token.

## Ý tưởng tokenizer trong slide, xét cho tiếng Việt

| Ý tưởng | Dùng với tiếng Việt |
|---|---|
| Tách tiếng: chữ thường, tách theo khoảng trắng và dấu câu (Slide-02-01 tr.5) | Được, chỉ cần regex Unicode |
| N-gram tiếng (Slide-13-01 tr.10) | Được |
| Tách từ và NER bằng VnCoreNLP (Slide-02-01 tr.10–11) | Được, cần Java và model |
| Stemming, lemma | Không áp dụng, tiếng Việt không biến hình |
| Khái niệm/WSD | Không có công cụ dùng sẵn |

Lưu ý thêm:
- `PorterTerms` dùng regex `[a-z0-9]+`, không khớp chữ có dấu.
- Cần chuẩn hóa NFC và thống nhất vị trí dấu thanh (hoà/hòa).
- Slide và hai bài báo được trích dẫn không có công thức chọn term. Slide chỉ có đường cong Luhn (Slide-03-01 tr.10) mà không có ngưỡng, nên ngưỡng df phải tự đặt.
