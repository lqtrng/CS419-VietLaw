# Vietnamese grammatical and interrogative stopwords for legal IR.
# Includes both single syllables (for ViSyllableTerms) and pyvi compound forms (for ViWordTerms).

VI_STOPWORDS = frozenset({
    # Conjunctions, prepositions, particles, determiners, pronouns
    "và", "của", "là", "các", "những", "được", "trong", "cho", "với", "có", "không",
    "tại", "về", "theo", "để", "từ", "này", "đó", "kia", "đây", "ấy", "một", "khi",
    "như", "hoặc", "hay", "nếu", "thì", "mà", "bị", "do", "bởi", "vì", "nên", "nhưng",
    "tuy", "cũng", "đã", "đang", "sẽ", "phải", "cần", "còn", "vẫn", "chưa", "nữa",
    "chỉ", "đều", "rất", "quá", "hơn", "nhất", "cùng", "ở", "tới", "đến",
    "qua", "lại", "ra", "vào", "lên", "xuống", "trên", "dưới", "giữa", "trước", "sau",
    "ngoài", "mọi", "mỗi", "từng", "khác", "vậy", "rằng", "rồi", "vừa", "mới",
    "nhằm", "gồm", "gồm_có", "bao_gồm", "tức", "tức_là", "kể", "kể_cả", "cả", "tất_cả",
    "ngay", "luôn", "thường", "đôi", "vài", "nhiều", "ít", "nhất_là",
    "tôi", "bạn", "họ", "chúng", "chúng_ta", "chúng_tôi", "ông", "bà", "anh", "chị",
    # Interrogative & question boilerplate common in VBPL queries
    "thế", "nào", "bao", "nhiêu", "gì", "sao", "đâu", "ai", "chăng", "nhỉ", "nhé",
    "vậy_thì", "như_thế_nào", "thế_nào", "bao_nhiêu", "là_gì", "khi_nào", "ở_đâu",
    "tại_sao", "vì_sao", "có_phải", "hay_không", "không_nhỉ",
    # Compound function words produced by pyvi ViTokenizer
    "đối_với", "có_thể", "tuy_nhiên", "ngoài_ra", "đồng_thời", "do_đó", "vì_vậy",
    "cho_nên", "theo_đó", "trước_khi", "sau_khi", "trong_khi", "khi_mà", "nếu_như",
    "như_vậy", "như_sau", "trở_lên", "trở_xuống", "trở_đi", "từ_đó", "về_việc",
    "tại_đây", "cũng_như", "hoặc_là", "hay_là", "bởi_vì", "mặc_dù", "dù_cho",
    "chỉ_có", "phải_có", "được_phép", "có_những", "của_các", "trong_các",
    "tất_nhiên", "nhất_định", "nói_chung", "nói_riêng",
})

# Standard public Vietnamese legal abbreviations (domain knowledge, not tuned on qrels).
VI_ABBREV = {
    "bh": "bảo hiểm",
    "bhxh": "bảo hiểm xã hội",
    "bhyt": "bảo hiểm y tế",
    "bhtn": "bảo hiểm thất nghiệp",
    "cccd": "căn cước công dân",
    "cmnd": "chứng minh nhân dân",
    "vn": "việt nam",
    "ubnd": "ủy ban nhân dân",
    "hđnd": "hội đồng nhân dân",
    "gplx": "giấy phép lái xe",
    "tnhh": "trách nhiệm hữu hạn",
    "gtgt": "giá trị gia tăng",
    "tncn": "thu nhập cá nhân",
    "tndn": "thu nhập doanh nghiệp",
    "blhs": "bộ luật hình sự",
    "blds": "bộ luật dân sự",
    "bltths": "bộ luật tố tụng hình sự",
    "blttds": "bộ luật tố tụng dân sự",
    "vphc": "vi phạm hành chính",
    "qsdđ": "quyền sử dụng đất",
    "pccc": "phòng cháy chữa cháy",
    "atgt": "an toàn giao thông",
    "hđlđ": "hợp đồng lao động",
    "nlđ": "người lao động",
    "nsdlđ": "người sử dụng lao động",
}
