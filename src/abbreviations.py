"""Từ điển viết tắt/teencode phổ biến -> dạng đầy đủ.

Giữ NGẮN và an toàn: chỉ thêm luật khi gần như không gây nhầm nghĩa.
Khóa là chữ thường; so khớp theo nguyên từ, không phân biệt hoa/thường.
"""
from __future__ import annotations

ABBREVIATIONS: dict[str, str] = {
    # phủ định / trợ từ
    "ko": "không",
    "k": "không",      # chấp nhận rủi ro: "k" hầu như luôn là "không" trong phản hồi
    "hok": "không",
    "hông": "không",
    "kh": "không",
    "khg": "không",
    "dc": "được",
    "đc": "được",
    "dk": "được",
    "vs": "với",
    "j": "gì",
    "r": "rồi",
    "mn": "mọi người",
    "bt": "bình thường",
    # từ chuyên biệt của miền giáo dục
    "gv": "giảng viên",
    "sv": "sinh viên",
    "csvc": "cơ sở vật chất",
    "ctdt": "chương trình đào tạo",
    "cb": "cán bộ",
}
