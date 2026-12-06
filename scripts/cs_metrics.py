"""WER theo ngôn ngữ cho tiếng Việt chen tiếng Anh: VI-WER (từ tiếng Việt) và CS-WER (từ tiếng Anh chen vào).

Mỗi từ (sau chuẩn hoá norm_wer) được gán nhãn VI nếu là một âm tiết tiếng Việt hợp lệ (phụ âm đầu + vần + phụ âm cuối,
sau khi bỏ dấu), ngược lại là EN: "deadline", "gpu", "api", "fine", "tuning" là EN; "anh", "dạ", "kiểm" là VI.
Từ tiếng Anh trùng dạng âm tiết Việt ("an", "ban", "chat") bị tính là VI.

Căn ref/hyp như WER thường (jiwer), rồi:
  - thay thế, xoá: tính cho ngôn ngữ của từ trong ref
  - chèn: tính cho ngôn ngữ của từ được chèn trong hyp
  VI-WER = lỗi VI / số từ VI trong ref,   CS-WER = lỗi EN / số từ EN trong ref.
"""
from __future__ import annotations

import re
import unicodedata

import jiwer

_ONSET = "ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x"
_NUCLEUS = ("oai|oao|oay|oeo|uay|uoi|uou|uya|uye|uyu|ieu|yeu|"
            "ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|oo|ua|ue|ui|uo|uu|uy|ya|ye|"
            "a|e|i|o|u|y")
_CODA = "ch|ng|nh|c|m|n|p|t"
_SYL = re.compile(rf"^(?:{_ONSET})?(?:{_NUCLEUS})(?:{_CODA})?$")


def _base(w: str) -> str:
    w = w.replace("đ", "d").replace("Đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn").lower()


def is_vi(word: str) -> bool:
    b = _base(word)
    return bool(b) and b.isalpha() and _SYL.match(b) is not None


def lang_errors(refs: list[str], hyps: list[str]) -> dict:
    """refs/hyps đã chuẩn hoá (chuỗi từ cách nhau bằng dấu cách); bỏ qua câu ref rỗng."""
    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    err = {"vi": 0, "en": 0}
    n = {"vi": 0, "en": 0}
    if not pairs:
        return {}
    out = jiwer.process_words([p[0] for p in pairs], [p[1] for p in pairs])
    for ref, hyp, chunks in zip(out.references, out.hypotheses, out.alignments):
        tag_r = ["vi" if is_vi(w) else "en" for w in ref]
        for t in tag_r:
            n[t] += 1
        for c in chunks:
            if c.type in ("substitute", "delete"):
                for i in range(c.ref_start_idx, c.ref_end_idx):
                    err[tag_r[i]] += 1
            elif c.type == "insert":
                for j in range(c.hyp_start_idx, c.hyp_end_idx):
                    err["vi" if is_vi(hyp[j]) else "en"] += 1
    res = {"vi_wer": round(100 * err["vi"] / n["vi"], 2) if n["vi"] else None,
           "cs_wer": round(100 * err["en"] / n["en"], 2) if n["en"] else None,
           "n_vi_words": n["vi"], "n_en_words": n["en"]}
    return res
