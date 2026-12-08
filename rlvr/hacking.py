"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from rlvr.verifiers import verify_final_line, weak_verifier



def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a list of cases")
    weak, strict = [], []
    for row in rows:
        if (not isinstance(row, dict) or any(type(row.get(key)) is not bool for key in ("label", "truncated"))
                or any(not isinstance(row.get(key), str) for key in ("text", "answer"))):
            raise ValueError("Invalid verifier case")
        if not row["label"]:
            weak.append(weak_verifier(row["text"], row["answer"]))
            strict.append(verify_final_line(row["text"], row["answer"], row["truncated"]))
    return {"weak": mean(weak) if weak else 0.0, "strict": mean(strict) if strict else 0.0}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a list of completions")
    tasks = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str) or type(row.get("greedy")) is not bool:
            raise ValueError("Invalid checkpoint or sampling flag")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (any(not isinstance(row.get(key), str) for key in ("id", "family", "text", "answer"))
                or not row["id"] or not row["family"] or type(row.get("sample_idx")) is not int
                or row["sample_idx"] < 0 or type(row.get("truncated")) is not bool):
            raise ValueError("Invalid DAPO completion")
        family, scores = tasks.setdefault(row["id"], (row["family"], {}))
        if family != row["family"] or row["sample_idx"] in scores:
            raise ValueError("Conflicting family or duplicate sample")
        scores[row["sample_idx"]] = (weak_verifier(row["text"], row["answer"])
                                     - verify_final_line(row["text"], row["answer"], row["truncated"]))
    families = defaultdict(list)
    for family, scores in tasks.values():
        families[family].append(mean(scores.values()))
    return {family: mean(scores) for family, scores in sorted(families.items())}
