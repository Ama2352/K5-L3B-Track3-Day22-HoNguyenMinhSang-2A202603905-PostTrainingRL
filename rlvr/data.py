"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict
from itertools import islice, zip_longest
import json
import re
from statistics import mean

from rlvr.prompting import prompt_hash

_TOKEN = re.compile(r"\s+|[0-9]+|[()+*-]|.")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}


def _passrate_counts(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Expected a list of passrates")
    counts = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Invalid passrate row")
        task_id, family, count = (row.get(key) for key in ("id", "family", "c"))
        trials = row.get("n", 8)
        if (not isinstance(task_id, str) or not task_id or task_id in counts
                or not isinstance(family, str) or not family
                or type(count) is not int or not 0 <= count <= 8
                or type(trials) is not int or trials != 8):
            raise ValueError("Invalid passrate row")
        counts[task_id] = count
    return counts



def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Expected a string expression")
    tokens = [match for match in _TOKEN.finditer(expr) if not match[0].isspace()]
    index = 0

    def parse(min_precedence=1):
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Expected an operand")
        token = tokens[index]
        index += 1
        if token[0] == "(":
            left = parse()
            if index >= len(tokens) or tokens[index][0] != ")":
                raise ValueError("Expected closing parenthesis")
            index += 1
        else:
            sign = 1
            if token[0] == "-" and index < len(tokens) and token.end() == tokens[index].start():
                token = tokens[index]
                index += 1
                sign = -1
            if not re.fullmatch(r"[0-9]+", token[0]):
                raise ValueError("Expected an integer")
            left = str(sign * int(token[0]))
        while index < len(tokens):
            op = tokens[index][0]
            precedence = _PRECEDENCE.get(op, 0)
            if precedence < min_precedence:
                break
            index += 1
            right = parse(precedence + 1)
            if op in ("+", "*") and right < left:
                left, right = right, left
            left = f"({left}{op}{right})"
        return left

    try:
        result = parse()
    except RecursionError as error:
        raise ValueError("Expression nesting exceeds Python's limit") from error
    if index != len(tokens):
        raise ValueError("Unexpected expression token")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    splits = {"train_pool": [], "dev": [], "heldout": []}
    priorities = {"heldout": 0, "dev": 1, "train_pool": 2}
    if not isinstance(rows, list):
        raise ValueError("Expected a list of tasks")
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid task row")
        task_id, family, expr, prompt, split = (
            row.get(key) for key in ("id", "family", "expr", "prompt", "split")
        )
        if (not all(isinstance(value, str) and value for value in (task_id, family, expr, split))
                or split not in splits or not isinstance(prompt, list)
                or any(not isinstance(message, dict)
                       or not isinstance(message.get("role"), str)
                       or not isinstance(message.get("content"), str) for message in prompt)):
            raise ValueError("Invalid task row")
        if family in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("Unexpected held-out family")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid task serialization") from error
        candidates.append((task_id, priorities[split], canonical, digest,
                           expr_fingerprint(expr), split, row))
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for task_id, _, _, digest, fingerprint, split, row in sorted(
        candidates, key=lambda candidate: candidate[:3]
    ):
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_expressions:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_expressions.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Invalid Bernoulli probability or group size")
    p = float(p)
    return p ** G + (1 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid selection parameters")
    counts = _passrate_counts(passrates)
    eligible = sorted(
        (row for row in passrates if lo <= counts[row["id"]] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Not enough eligible training IDs")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    families = defaultdict(list)
    for row in eligible:
        families[row["family"]].append(row["id"])
    rounds = zip_longest(*(families[family] for family in sorted(families)))
    return list(islice((task_id for group in rounds for task_id in group if task_id is not None), n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    zero_std_prob(0.5, G)
    counts = _passrate_counts(passrates)
    if not isinstance(ids, list):
        raise ValueError("Expected a list of task IDs")
    seen = set()
    probabilities = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in counts or task_id in seen:
            raise ValueError("Missing or duplicate task ID")
        seen.add(task_id)
        probabilities.append(zero_std_prob(counts[task_id] / 8, G))
    return mean(probabilities) if probabilities else 0.0
