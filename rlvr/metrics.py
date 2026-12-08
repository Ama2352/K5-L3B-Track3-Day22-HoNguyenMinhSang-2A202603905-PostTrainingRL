"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from math import ceil, comb
import random
from statistics import mean

from rlvr.objectives import _finite



def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Invalid pass@k arguments")
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not all(isinstance(values, dict) for values in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Invalid paired bootstrap inputs")
    groups = defaultdict(list)
    for task_id in a:
        if (not isinstance(task_id, str) or not task_id or not isinstance(families[task_id], str)
                or not families[task_id] or not _finite(a[task_id]) or not _finite(b[task_id])):
            raise ValueError("Invalid paired observation")
    for task_id in sorted(a):
        groups[families[task_id]].append(a[task_id] - b[task_id])
    strata = [groups[family] for family in sorted(groups)]
    rng = random.Random(seed)
    draws = sorted(
        mean(group[rng.randrange(len(group))] for group in strata for _ in group)
        for _ in range(iters)
    )
    return (mean(delta for group in strata for delta in group),
            draws[ceil(0.025 * iters) - 1], draws[ceil(0.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(rows, list) or not isinstance(k_list, (list, tuple))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Invalid summary arguments")
    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key] for key in ("checkpoint", "family", "id"))
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "length", "correct"))
                or row["correct"] > 1
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))):
            raise ValueError("Invalid scored completion")
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    def aggregate(tasks):
        all_rows = [row for task in tasks for row in task]
        samples = [[row for row in task if not row["greedy"]] for task in tasks]
        result = {f"pass_at_{k}": mean(pass_at_k(len(group), sum(row["correct"] for row in group), k)
                                        for group in samples) for k in k_list}
        result.update(
            greedy_accuracy=float(mean(row["correct"] for row in all_rows if row["greedy"])),
            format_rate=float(mean(row["formatted"] for row in all_rows)),
            truncation_rate=float(mean(row["truncated"] for row in all_rows)),
            mean_length=float(mean(row["length"] for row in all_rows)),
        )
        return result

    summary = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        families = defaultdict(list)
        for task in tasks.values():
            family = task[0]["family"]
            if (any(row["family"] != family for row in task)
                    or sum(row["greedy"] for row in task) != 1 or len(task) < 2
                    or len({row["sample_idx"] for row in task}) != len(task)):
                raise ValueError("Invalid task completion group")
            families[family].append(task)
        summary[checkpoint] = aggregate(tasks.values())
        summary[checkpoint]["by_family"] = {family: aggregate(tasks) for family, tasks in sorted(families.items())}
    return summary
