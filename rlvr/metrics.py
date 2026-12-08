"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _string(value):
    return isinstance(value, str) and bool(value)


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not all(_integer(x) for x in (n, c, k)) or not 1 <= k <= n or c > n:
        raise ValueError("Invalid pass@k inputs")
    if n - c < k:
        return 1.0
    # Multiplication avoids oversized binomial coefficients for large n.
    failure = 1.0
    for offset in range(k):
        failure *= (n - c - offset) / (n - offset)
    return 1.0 - failure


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(x, dict) for x in (a, b, families)) or not a
            or a.keys() != b.keys() or a.keys() != families.keys()
            or not _integer(iters, 1) or type(seed) is not int):
        raise ValueError("Invalid bootstrap input")
    groups = defaultdict(list)
    for key in sorted(a):
        if (not _string(key) or not _string(families[key]) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in (a[key], b[key])
        )):
            raise ValueError("Invalid bootstrap row")
        groups[families[key]].append(a[key] - b[key])
    rng = random.Random(seed)
    estimates = []
    total = len(a)
    for _ in range(iters):
        sample_sum = 0.0
        for family in sorted(groups):
            deltas = groups[family]
            sample_sum += sum(deltas[rng.randrange(len(deltas))] for _ in deltas)
        estimates.append(sample_sum / total)
    estimates.sort()
    return (_mean([a[key] - b[key] for key in sorted(a)]),
            estimates[math.ceil(0.025 * iters) - 1], estimates[math.ceil(0.975 * iters) - 1])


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list) or not isinstance(k_list, (list, tuple)) or not k_list or any(
        not _integer(k, 1) for k in k_list
    ) or len(k_list) != len(set(k_list)):
        raise ValueError("Invalid summary inputs")
    if not rows:
        return {}
    groups = defaultdict(list)
    id_family, seen = {}, set()
    for row in rows:
        if (not isinstance(row, dict) or any(not _string(row.get(key)) for key in ("checkpoint", "family", "id"))
                or not _integer(row.get("sample_idx")) or not _integer(row.get("length"))
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))):
            raise ValueError("Invalid completion row")
        pair = (row["checkpoint"], row["id"])
        if pair in id_family and id_family[pair] != row["family"]:
            raise ValueError("ID belongs to multiple families")
        id_family[pair] = row["family"]
        token = (*pair, row["sample_idx"])
        if token in seen:
            raise ValueError("Duplicate sample")
        seen.add(token)
        groups[row["checkpoint"]].append(row)

    def stats(items):
        per_id = defaultdict(list)
        for item in items:
            per_id[item["id"]].append(item)
        scores = {f"pass_at_{k}": [] for k in k_list}
        for task in per_id.values():
            sampled = [r for r in task if not r["greedy"]]
            if sum(r["greedy"] for r in task) != 1 or not sampled or any(k > len(sampled) for k in k_list):
                raise ValueError("Missing greedy or sampled completion")
            for k in k_list:
                scores[f"pass_at_{k}"].append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        result = {name: _mean(values) for name, values in scores.items()}
        result.update(greedy_accuracy=_mean([r["correct"] for r in items if r["greedy"]]),
                      format_rate=_mean([r["formatted"] for r in items]),
                      truncation_rate=_mean([r["truncated"] for r in items]),
                      mean_length=_mean([r["length"] for r in items]))
        return result

    output = {}
    for checkpoint in sorted(groups):
        items = groups[checkpoint]
        result = stats(items)
        result["by_family"] = {family: stats([r for r in items if r["family"] == family])
                               for family in sorted({r["family"] for r in items})}
        output[checkpoint] = result
    return output
