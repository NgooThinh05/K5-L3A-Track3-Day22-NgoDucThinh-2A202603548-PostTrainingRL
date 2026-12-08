"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, and families must share a non-empty set of IDs")

    ids_by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in sorted(a):
        if not _is_nonempty_str(task_id):
            raise ValueError("Task IDs must be non-empty strings")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_finite_num(va) and _is_finite_num(vb)):
            raise ValueError("Metric values must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        ids_by_family[fam].append(task_id)

    sorted_families = sorted(ids_by_family)
    deltas_by_family = [
        [float(a[task_id]) - float(b[task_id]) for task_id in ids_by_family[fam]]
        for fam in sorted_families
    ]
    all_deltas = [delta for fam_deltas in deltas_by_family for delta in fam_deltas]
    total_n = len(all_deltas)
    point_est = float(sum(all_deltas) / total_n)

    if len(set(all_deltas)) == 1:
        val = all_deltas[0]
        return val, val, val

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        boot_sum = 0.0
        for fam_deltas in deltas_by_family:
            m = len(fam_deltas)
            for _ in range(m):
                boot_sum += fam_deltas[rng.randrange(m)]
        boot_means.append(boot_sum / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return point_est, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(task_map: dict[str, list[dict]], ks: list[int]) -> dict:
    all_rows = [row for rows in task_map.values() for row in rows]
    total_rows = len(all_rows)
    greedy_rows = [row for row in all_rows if row["greedy"]]

    metrics: dict = {}
    for k in ks:
        per_id_pass = []
        for rows in task_map.values():
            sampled = [row for row in rows if not row["greedy"]]
            n = len(sampled)
            c = sum(row["correct"] for row in sampled)
            per_id_pass.append(pass_at_k(n, c, k))
        metrics[f"pass_at_{k}"] = float(sum(per_id_pass) / len(per_id_pass))

    metrics["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    metrics["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / total_rows)
    metrics["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / total_rows)
    metrics["mean_length"] = float(sum(r["length"] for r in all_rows) / total_rows)
    return metrics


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
    if isinstance(k_list, (str, bytes, dict)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list must be a sequence of positive ints")
    ks = list(k_list)
    if not ks or any(not _is_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")
    if not rows:
        return {}

    by_ckpt_id: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    ckpt_id_family: dict[tuple[str, str], str] = {}
    ckpt_id_samples: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in ckpt_id_family and ckpt_id_family[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        ckpt_id_family[pair] = fam

        if sample_idx in ckpt_id_samples[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        ckpt_id_samples[pair].add(sample_idx)

        by_ckpt_id[ckpt][task_id].append(row)

    max_k = max(ks)
    for ckpt, id_map in by_ckpt_id.items():
        for task_id, task_rows in id_map.items():
            greedy_count = sum(1 for r in task_rows if r["greedy"])
            sampled_count = len(task_rows) - greedy_count
            if greedy_count != 1:
                raise ValueError(f"Pair ({ckpt}, {task_id}) must have exactly 1 greedy row")
            if sampled_count < 1 or max_k > sampled_count:
                raise ValueError(f"Pair ({ckpt}, {task_id}) has insufficient non-greedy samples for k={max_k}")

    result: dict = {}
    for ckpt in sorted(by_ckpt_id):
        id_map = by_ckpt_id[ckpt]
        summary = _aggregate_group(id_map, ks)
        by_family_ids: dict[str, dict[str, list[dict]]] = defaultdict(dict)
        for task_id, task_rows in id_map.items():
            fam = task_rows[0]["family"]
            by_family_ids[fam][task_id] = task_rows
        summary["by_family"] = {
            fam: _aggregate_group(by_family_ids[fam], ks)
            for fam in sorted(by_family_ids)
        }
        result[ckpt] = summary
    return result
