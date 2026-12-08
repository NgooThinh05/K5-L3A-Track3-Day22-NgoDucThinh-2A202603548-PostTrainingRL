"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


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
        raise ValueError("rows must be a list of dicts")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label and truncated must be bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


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
        raise ValueError("rows must be a list of dicts")

    by_family: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(greedy, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy and truncated must be bool")

        if ckpt != "dapo" or greedy is not False:
            continue

        if task_id in id_family and id_family[task_id] != fam:
            raise ValueError(f"Task {task_id!r} belongs to multiple families")
        id_family[task_id] = fam

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx) pair: {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_family[fam][task_id].append(delta)

    if not by_family:
        return {}

    result: dict[str, float] = {}
    for fam in sorted(by_family):
        id_means = [sum(deltas) / len(deltas) for deltas in by_family[fam].values()]
        result[fam] = float(sum(id_means) / len(id_means))
    return result
