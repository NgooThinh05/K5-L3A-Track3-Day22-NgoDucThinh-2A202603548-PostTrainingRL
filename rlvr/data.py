"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    """Tokenize an integer arithmetic expression into ASCII literals, ops, and parens."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True

    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue

        if ch == "(":
            if not expect_operand:
                raise ValueError(f"Unexpected '(' at index {i}")
            tokens.append(("LPAREN", "("))
            i += 1
            expect_operand = True
            continue

        if ch == ")":
            if expect_operand:
                raise ValueError(f"Unexpected ')' at index {i}")
            tokens.append(("RPAREN", ")"))
            i += 1
            expect_operand = False
            continue

        if ch in "+*":
            if expect_operand:
                raise ValueError(f"Unexpected operator '{ch}' at index {i}")
            tokens.append(("OP", ch))
            i += 1
            expect_operand = True
            continue

        if ch == "-":
            if expect_operand:
                # Unary minus must be immediately followed by ASCII digits.
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError(f"Invalid unary '-' at index {i}")
                while j < n and ("0" <= expr[j] <= "9"):
                    j += 1
                if j < n and expr[j] == "_":
                    raise ValueError(f"Invalid literal at index {i}")
                tokens.append(("NUM", str(int(expr[i:j]))))
                i = j
                expect_operand = False
                continue
            tokens.append(("OP", "-"))
            i += 1
            expect_operand = True
            continue

        if "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError(f"Unexpected number at index {i}")
            j = i
            while j < n and ("0" <= expr[j] <= "9"):
                j += 1
            if j < n and expr[j] == "_":
                raise ValueError(f"Invalid literal at index {i}")
            tokens.append(("NUM", str(int(expr[i:j]))))
            i = j
            expect_operand = False
            continue

        raise ValueError(f"Invalid character '{ch}' at index {i}")

    if not tokens or expect_operand:
        raise ValueError("Empty or incomplete expression")
    return tokens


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
        raise TypeError("expr must be a str")

    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        node = parse_term()
        while pos < len(tokens) and tokens[pos] in {("OP", "+"), ("OP", "-")}:
            op = tokens[pos][1]
            _advance()
            right = parse_term()
            if op == "+" and node > right:
                node, right = right, node
            node = f"({node}{op}{right})"
        return node

    def parse_term() -> str:
        node = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            _advance()
            right = parse_factor()
            if node > right:
                node, right = right, node
            node = f"({node}*{right})"
        return node

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        kind, val = tokens[pos]
        if kind == "NUM":
            pos += 1
            return val
        if kind == "LPAREN":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                raise ValueError("Unmatched '('")
            pos += 1
            return inner
        raise ValueError(f"Unexpected token {val!r}")

    def _advance() -> None:
        nonlocal pos
        pos += 1

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Unexpected trailing tokens")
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
    if isinstance(rows, (str, bytes)) or not hasattr(rows, "__iter__"):
        raise ValueError("rows must be an iterable of dicts")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families must be an iterable of family names")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("heldout family name must be a non-empty str")
        heldout_set.add(fam)

    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        fp = expr_fingerprint(expr)

        if not isinstance(prompt, list) or not prompt:
            raise ValueError("prompt must be a non-empty list of messages")
        for msg in prompt:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                raise ValueError("Each prompt message must be a dict with str content")
            if "role" in msg and not isinstance(msg["role"], str):
                raise ValueError("Message role must be a str")
        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except TypeError as exc:
            raise ValueError("Row must be JSON-serializable") from exc

        if raw_split not in split_priority:
            raise ValueError(f"Invalid split: {raw_split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in {"train_pool", "dev"}:
                raise ValueError(f"Non-heldout family {family!r} cannot have split {raw_split!r}")
            target_split = raw_split

        sort_key = (task_id, split_priority[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        task_id = row["id"]
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError("p must be a finite number")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float((p ** G) + ((1.0 - p) ** G))


def _parse_passrate_rows(passrates: list[dict]) -> list[dict]:
    if isinstance(passrates, (str, bytes)) or not hasattr(passrates, "__iter__"):
        raise ValueError("passrates must be an iterable of dicts")
    rows: list[dict] = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate entry must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate passrate id: {task_id!r}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError(f"c must be an int in [0, 8], got {c!r}")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError(f"n must equal 8 when present, got {n_val!r}")
        seen_ids.add(task_id)
        rows.append(row)
    return rows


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
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    rows = _parse_passrate_rows(passrates)
    eligible = [row for row in rows if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Not enough eligible rows to select n IDs")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], deque()).append(row["id"])

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            queue = by_family[fam]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    rows = _parse_passrate_rows(passrates)
    c_by_id = {row["id"]: row["c"] for row in rows}

    if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
        raise ValueError("ids must be an iterable of task IDs")
    seen_req: set[str] = set()
    req_ids: list[str] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Each requested id must be a non-empty str")
        if task_id in seen_req:
            raise ValueError(f"Duplicate requested id: {task_id!r}")
        if task_id not in c_by_id:
            raise ValueError(f"Unknown task id: {task_id!r}")
        seen_req.add(task_id)
        req_ids.append(task_id)

    if not req_ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in req_ids)
    return float(total / len(req_ids))
