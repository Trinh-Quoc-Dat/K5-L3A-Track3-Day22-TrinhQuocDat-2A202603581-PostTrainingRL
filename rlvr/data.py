"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math
import re

from rlvr.prompting import prompt_hash


def _integer(value, minimum=0, maximum=None):
    return type(value) is int and value >= minimum and (maximum is None or value <= maximum)


def _passrate_row(row):
    if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
            or not row["id"] or not isinstance(row.get("family"), str)
            or not row["family"] or not _integer(row.get("c"), 0, 8)
            or ("n" in row and not _integer(row["n"], 8, 8))):
        raise ValueError("Invalid passrate row")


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    if not re.fullmatch(r"[0-9+*()\-\s]+", expr, flags=re.ASCII):
        raise ValueError("Invalid expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid expression") from error

    def canonical(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int):
            return str(-node.operand.value)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
            left, right = canonical(node.left), canonical(node.right)
            operator = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            if operator != "-" and right < left:
                left, right = right, left
            return f"({left}{operator}{right})"
        raise ValueError("Unsupported expression")

    return canonical(tree.body)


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple) or any(
        not isinstance(f, str) or not f for f in heldout_families
    ):
        raise ValueError("Invalid split inputs")
    for row in rows:
        if (not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                for k in ("id", "family", "expr")) or not isinstance(row.get("prompt"), list)
                or not row["prompt"] or any(not isinstance(message, dict)
                    or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str)
                    for message in row["prompt"])
                or row.get("split") not in ("train_pool", "dev", "heldout")):
            raise ValueError("Invalid task row")
        if row["family"] not in heldout_families and row["split"] == "heldout":
            raise ValueError("Heldout split has a training family")
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    ordered = sorted(rows, key=lambda r: (r["id"], priority[r["split"]],
                                       json.dumps(r, sort_keys=True, ensure_ascii=False)))
    output = {"train_pool": [], "dev": [], "heldout": []}
    seen_id, seen_prompt, seen_expr = set(), set(), set()
    for row in ordered:
        try:
            fingerprint, digest = expr_fingerprint(row["expr"]), prompt_hash(row["prompt"])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError("Invalid task row") from error
        if row["id"] in seen_id or digest in seen_prompt or fingerprint in seen_expr:
            continue
        seen_id.add(row["id"])
        seen_prompt.add(digest)
        seen_expr.add(fingerprint)
        split = "heldout" if row["family"] in heldout_families else row["split"]
        output[split].append(row)
    return output


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if (type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
            or not _integer(G, 1)):
        raise ValueError("Invalid probability or group size")
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (not isinstance(passrates, list) or not _integer(n) or not _integer(lo, 0, 8)
            or not _integer(hi, lo, 8) or type(per_family) is not bool):
        raise ValueError("Invalid selection parameters")
    seen = set()
    for row in passrates:
        _passrate_row(row)
        if row["id"] in seen:
            raise ValueError("Duplicate ID")
        seen.add(row["id"])
    eligible = sorted((r for r in passrates if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError("Insufficient eligible rows")
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    result = []
    while len(result) < n:
        for family in sorted(by_family):
            if by_family[family] and len(result) < n:
                result.append(by_family[family].pop(0))
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not isinstance(passrates, list) or not isinstance(ids, list) or not _integer(G, 1):
        raise ValueError("Invalid prediction inputs")
    counts = {}
    for row in passrates:
        _passrate_row(row)
        if row["id"] in counts:
            raise ValueError("Duplicate ID")
        counts[row["id"]] = row["c"]
    if any(not isinstance(key, str) or key not in counts for key in ids) or len(ids) != len(set(ids)):
        raise ValueError("Unknown or duplicate ID")
    return sum(zero_std_prob(counts[key] / 8, G) for key in ids) / len(ids) if ids else 0.0
