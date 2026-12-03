from __future__ import annotations

import re
import unicodedata
from typing import Iterable


# 独立溶剂列的表头（xlsx_reader 会先做去空格/下划线/连字符并转小写的归一化）。
SOLVENT_HEADER_NAMES = {"溶剂", "Solvent", "Solvent Name", "NMR Solvent", "核磁溶剂"}

# 没有独立溶剂列时，从这两类 NMR 文本列中识别。
PROTON_NMR_HEADER_NAMES = {"H1 NMR", "1H NMR"}
CARBON_NMR_HEADER_NAMES = {"13C NMR", "C13 NMR"}

# 明确表示“没有溶剂”的单元格值。
NONE_VALUES = {"", "-", "—", "–", "none", "n/a", "na", "无", "没有", "未测"}

_EXCEL_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SPACES = str.maketrans({" ": " ", " ": " ", " ": " "})

# 先写长模式，保证 DMSO-d6 不会被 DMSO 抢先匹配，[D6] DMSO 也不会只匹配到 DMSO。
_ALIASES: list[tuple[str, str, str]] = [
    ("dmso_d6_bracket", r"\[\s*d\s*6\s*\]\s*dmso", "DMSO-d6"),
    ("dmso_d6_hyphen", r"dmso\s*-\s*d\s*6", "DMSO-d6"),
    ("dmso_d6_plain", r"dmso\s*d\s*6", "DMSO-d6"),
    ("chloroform_d", r"chloroform\s*-\s*d", "CDCl3"),
    ("acetone_d6", r"acetone\s*-\s*d\s*6", "acetone-d6"),
    ("pyridine_d5", r"pyridine\s*-\s*d\s*5", "pyridine-d5"),
    ("cd2cl2", r"cd\s*2\s*cl\s*2", "CD2Cl2"),
    ("cd3od", r"cd\s*3\s*od", "CD3OD"),
    ("cd3cn", r"cd\s*3\s*cn", "CD3CN"),
    ("cdcl3", r"cdcl\s*3", "CDCl3"),
    ("dmf_d7", r"dmf\s*-\s*d\s*7", "DMF-d7"),
    ("thf_d8", r"thf\s*-\s*d\s*8", "THF-d8"),
    ("c6d6", r"c\s*6\s*d\s*6", "C6D6"),
    ("d2o", r"d\s*2\s*o", "D2O"),
    # 最后才是裸 DMSO；前面的 DMSO-d6 模式已经优先消费掉带 d6 的写法。
    ("dmso", r"dmso", "DMSO-d6"),
]

_PATTERN = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern, _ in _ALIASES),
    re.IGNORECASE,
)
_CANONICAL_BY_GROUP = {name: canonical for name, _, canonical in _ALIASES}


def normalize_solvent_text(value: str | None) -> str:
    """清理 Excel 转义、Unicode 连字符/下标和不可见字符，便于统一匹配。"""

    if not value:
        return ""

    def replace_escape(match: re.Match[str]) -> str:
        code = int(match.group(1), 16)
        if code < 32 or code in (0xFFFE, 0xFFFF):
            # Excel 的 _x0002_ / _xfffe_ 等控制字符常用于断词；按连字符处理。
            return "-"
        return chr(code)

    text = _EXCEL_ESCAPE.sub(replace_escape, value)
    text = text.translate(_DASHES).translate(_SUBSCRIPTS).translate(_SPACES)
    return "".join(
        char
        if char in "\n\r\t" or unicodedata.category(char) not in {"Cc", "Cf"}
        else " "
        for char in text
    )


def extract_solvents(text: str | None) -> list[str]:
    """从一段 NMR 文本中提取规范化溶剂名，按出现顺序去重。"""

    cleaned = normalize_solvent_text(text)
    if not cleaned:
        return []

    found: list[str] = []
    for match in _PATTERN.finditer(cleaned):
        canonical = _CANONICAL_BY_GROUP[match.lastgroup or ""]
        if canonical not in found:
            found.append(canonical)
    return found


def normalize_solvent_value(value: str | None) -> str | None:
    """处理独立溶剂列的单元格；无法识别的文本保留原始内容，避免丢失元数据。"""

    cleaned = normalize_solvent_text(value).strip()
    if cleaned.casefold() in NONE_VALUES:
        return None

    found = extract_solvents(cleaned)
    if found:
        return "; ".join(found)

    return re.sub(r"\s+", " ", cleaned)


def detect_solvent(
    solvent_cell: str | None,
    nmr_texts: Iterable[str | None] = (),
) -> str | None:
    """优先使用独立溶剂列，否则从 NMR 文本中识别并合并多个溶剂。"""

    explicit_text = normalize_solvent_text(solvent_cell).strip()
    if explicit_text:
        # 独立溶剂列有内容时完全以它为准；即使写的是“无”，也不再从 NMR 文本推断。
        return normalize_solvent_value(explicit_text)

    found: list[str] = []
    for text in nmr_texts:
        for name in extract_solvents(text):
            if name not in found:
                found.append(name)
    return "; ".join(found) if found else None


def detect_nmr_solvents(
    solvent_cell: str | None,
    proton_nmr_text: str | None,
    carbon_nmr_text: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Return combined, proton and carbon solvents without losing nucleus mapping.

    An explicit solvent column applies to both spectra.  Otherwise each NMR
    text column is parsed independently and the legacy combined value is kept
    for display and backwards compatibility.
    """

    explicit_text = normalize_solvent_text(solvent_cell).strip()
    if explicit_text:
        explicit = normalize_solvent_value(explicit_text)
        return explicit, explicit, explicit

    proton = detect_solvent(None, [proton_nmr_text])
    carbon = detect_solvent(None, [carbon_nmr_text])
    combined: list[str] = []
    for value in (proton, carbon):
        for name in str(value or "").split(";"):
            name = name.strip()
            if name and name not in combined:
                combined.append(name)
    return "; ".join(combined) if combined else None, proton, carbon
