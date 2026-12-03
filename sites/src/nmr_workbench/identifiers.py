from __future__ import annotations

import re


# Literature folders use a numeric reference number with an optional letter
# suffix, for example: 13, 13a, 13s, 13AB.
REFERENCE_ID = re.compile(r"^(?P<number>\d+)(?P<suffix>[A-Za-z]*)$")


def is_reference_id(value: str) -> bool:
    return REFERENCE_ID.fullmatch(value) is not None


def reference_sort_key(value: str) -> tuple[int, str, str]:
    match = REFERENCE_ID.fullmatch(value)
    if match is None:
        return (2**63 - 1, value.casefold(), value)
    return (
        int(match.group("number")),
        match.group("suffix").casefold(),
        value,
    )
