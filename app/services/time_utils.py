from __future__ import annotations

from datetime import datetime, timezone
from typing import Union

from fastapi import HTTPException


TimestampLike = Union[int, float, str]


def parse_timestamp_to_unix_seconds(ts: TimestampLike) -> int:
    """
    Aceita:
    - int/float (assume já ser Unix timestamp em segundos)
    - string numérica ("1735689600")
    - string ISO-8601 ("2025-01-01T00:00:00Z" ou com offset)

    Retorna:
    - Unix timestamp (segundos, int)

    Regras:
    - ISO com 'Z' -> tratado como UTC
    - ISO sem timezone -> assume UTC
    """
    # int/float
    if isinstance(ts, (int, float)):
        if ts <= 0:
            raise HTTPException(status_code=400, detail="timestamp must be a positive Unix timestamp.")
        return int(ts)

    # string
    if isinstance(ts, str):
        s = ts.strip()
        if not s:
            raise HTTPException(status_code=400, detail="timestamp cannot be empty.")

        # string numérica -> unix
        if s.isdigit():
            n = int(s)
            if n <= 0:
                raise HTTPException(status_code=400, detail="timestamp must be a positive Unix timestamp.")
            return n

        # ISO-8601
        try:
            # "Z" não é aceito direto no fromisoformat, então convertemos pra +00:00
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"

            dt = datetime.fromisoformat(s)

            # se vier sem tzinfo, assume UTC
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)

            return int(dt.timestamp())
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="invalid timestamp. Use Unix seconds (int) or ISO-8601 string (e.g. 2025-01-01T00:00:00Z).",
            )

    raise HTTPException(status_code=400, detail="invalid timestamp type.")
