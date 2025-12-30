from __future__ import annotations

import threading
from typing import Dict


class SeriesLocks:
    """
    Um lock por series_id.
    - Se você treina seriesA e seriesB ao mesmo tempo: ok (locks diferentes)
    - Se tentar treinar seriesA duas vezes ao mesmo tempo: uma espera a outra
    """

    def __init__(self) -> None:
        self._global = threading.Lock()
        self._locks: Dict[str, threading.Lock] = {}

    def get(self, series_id: str) -> threading.Lock:
        # garante que criar/pegar lock é thread-safe
        with self._global:
            if series_id not in self._locks:
                self._locks[series_id] = threading.Lock()
            return self._locks[series_id]
