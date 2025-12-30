from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class LatencyTracker:
    """
    Guarda (em memória) métricas simples de latência em milissegundos.

    Ideia:
    - toda vez que /fit ou /predict roda, a gente mede quanto tempo levou (ms)
    - chamamos add(ms) para armazenar esse tempo
    - no /healthcheck, chamamos stats() para obter:
        - avg  (média)
        - p95  (percentil 95)
    """
    
    window_size: int = 1000
    _values_ms: List[float] = field(default_factory=list)

    def add(self, ms: float) -> None:
        self._values_ms.append(float(ms))
        if len(self._values_ms) > self.window_size:
            self._values_ms = self._values_ms[-self.window_size :]

    def stats(self) -> tuple[float, float]:
        if not self._values_ms:
            return (0.0, 0.0)
        arr = np.asarray(self._values_ms, dtype=float)
        avg = float(arr.mean())
        p95 = float(np.percentile(arr, 95))
        return (avg, p95)
