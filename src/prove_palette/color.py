from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np
from skimage.color import deltaE_ciede2000


@dataclass(frozen=True)
class ColorDiagnosis:
    reference_lab: tuple[float, float, float]
    observed_lab: tuple[float, float, float]
    delta_e_00: float
    lightness_direction: str
    chroma_direction: str
    hue_direction: str
    payload_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _direction(delta: float, tolerance: float = 1e-9) -> str:
    if delta > tolerance:
        return "increase"
    if delta < -tolerance:
        return "decrease"
    return "stable"


def _hue_angle(a: float, b: float) -> float:
    return float(np.degrees(np.arctan2(b, a)) % 360.0)


def _signed_hue_delta(reference: float, observed: float) -> float:
    return float((observed - reference + 180.0) % 360.0 - 180.0)


def diagnose_color(
    reference_lab: tuple[float, float, float],
    observed_lab: tuple[float, float, float],
) -> ColorDiagnosis:
    """Compute a deterministic color diagnosis in CIELAB/CIELCh appearance space."""
    ref = np.asarray(reference_lab, dtype=np.float64)
    obs = np.asarray(observed_lab, dtype=np.float64)
    if ref.shape != (3,) or obs.shape != (3,):
        raise ValueError("reference_lab and observed_lab must each contain exactly 3 values")

    delta_e = float(deltaE_ciede2000(ref.reshape(1, 1, 3), obs.reshape(1, 1, 3))[0, 0])
    ref_chroma = float(np.hypot(ref[1], ref[2]))
    obs_chroma = float(np.hypot(obs[1], obs[2]))
    hue_delta = _signed_hue_delta(_hue_angle(ref[1], ref[2]), _hue_angle(obs[1], obs[2]))

    payload = {
        "reference_lab": [float(x) for x in ref],
        "observed_lab": [float(x) for x in obs],
        "delta_e_00": round(delta_e, 10),
        "lightness_direction": _direction(obs[0] - ref[0]),
        "chroma_direction": _direction(obs_chroma - ref_chroma),
        "hue_direction": "clockwise" if hue_delta > 1e-9 else "counterclockwise" if hue_delta < -1e-9 else "stable",
    }
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return ColorDiagnosis(payload_sha256=digest, **payload)

