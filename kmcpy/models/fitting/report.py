"""What a fit did: choices, errors, and per-entry predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


# Part names before 0.5.
RENAMED_PARTS = {"site": "delta_e"}


@dataclass
class PartFit:
    """Fit of one model part (``"kra"`` or ``"delta_e"``) to NEB entries."""

    part: str
    target: str
    alpha: float
    alpha_from_cv: bool
    names: list[str]
    targets: list[float]
    predicted: list[float]
    weights: list[float]
    rmse: float
    loocv: float
    n_nonzero: int
    n_features: int

    @property
    def residuals(self) -> np.ndarray:
        return np.asarray(self.targets) - np.asarray(self.predicted)

    def summary(self) -> str:
        alpha = f"{self.alpha:.3g}" + (" (cross-validation)" if self.alpha_from_cv else "")
        lines = [
            f"{self.part} ({self.target}): {len(self.names)} entries, "
            f"{self.n_nonzero}/{self.n_features} non-zero ECIs, alpha = {alpha}",
            f"  RMSE = {self.rmse:.1f} meV, LOOCV = {self.loocv:.1f} meV",
        ]
        worst = np.argsort(-np.abs(self.residuals))[:5]
        lines.append("  largest errors: " + ", ".join(
            f"{self.names[i]} {self.residuals[i]:+.1f}" for i in worst
        ))
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PartFit":
        fields = {key: d[key] for key in cls.__dataclass_fields__}
        fields["part"] = RENAMED_PARTS.get(fields["part"], fields["part"])
        return cls(**fields)


@dataclass
class FitReport:
    """Result of ``LCEBarrierModel.fit``: one ``PartFit`` per fitted part.

    ``print(report)`` gives the errors and worst entries, ``table`` the
    per-entry values, and ``plot`` parity plots. Energies are in meV.
    """

    parts: dict[str, PartFit]
    excluded: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [part.summary() for part in self.parts.values()]
        if self.excluded:
            lines.append(f"excluded: {', '.join(self.excluded)}")
        return "\n".join(lines)

    def table(self):
        """Per-entry targets, predictions, errors, and weights as a pandas DataFrame."""
        import pandas as pd

        frames = []
        for name, part in self.parts.items():
            frames.append(pd.DataFrame({
                f"{part.target}": part.targets,
                f"{part.target}_fit": part.predicted,
                f"{part.target}_error": part.residuals,
                f"weight_{name}": part.weights,
            }, index=pd.Index(part.names, name="entry")))
        return pd.concat(frames, axis=1)

    def plot(self):
        """Parity plots (fitted vs NEB) for every part; returns the matplotlib figure."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(self.parts), figsize=(4.5 * len(self.parts), 4.2), squeeze=False)
        for axis, part in zip(axes[0], self.parts.values()):
            targets, predicted = np.asarray(part.targets), np.asarray(part.predicted)
            low, high = min(targets.min(), predicted.min()), max(targets.max(), predicted.max())
            axis.plot([low, high], [low, high], color="0.6", lw=1)
            axis.scatter(targets, predicted, s=18)
            axis.set_xlabel(f"NEB {part.target} (meV)")
            axis.set_ylabel(f"fitted {part.target} (meV)")
            axis.set_title(f"{part.part}: RMSE {part.rmse:.1f}, LOOCV {part.loocv:.1f} meV")
        fig.tight_layout()
        return fig

    def as_dict(self) -> dict[str, Any]:
        return {
            "parts": {name: part.as_dict() for name, part in self.parts.items()},
            "excluded": list(self.excluded),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FitReport":
        return cls(
            parts={
                RENAMED_PARTS.get(name, name): PartFit.from_dict(part) for name, part in d["parts"].items()
            },
            excluded=list(d.get("excluded", [])),
        )
