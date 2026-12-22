"""Per-user startup preferences, independent of any open recipe project."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryFile

ATLAS_OPTIONS = tuple(f"allen_mouse_{size}um" for size in (10, 25, 50, 100))
MAX_PROJECTS = 1000
MAX_MIB = 2**31 - 1
SOMA_SYMBOLS = {
    "square": "Square",
    "diamond": "Diamond",
    "triangle_up": "Triangle",
    "star": "Star",
    "disc": "Circle",
}


def _preferences():
    from qtpy.QtCore import QSettings

    preferences = QSettings("Neuron Navigator", "napari-neuron-navigator")
    preferences.setFallbacksEnabled(False)
    return preferences


def validate_neuron_parquet(path: str | Path):
    """Check the columns needed for database statistics before creating a project."""
    import pyarrow.parquet as pq

    if not Path(path).is_file():
        raise ValueError(
            f"Neuron Parquet not found. Check the file path in Settings ({path})."
        )
    missing = {"file_id", "subject", "region_id"}.difference(pq.read_schema(path).names)
    if missing:
        raise ValueError(
            f"Missing neuron Parquet columns: {', '.join(sorted(missing))}"
        )


@dataclass(frozen=True)
class SomaDisplaySettings:
    """Appearance of previously added somas outside the current Data set."""

    remove_outside_data: bool = True
    symbol: str = "square"
    color: str = "#ffffff"

    def __post_init__(self):
        if (
            type(self.remove_outside_data) is not bool
            or not isinstance(self.symbol, str)
            or self.symbol not in SOMA_SYMBOLS
            or not isinstance(self.color, str)
            or not re.fullmatch(r"#[0-9a-fA-F]{6}", self.color)
        ):
            raise ValueError("Invalid soma display preferences.")

    @property
    def rgba(self) -> tuple[float, ...]:
        red, green, blue = bytes.fromhex(self.color[1:])
        return red / 255, green / 255, blue / 255, 1.0


@dataclass(frozen=True)
class StartupSettings:
    project_root: str = ""
    max_projects: int = 5
    max_mib: int = 10240
    atlas: str = "allen_mouse_25um"
    parquet: str = ""
    regional_profile: str = ""
    flatmap_cache: str = ""
    auto_start: bool = True
    color_query_results: bool = True
    somas: SomaDisplaySettings = SomaDisplaySettings()

    def __post_init__(self):
        if (
            self.atlas not in ATLAS_OPTIONS
            or type(self.auto_start) is not bool
            or type(self.color_query_results) is not bool
        ):
            raise ValueError("Invalid startup preferences.")
        for value, limit in (
            (self.max_projects, MAX_PROJECTS),
            (self.max_mib, MAX_MIB),
        ):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError("Invalid temporary project limit.")
        for path in (
            self.project_root,
            self.parquet,
            self.regional_profile,
            self.flatmap_cache,
        ):
            if not isinstance(path, str) or (path and not Path(path).is_absolute()):
                raise ValueError("Choose an absolute path.")
        if self.regional_profile and not self.parquet:
            raise ValueError("Choose a default Parquet for the regional profile.")

    @property
    def auto_start_enabled(self) -> bool:
        return bool(self.auto_start and self.project_root and self.parquet)

    @classmethod
    def load(cls) -> StartupSettings:
        # A disconnected drive should not discard the other saved defaults.
        try:
            preferences = _preferences()
            defaults = SomaDisplaySettings()
            somas = SomaDisplaySettings(
                remove_outside_data=preferences.value(
                    "somas/remove_outside_data", defaults.remove_outside_data, type=bool
                ),
                symbol=preferences.value("somas/symbol", defaults.symbol),
                color=preferences.value("somas/color", defaults.color),
            )
            return cls(somas=somas, **json.loads(preferences.value("startup", "{}")))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Could not read startup settings. Open Settings to reset them."
            ) from exc

    def save(self):
        if self.project_root:
            root = Path(self.project_root)
            if not root.is_dir() or (root / "project.json").exists():
                raise ValueError("Choose an existing root folder outside a project.")
            with TemporaryFile(dir=root):
                pass
        if self.parquet:
            validate_neuron_parquet(self.parquet)
        if self.regional_profile:
            from .analysis.region_profile import inspect_region_profile

            # Full source/atlas compatibility is checked in the regional workers.
            inspection = inspect_region_profile(self.regional_profile)
            if not inspection.valid:
                raise ValueError(f"Invalid regional profile. {inspection.issues[0]}")
            if (
                inspection.metadata.source.fast_token.size_bytes
                != Path(self.parquet).stat().st_size
            ):
                raise ValueError(
                    "The regional profile was built from a different Parquet."
                )
        if self.flatmap_cache:
            from .flatmap_region_cache import REGION_CACHE_MANIFEST_FILENAME

            if not (
                Path(self.flatmap_cache) / REGION_CACHE_MANIFEST_FILENAME
            ).is_file():
                raise ValueError(
                    f"Choose a cache folder containing {REGION_CACHE_MANIFEST_FILENAME}."
                )
        preferences = _preferences()
        # Older installations reject unknown keys in the startup JSON.
        record = asdict(self)
        for key, value in record.pop("somas").items():
            preferences.setValue(f"somas/{key}", value)
        preferences.setValue("startup", json.dumps(record))
        preferences.sync()
        if preferences.status() != preferences.NoError:
            raise OSError("Could not save startup settings.")

    def profile_for(self, source: str | Path) -> Path | None:
        if (
            self.regional_profile
            and Path(source).resolve() == Path(self.parquet).resolve()
        ):
            return Path(self.regional_profile)
        return None
