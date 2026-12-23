"""Archive the input CSVs used by a Lightning run."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from lightning.pytorch import Callback

from .common import is_rank_zero


class BackupDataCsvCallback(Callback):
    """Copy each distinct input CSV into the current run's log directory."""

    _STAGE_SPLITS = {
        "fit": ("train", "val"),
        "validate": ("val",),
        "test": ("test",),
        "predict": ("predict",),
    }

    def __init__(self, save_subdir: str = "csv_backup") -> None:
        super().__init__()
        subdir = Path(save_subdir)
        if subdir.is_absolute() or not subdir.parts or ".." in subdir.parts:
            raise ValueError("save_subdir must be a subdirectory of the run log directory")
        self.save_subdir = subdir

    def setup(self, trainer, pl_module, stage: str) -> None:
        splits = self._STAGE_SPLITS.get(stage)
        if splits is None:
            return
        # Lightning broadcasts log_dir, so every rank must access it.
        log_dir = trainer.log_dir
        error = None
        if is_rank_zero(trainer):
            try:
                if not log_dir:
                    raise ValueError("the trainer has no log directory")
                self._backup(Path(log_dir) / self.save_subdir, trainer.datamodule, splits)
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                error = str(exc)
        error = trainer.strategy.broadcast(error)
        if error is not None:
            raise RuntimeError(f"CSV backup failed during {stage}: {error}")

    @staticmethod
    def _backup(root: Path, datamodule, splits: tuple[str, ...]) -> None:
        manifest = {}
        backups: dict[Path, str] = {}
        used_names = {"manifest.json"}
        for split in splits:
            records = manifest[split] = []
            for path in getattr(datamodule, f"{split}_csv_paths"):
                source = Path(path).resolve(strict=True)
                if not source.is_file():
                    raise ValueError(f"CSV source is not a file: {source}")
                if source not in backups:
                    name = source.name
                    suffix = 2
                    while name in used_names:
                        name = f"{source.stem}_{suffix}{source.suffix}"
                        suffix += 1
                    used_names.add(name)
                    backups[source] = name
                records.append({"source": str(source), "backup": backups[source]})

        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp)
            for source, name in backups.items():
                shutil.copy2(source, staging / name)
            manifest_path = staging / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            for name in backups.values():
                (staging / name).replace(root / name)
            manifest_path.replace(root / manifest_path.name)
