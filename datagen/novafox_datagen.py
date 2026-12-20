"""NovaFox MolmoSpaces data-generation configs: scripted open/close demonstrations on TRAINING houses only.

Run in the MolmoSpaces checkout's venv, with this directory on PYTHONPATH:
  PYTHONPATH=<checkout>:~/novafox/datagen MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    <checkout>/.venv/bin/python -m molmo_spaces.data_generation.main novafox_datagen:NovaFoxOpenTest
"""

import os
from pathlib import Path
from typing import Any

from molmo_spaces.data_generation.config.object_manipulation_datagen_configs import (
    FrankaCloseDataGenConfig,
    FrankaOpenDataGenConfig,
)
from molmo_spaces.data_generation.config_registry import register_config

OUT = Path(os.environ.get('NOVAFOX_DATAGEN_OUT', str(Path.home() / 'molmo-datagen')))
WORKERS = int(os.environ.get('NOVAFOX_DATAGEN_WORKERS', '12'))
HOUSES = os.environ.get('NOVAFOX_DATAGEN_HOUSES')  # e.g. "0-79"
SAMPLES = int(os.environ.get('NOVAFOX_DATAGEN_SAMPLES', '4'))


def _houses():
    if not HOUSES:
        return None
    out = []
    for part in HOUSES.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


SCENES = os.environ.get('NOVAFOX_DATAGEN_SCENES')  # e.g. "procthor-10k"; default: the config's own (ithor)


def _apply(cfg) -> None:
    assert cfg.data_split == 'train', 'NovaFox generates on training houses only'
    if SCENES:
        cfg.scene_dataset = SCENES
    houses = _houses()
    if houses is not None:
        cfg.task_sampler_config.house_inds = houses
    cfg.task_sampler_config.samples_per_house = SAMPLES


@register_config('NovaFoxFrankaOpen')
class NovaFoxFrankaOpen(FrankaOpenDataGenConfig):
    num_workers: int = WORKERS
    output_dir: Path = OUT / 'open'

    def model_post_init(self, _context: Any) -> None:
        super().model_post_init(_context)
        _apply(self)


@register_config('NovaFoxFrankaClose')
class NovaFoxFrankaClose(FrankaCloseDataGenConfig):
    num_workers: int = WORKERS
    output_dir: Path = OUT / 'close'

    def model_post_init(self, _context: Any) -> None:
        super().model_post_init(_context)
        _apply(self)
