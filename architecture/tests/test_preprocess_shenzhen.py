"""The Shenzhen driver de-identifies before it returns.

The site stubs (export reader, cohort filter, timing/outcome derivations) and the Shenzhen
mapping tables are the partner's to fill, so the real pipeline cannot run here. What IS ours
and must not regress is the step order around them: build_frozen_shenzhen_table stamps the
frame via anonymise_frozen, and write_node_parquet refuses a frame without that stamp — so a
driver that skipped it could not produce a parquet at all.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ARCH_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ARCH_DIR.parent
for _p in (REPO_ROOT, ARCH_DIR / "preprocessing"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from preprocessing.anonymise import ANONYMISATION_SPEC  # noqa: E402
from preprocessing.mappings import (  # noqa: E402
    FROZEN_FEATURES,
    FROZEN_OUTCOMES,
    FROZEN_RANGES,
    FROZEN_UNITS,
    ID_COL,
    RAW_ID_COL,
    is_binary_unit,
)
from preprocessing.node_parquet import write_node_parquet  # noqa: E402
import preprocess_shenzhen  # noqa: E402

TEST_KEY = bytes(range(32))


def _frozen_table(n: int = 4) -> pd.DataFrame:
    """What wide_to_frozen owes the driver: raw ids, every frozen column in range, outcomes."""
    df = pd.DataFrame({RAW_ID_COL: [f"p{i}_000{i}" for i in range(n)]})
    for feature in FROZEN_FEATURES:
        lo, hi = FROZEN_RANGES[feature]
        df[feature] = 1.0 if is_binary_unit(FROZEN_UNITS[feature]) else (lo + hi) / 2
    df["mrs_3m"], df["death_3m"], df["death_in_hospital"] = 2.0, 0.0, 0.0
    return df


@pytest.fixture
def driver_without_site_stubs(monkeypatch, tmp_path):
    """The partner's unfilled stubs stand in for a site export; the shared tail stays real."""
    monkeypatch.setattr(preprocess_shenzhen, "load_shenzhen_export", lambda path: pd.DataFrame())
    monkeypatch.setattr(preprocess_shenzhen, "build_shenzhen_cohort",
                        lambda raw, exclusions: pd.DataFrame())
    monkeypatch.setattr(preprocess_shenzhen, "assemble_wide", lambda cohort: pd.DataFrame())
    monkeypatch.setattr(preprocess_shenzhen, "wide_to_frozen", lambda wide: _frozen_table())
    monkeypatch.setattr(preprocess_shenzhen, "DEFAULT_BUILD_LOG", tmp_path / "shenzhen.build.log")


def test_build_de_identifies_before_returning(driver_without_site_stubs, tmp_path):
    frozen = preprocess_shenzhen.build_frozen_shenzhen_table(tmp_path / "export.xlsx", TEST_KEY)

    assert frozen.attrs["anonymisation"]["spec"] == ANONYMISATION_SPEC
    assert ID_COL in frozen.columns and RAW_ID_COL not in frozen.columns
    assert frozen[ID_COL].is_unique


def test_the_build_can_write_a_node_parquet(driver_without_site_stubs, tmp_path):
    """The partner's report in full: an unstamped frame cannot reach a parquet. It stamps, so
    it can — the write is the end-to-end proof, not the attrs check above."""
    frozen = preprocess_shenzhen.build_frozen_shenzhen_table(tmp_path / "export.xlsx", TEST_KEY)
    summary = write_node_parquet(frozen, tmp_path / "shenzhen_frozen.parquet", source_files={})

    assert (tmp_path / "shenzhen_frozen.parquet").exists()
    assert summary["anonymisation"]["spec"] == ANONYMISATION_SPEC

    with pytest.raises(ValueError, match="no anonymisation stamp"):
        write_node_parquet(_frozen_table().rename(columns={RAW_ID_COL: ID_COL}),
                           tmp_path / "unstamped.parquet", source_files={})
