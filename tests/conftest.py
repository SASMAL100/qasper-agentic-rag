import pytest

from qasper_rag.config import Config
from qasper_rag.indexing import build_index
from qasper_rag.system import load_system


@pytest.fixture(scope="session")
def toy_cfg(tmp_path_factory):
    cfg = Config(toy=True)
    cfg.data_dir = str(tmp_path_factory.mktemp("data"))
    build_index(cfg, ["toy"])
    return cfg


@pytest.fixture(scope="session")
def toy_system(toy_cfg):
    return load_system(toy_cfg, ["toy"])
