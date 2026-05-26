from pathlib import Path
import pandas as pd
import torch

def test_synthetic_files_exist_after_generation():
    # This test assumes you ran scripts/make_synthetic_data.py first.
    assert Path("data/raw/synthetic_dependency.csv").exists()

def test_processed_dependency_exists_after_preprocess():
    path = Path("data/processed/dependency_long.csv")
    assert path.exists()
    df = pd.read_csv(path)
    assert {"DepMap_ID", "gene", "dependency_score"}.issubset(df.columns)
    assert len(df) > 0

def test_graph_exists_after_build_graph():
    path = Path("data/processed/heterodata.pt")
    assert path.exists()
    data = torch.load(path, weights_only=False)
    assert "cell_line" in data.node_types
    assert "gene" in data.node_types
