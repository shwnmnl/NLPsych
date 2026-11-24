"""End-to-end synthetic workspace transitions and predictor assembly."""

import numpy as np
import pandas as pd

from nlpsych.prediction import build_predictor_blocks
from nlpsych.shared import AnalysisResult


def test_representation_blocks_align_rows_and_fixed_scores_can_be_combined():
    frame = pd.DataFrame({"score": [1.0, 2.0, 3.0], "target": [3.0, 4.0, 5.0]}, index=[10, 20, 30])
    representation = AnalysisResult(
        "representation",
        results={
            "embeddings": np.array([[1.0, 0.0], [3.0, 2.0], [8.0, 9.0]]),
            "metadata": pd.DataFrame({"source_column": ["a", "b", "a"], "index": [20, 20, 10]}),
        },
    )
    matrices = build_predictor_blocks(
        frame,
        {"combined": {"variables": ["score"], "representations": ["rep"]}},
        representations={"rep": representation},
    )
    matrix = matrices["combined"]
    assert matrix.index.tolist() == [10, 20, 30]
    assert matrix.loc[20, "embedding::rep::0"] == 2
    assert pd.isna(matrix.loc[30, "embedding::rep::0"])
    assert matrix.attrs["direct_columns"] == ["score", "embedding::rep::0", "embedding::rep::1"]
