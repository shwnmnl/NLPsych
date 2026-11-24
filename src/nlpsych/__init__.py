"""NLPsych: analyze open-ended text alongside psychometric data.

The interactive workspace lives in the separate ``nlpsych_web`` package
(launch it with ``nlpsych-web``). The analysis code it calls is organized here:

- ``nlpsych.project``     ProjectState: the dataset, variable roles and saved analyses
- ``nlpsych.project_io``  Read and write portable ``.nlpsych`` project archives
- ``nlpsych.data``        Dataset audit, text descriptives and exploratory plots
- ``nlpsych.measures``    Scale scoring, reliability and exploratory factor analysis
- ``nlpsych.language``    Text embeddings (representations), projections and comparisons
- ``nlpsych.structure``   Topic discovery (BERTopic) and stability checks
- ``nlpsych.prediction``  Cross-validated and held-out predictive modeling
- ``nlpsych.reporting``   Reports, manifests and analysis replay
"""

from importlib.metadata import version

__version__ = version("nlpsych")
