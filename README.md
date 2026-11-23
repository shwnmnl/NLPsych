<p align="center">
  <img src="https://raw.githubusercontent.com/shwnmnl/nlpsych/main/assets/NLPsych_logo.png" alt="NLPsych logo" width="150"/>
</p>

<h1 align="center">NLPsych</h1>

NLPsych (*Natural Language Psychometrics*) lets you upload a CSV file, pick your text columns, and get instant descriptive statistics, visualize semantic embeddings, discover topics automatically, and run predictive models all in one streamlined workflow.

## V2 research workspace — preliminary alpha

V2 development is on `v2-foundation`; `v1-reference` preserves the original application
and package at commit `1dda92b`. This branch adds a project workspace with Data,
Measures, Language, Structure, Modeling, Report and saved-analysis history.

- Automatic dataset audit, editable roles, reusable text counts and exploratory figures.
- Questionnaire scoring, internal consistency and exploratory factor analysis.
- Named representations, token/truncation inspection and projection/space comparisons.
- Topic diagnostics and bounded bootstrap, seed and parameter stability analysis.
- Paired predictor blocks, baselines, repeated/nested validation and explicit restricted permutations.
- Structured reports and declarative reproduction bundles using the public Python API.

Read the [V2 user guide](docs/user_guide.md), [concepts](docs/concepts.md),
[methods reference](docs/methods_reference.md), and [developer architecture](docs/v2_architecture.md).
The [implementation and validation record](docs/v2/implementation_status.md) distinguishes
implemented methods from conditional methods and remaining human release checks.
Existing analytical APIs and advanced V1 controls remain available.

Before building a distribution, synchronize the packaged documentation:

```bash
python scripts/sync_docs.py
python scripts/build_release.py
```

> **Warning**
> `pip install` releases of NLPsych should be treated as unstable for now. If you want to use NLPsych today, prefer running it from source locally (cloning the repo). The public demo can also be used for exploration, but it runs on third-party servers, so avoid uploading sensitive data there.

## ⚙️ Features
- 📊 Descriptive statistics: word counts, sentence lengths, lexical diversity
- 🔎 Embeddings: Sentence-Transformers + dimensionality reduction (PCA, UMAP, t-SNE)
- 🧭 Topic discovery: BERTopic with configurable UMAP/PCA + HDBSCAN, topic summaries, and BERTopic topic/document visual diagnostics
- 🤖 Modeling: auto/forced classification-vs-regression, CV safeguards, and permutation tests
- 📑 Reports: HTML/Markdown outputs with per-target interpretations and example write-up sentences

## 📦 Installation

To install the full NLPsych product (library + Streamlit app + topic modeling):

```bash
pip install nlpsych
```

Use lowercase in commands and imports (`nlpsych`, `nlpsych_app`).

## 🚀 Running the app

Installed package:

```bash
nlpsych-app
```

From this repo (source/dev or Streamlit Cloud-style entrypoint):

```bash
pip install -e .
streamlit run streamlit_app.py
```

For Streamlit Community Cloud, set the main file path to `streamlit_app.py`.

## 🛠 Example Usage
```python
import pandas as pd
from nlpsych.descriptive_stats import descriptive_stats
from nlpsych.embedding import embed_text_columns_simple_base, reduce_embeddings
from nlpsych.topic_modeling import fit_topic_model, build_topic_assignments

df = pd.DataFrame({"text": [
    "Hello world. This is a tiny test.",
    "Patient denies chest pain. Vitals stable."
]})

stats_df, overall = descriptive_stats(df["text"])
print(overall["lexical_diversity"])

meta_df, emb, texts = embed_text_columns_simple_base([df["text"]])
Z = reduce_embeddings(emb, method="pca", n_components=2)
topic_model, topics, probs = fit_topic_model(
    texts,
    emb,
    cluster_reduce_method="pca",
    cluster_reduce_n_components=2,
    hdbscan_min_cluster_size=2,
    ngram_range=(1, 1),
)
topic_assignments = build_topic_assignments(meta_df, texts, topics, probs, topic_model)
````

In the app, `Embeddings` owns the document projection, while `Topics / Clusters` owns BERTopic fitting and BERTopic-specific plots. If topics have already been fit, `Embeddings` can optionally match the fitted topic reducer family/settings for a fresh 2D/3D display projection without claiming it is the exact same fitted reducer object.

The `Topics / Clusters` tab can generate BERTopic visualizations on demand:
- intertopic distance map
- topic word scores
- topic similarity heatmap
- topic hierarchy
- term score decline
- document scatter plot

## 📂 Project structure

```
root/
├── .devcontainer/
├── .streamlit/   
│   └── config.toml
├── assets/    
│   └── NLPsych_logo.png          
├── streamlit_app.py
├── src/
│   ├── nlpsych     
│   │   ├── __init__.py
│   │   ├── descriptive_stats.py
│   │   ├── embedding.py
│   │   ├── modeling.py
│   │   ├── report.py
│   │   ├── topic_modeling.py
│   │   └── utils.py
│   ├── nlpsych_app/              
│   │   ├── assets/    
│   │   │   └── NLPsych_logo.png          
│   │   ├── __init__.py
│   │   ├── app.py
│   │   ├── launch.py
│   │   └── pages/
│   │       └── Docs.py
└── tests/              
````

## 🖋 License

MIT License © 2025 Shawn Manuel

## 👇 Contributing

PRs are welcome! If you have feature ideas or bug fixes, feel free to open an issue or submit a pull request.
