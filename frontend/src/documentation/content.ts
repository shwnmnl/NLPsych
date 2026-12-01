export type DocumentationSection = {
  title: string;
  paragraphs?: string[];
  steps?: string[];
  bullets?: string[];
  terms?: Array<{ term: string; definition: string }>;
  note?: { label: string; body: string; tone?: "info" | "warning" };
  code?: string;
  visual?: "embedding-similarity" | "validation-boundary" | "predictive-inference";
  advanced?: boolean;
};

export type DocumentationPage = {
  id: string;
  label: string;
  group: "Begin" | "Analyze" | "Communicate" | "Reference";
  title: string;
  summary: string;
  keywords: string[];
  minutes: string;
  tutorial?: { title: string; scenario: string; steps: string[]; result: string };
  sections: DocumentationSection[];
  /** External reading (`href`) or a method note bundled from docs/ (`note`, its file name). */
  references?: Array<{ label: string; href?: string; note?: string }>;
};

export const documentationPages: DocumentationPage[] = [
  {
    id: "start",
    label: "Start here",
    group: "Begin",
    title: "New to NLPsych? Start here",
    summary:
      "This guide starts with the research question—not the algorithm—and shows how NLPsych turns a dataset into inspectable, reusable scientific objects.",
    keywords: ["overview", "workflow", "demo", "local", "research question"],
    minutes: "5 minute orientation",
    tutorial: {
      title: "Choose your own route",
      scenario:
        "Suppose you have survey responses, a participant ID, a written response, and one or more psychological scores. You do not need to use every area of NLPsych.",
      steps: [
        "If you first need to understand the file, continue to Open & review data.",
        "If you are unsure what embeddings or semantic maps mean, read How text analysis works before changing settings.",
        "If you already have a reviewed project, jump to Represent language, Discover topics, Score questionnaires, or Predict outcomes.",
        "When you have results worth communicating, use Figure Studio and Reports; neither recomputes the underlying analysis.",
      ],
      result:
        "You should leave this page knowing which single next action matches your research question. There is no required end-to-end pipeline.",
    },
    sections: [
      {
        title: "Start with the question, not the menu",
        terms: [
          {
            term: "Understand a new file",
            definition:
              "Begin in Working Data and Dataset review. Confirm what one row represents, which fields contain text or outcomes, and whether repeated rows belong to the same participant.",
          },
          {
            term: "Represent language",
            definition:
              "Use Language when you need reusable embeddings or want to compare how different language models represent the same texts.",
          },
          {
            term: "Explore recurring themes",
            definition:
              "Use Structure for exploratory topic discovery after you have a reviewed text representation.",
          },
          {
            term: "Build or inspect a measure",
            definition:
              "Use Measures to score a scale (its page also shows how well the items hang together) or to check item structure with a factor model.",
          },
          {
            term: "Predict an outcome",
            definition:
              "Use Modeling when the question concerns held-out predictive performance or whether one set of predictors adds to another.",
          },
          {
            term: "Communicate results",
            definition:
              "Use Figure Studio and Reports after a scientific result has been saved. They refine presentation without rerunning the analysis.",
          },
        ],
      },
      {
        title: "Choose the right environment",
        terms: [
          {
            term: "Local",
            definition:
              "The complete application. It can open your files, download a model only after confirmation, run Python analyses, and export portable projects.",
          },
          {
            term: "Read-only demo",
            definition:
              "A read-only synthetic project. It uses the same React viewers but makes no API calls and cannot upload data or fit a new analysis.",
          },
        ],
        note: {
          label: "How to tell",
          body: "The badge in the application header always says Local or Read-only demo.",
        },
      },
      {
        title: "A practical first session",
        steps: [
          "Open a CSV, TSV, XLSX, or an existing .nlpsych project in the local application.",
          "Inspect Working Data, then complete Dataset review when NLPsych needs confirmation about roles, language, identifiers, or text handling.",
          "Create reusable scientific objects—such as a text representation, score, topic solution, or predictive experiment—rather than treating a screen as the result.",
          "Reopen saved objects from the Project Library, refine figures, and assemble a source-linked report.",
          "Export the .nlpsych project when you need the data, analyses, and workspace to travel together.",
        ],
      },
      {
        title: "How a result reads",
        paragraphs: [
          "Every saved result opens on one page that reads from the top: the answer in a sentence or two, the evidence behind it (the key figure and the checks that matter), a methods paragraph you can paste into a paper, and the full record (every table, setting and diagnostic) folded away at the bottom. Read the answer first, then decide how deep to go.",
          "Long runs appear in a tray at the bottom of the screen and keep going while you work elsewhere in the project.",
        ],
      },
      {
        title: "The areas are connected, not mandatory",
        paragraphs: [
          "Working Data, Language, Structure, Measures, Modeling, Figures, and Reports are independent research areas. Use only the parts justified by your question and design. A topic model is not a required precursor to prediction, and a semantic map is not evidence of a psychological construct.",
        ],
      },
      {
        title: "Four questions to write down before clicking Run",
        steps: [
          "What is the observation: a person, a visit, a document, or something else?",
          "What do you want to describe, compare, or predict?",
          "Which observations must stay together—for example, repeated responses from one participant?",
          "What result would change your interpretation, and what would merely be an attractive visualization?",
        ],
        note: {
          label: "Why begin here",
          body: "These answers determine data roles, validation splits, and the meaning of a result more than most model settings do.",
        },
      },
    ],
    references: [{ label: "Core concepts", note: "concepts" }],
  },
  {
    id: "foundations",
    label: "How text analysis works",
    group: "Begin",
    title: "How NLPsych turns language into analyzable data",
    summary:
      "Computers do not receive meaning directly. NLPsych uses a language model to turn each text into numbers, then uses those numbers for maps, topics, comparisons, and prediction.",
    keywords: [
      "beginner",
      "embedding",
      "vector",
      "semantic",
      "similarity",
      "projection",
      "pca",
      "topic",
      "prediction",
    ],
    minutes: "10 minute primer",
    tutorial: {
      title: "A three-response example",
      scenario:
        "Imagine three responses: “I felt supported by my friends,” “My family helped me,” and “I planned tomorrow’s schedule.” A suitable model may place the first two closer together because they share learned patterns about social support.",
      steps: [
        "The model converts each response into a long list of numbers called an embedding or representation.",
        "Distance between those lists provides one model-dependent notion of similarity.",
        "A semantic map compresses hundreds of numbers into two coordinates so you can look for broad patterns.",
        "A topic model groups responses using the chosen representation and settings, then summarizes groups with words and example documents.",
        "A predictive model asks whether those numbers help predict a declared outcome for held-out observations.",
      ],
      result:
        "Embedding, map, topic, and prediction are different objects answering different questions. One should never be interpreted as if it were another.",
    },
    sections: [
      {
        title: "From a response to a scientific result",
        paragraphs: [
          "Imagine three responses: “I felt supported by my friends,” “My family helped me,” and “I planned tomorrow’s schedule.” A suitable language model may place the first two closer together because they share learned patterns about social support. That relationship is a property of this model's representation—not a direct measurement of the writers' psychology.",
        ],
        steps: [
          "The model converts each response into a numerical embedding.",
          "A semantic map compresses those high-dimensional embeddings into two coordinates for inspection.",
          "A topic model groups documents using a chosen representation and clustering procedure.",
          "A predictive model asks whether declared inputs predict an outcome for observations excluded from fitting.",
        ],
        note: {
          label: "Keep the objects distinct",
          body: "An embedding, projection, topic solution, and predictive experiment answer different questions. One should not be interpreted as if it were another.",
        },
      },
      {
        title: "1. What is a text embedding?",
        paragraphs: [
          "A text embedding is a numerical summary produced by a model trained on large collections of language. Texts used in similar ways often receive similar vectors. The model is capturing learned statistical regularities—not reading intent, diagnosing a person, or discovering causal mechanisms.",
          "Semantic similarity means closeness under a particular model, source text, pooling rule, and similarity function. Cosine similarity compares the angle between vectors: vectors pointing in similar directions receive a higher score even when their magnitudes differ. The score has no universal psychological cutoff and is not the probability that two texts mean the same thing.",
        ],
        visual: "embedding-similarity",
        terms: [
          {
            term: "Document",
            definition:
              "The unit of text being represented: for example, one open-ended response, note, or narrative.",
          },
          {
            term: "Embedding / representation",
            definition:
              "A vector—often hundreds of numbers—that summarizes the document according to a particular model and handling policy.",
          },
          {
            term: "Similarity",
            definition:
              "A mathematical comparison between vectors. It may reflect topic, wording, style, length, or other patterns learned by the model.",
          },
        ],
      },
      {
        title: "2. Why the model and text handling matter",
        paragraphs: [
          "Different models were trained on different data and objectives, support different languages, and accept different amounts of text. The same responses can therefore have somewhat different relationships in different representation spaces. Comparing representations is a sensitivity analysis, not a contest with a universal winner.",
        ],
        note: {
          label: "Token limits",
          body: "A model can only read a limited number of tokens at once. NLPsych makes you choose whether to retain long text through chunking or use only the beginning, and records that choice.",
        },
      },
      {
        title: "3. A map is a compressed view",
        paragraphs: [
          "Embeddings usually have hundreds of dimensions; a screen has two. PCA, UMAP, and similar reducers create a two-dimensional view by preserving particular aspects of the original space. PCA preserves directions of variance through a linear transformation; neighborhood methods such as UMAP optimize a different, nonlinear objective. Nearby points can be informative, but apparent gaps or clusters may be created, exaggerated, or hidden by the projection.",
        ],
        note: {
          label: "Good beginner question",
          body: "Ask “how much of the original geometry survives this view?” before asking “what does this cluster mean?”",
          tone: "warning",
        },
      },
      {
        title: "4. Topics and prediction answer different questions",
        terms: [
          {
            term: "Topic discovery",
            definition:
              "Exploratory grouping: which responses form coherent neighborhoods under this representation and configuration?",
          },
          {
            term: "Prediction",
            definition:
              "Generalization: can inputs predict a declared outcome for observations excluded from fitting?",
          },
          {
            term: "Interpretation",
            definition:
              "The researcher's reasoned account of what a pattern may mean, constrained by design, diagnostics, alternatives, and domain knowledge.",
          },
        ],
      },
      {
        title: "5. What these methods do not prove",
        bullets: [
          "Semantic similarity does not prove psychological equivalence.",
          "A visible cluster does not validate a construct or population taxonomy.",
          "Prediction does not by itself establish causation or practical importance.",
          "A model trained on broad internet or literary text may not represent specialized or culturally specific language well.",
        ],
      },
    ],
    references: [
      { label: "Core concepts", note: "concepts" },
      { label: "SentenceTransformers documentation", href: "https://www.sbert.net/docs/" },
    ],
  },
  {
    id: "projects",
    label: "Save & share projects",
    group: "Communicate",
    title: "Save your work without losing its history",
    summary:
      "A project holds source data, derived variables, scientific objects, provenance, and portable workspace metadata. Closing a result does not delete it.",
    keywords: ["archive", "nlpsych", "privacy", "draft", "open", "project", "delete", "rename"],
    minutes: "7 minute guide",
    tutorial: {
      title: "Pause today and continue tomorrow",
      scenario:
        "You have reviewed a dataset, created a representation, and started configuring a predictive model—but the model has not been run yet.",
      steps: [
        "Leave the unfinished Modeling settings as they are. Unsaved settings are kept as a draft, and the draft travels with the exported project.",
        "Use Export project in the local header and save the resulting .nlpsych file somewhere appropriate for the data's sensitivity.",
        "Next time, choose Open NLPsych project on the start screen and select that file, or start the app with nlpsych-web --open followed by the file's path.",
        "Confirm that your open results, draft settings, saved analyses, and pinned report and figure versions reopen before deleting the older copy.",
      ],
      result:
        "Reopening restores the configuration without rerunning a computation. Interrupted running drafts return as resumable, nonrunning drafts.",
    },
    sections: [
      {
        title: "What a .nlpsych project file contains",
        bullets: [
          "The dataset exactly as analyzed, with roles and language choices.",
          "Every saved analysis with its settings, seeds, software versions, dependencies and results; figures and report revisions, with a rendered copy of each report.",
          "A README and a reproducibility manifest for anyone who receives the file. Running nlpsych-replay on the file re-runs every replayable analysis and reports whether each matches its saved numbers.",
          "The open result in each area, selections and unfinished drafts, so the project reopens as you left it.",
          "Not included: model weights and live fitted objects such as a BERTopic model; analyses are re-run from their recorded settings instead.",
        ],
        note: {
          label: "Privacy",
          body: "A project file contains the complete dataset and row-level outputs. Share it only as your data-governance rules allow; a report exported on its own (HTML or Markdown) contains no dataset.",
          tone: "warning",
        },
      },
      {
        title: "Close, archive, and delete mean different things",
        terms: [
          {
            term: "Close a result",
            definition: "Takes it off the screen. The saved result is not changed.",
          },
          {
            term: "Archive",
            definition:
              "Hides a saved result while keeping it and everything that depends on it. It can be restored later and is kept in the project file.",
          },
          {
            term: "Delete",
            definition:
              "Permanent. NLPsych first checks which results depend on it and refuses to delete anything that is still used.",
          },
          {
            term: "Rename",
            definition: "Changes a saved result's name everywhere it appears.",
          },
        ],
      },
      {
        title: "Static demonstration boundary",
        paragraphs: [
          "GitHub Pages can serve the landing page and prepared synthetic workspace because both are static assets. Reading local files, running Python, fitting models, changing saved objects, and exporting a live project require the local FastAPI application.",
        ],
      },
    ],
  },
  {
    id: "data",
    label: "Open & review data",
    group: "Begin",
    title: "Understand the data before analyzing it",
    summary:
      "Working Data supports Table, Map, and Split exploration. Dataset review confirms the meanings that file parsing and heuristics cannot know.",
    keywords: [
      "upload",
      "csv",
      "xlsx",
      "review",
      "table",
      "map",
      "split",
      "roles",
      "language",
      "participant",
    ],
    minutes: "10 minute guide",
    tutorial: {
      title: "Follow along with a survey file",
      scenario:
        "Your CSV has participant_id, response, age, condition, and wellbeing_score. Some participants contributed more than one response.",
      steps: [
        "Choose New project from file and open the CSV. NLPsych moves directly to Working Data.",
        "In Table view, check that columns and missing values look plausible. In Split view, click several map points and confirm that the corresponding text is focused in the table.",
        "Treat the automatic map as a preliminary orientation only; it is labelled preliminary and is not saved.",
        "Click Start review. Confirm response as text, participant_id as the grouping/identifier variable, wellbeing_score as an outcome if that matches your design, and the language of response.",
        "Resolve genuine warnings, then Finish review. NLPsych returns to Working Data.",
      ],
      result:
        "You now have reviewed column meanings and, when requested, a first reusable text representation. No topic or predictive result has been inferred yet.",
    },
    sections: [
      {
        title: "After a new upload",
        paragraphs: [
          "The local application opens Working Data immediately. If a text field and a compatible local model are available, it prepares a provisional PCA map asynchronously while the participant/text table remains usable.",
        ],
        bullets: [
          "Table shows loaded records; the full-data table retains every column.",
          "Map shows an existing saved projection when one exists, otherwise an explicitly preliminary unsaved preview.",
          "Split links point selection to the corresponding table record using canonical observation identities.",
          "A preliminary map is exploratory and review-incomplete; it is not a verified or saved representation.",
        ],
      },
      {
        title: "What Dataset review confirms",
        bullets: [
          "Variable roles, including text, outcomes, identifiers, questionnaire items, and ordinary predictors.",
          "Text language when detection is uncertain or a suggestion still needs confirmation.",
          "Duplicate rows, repeated participant identities, missingness, item-family suggestions, and other diagnostics requiring judgment.",
          "The first reusable text representation when its model and length-handling choices are ready.",
        ],
        note: {
          label: "No artificial checklist",
          body: "If no finding needs a decision, review should say so. Finishing review returns you to Working Data.",
        },
      },
      {
        title: "Check the unit, missingness, and coding",
        paragraphs: [
          "Before creating a representation or model, decide what one row means. If participants contribute several texts, the participant identifier may need to define groups in later validation. Inspect blanks, impossible values, category spellings, and outcome coding rather than assuming that a successfully parsed column is scientifically ready.",
        ],
        note: {
          label: "Repeated observations",
          body: "Rows from the same participant are not independent merely because they appear on separate lines. Record the grouping variable during review so later analyses can preserve the intended boundary.",
          tone: "warning",
        },
      },
      {
        title: "Observation identity matters",
        paragraphs: [
          "Row numbers are not treated as scientific identity. Linking among maps, tables, predictions, and saved objects uses canonical observation IDs, which protects selection when views are sorted, filtered, paged, or reopened.",
        ],
      },
    ],
  },
  {
    id: "language",
    label: "Represent language",
    group: "Analyze",
    title: "Create and compare reusable text representations",
    summary:
      "A representation records source text, model identity, token coverage, length handling, normalization, row alignment, and provenance—not just an embedding matrix.",
    keywords: [
      "embedding",
      "representation",
      "hugging face",
      "token",
      "truncation",
      "chunk",
      "normalize",
      "compare",
      "sentence transformer",
    ],
    minutes: "12 minute guide",
    tutorial: {
      title: "Create your first reusable representation",
      scenario:
        "You have one reviewed English response column. Most responses are short, but several are much longer than the others.",
      steps: [
        "Open Language, choose New text representation, and confirm the source text under Which texts?",
        "Under Which model?, choose a model whose description covers English and your general use. If it is not on this computer yet, check its stated size before choosing Download and use.",
        "Leave Texts longer than the model's limit on Split into parts only when needed (the recommended setting, under Change settings). Text that fits is encoded as is; only over-limit texts are split, with each part weighted by its length.",
        "Tick Also try a second model and compare if you want to know how much your results depend on the model.",
        "Click Create representation. Its page states how many texts were represented and how long ones were handled; the full record lists token counts per text. Check this before using it in Structure or Modeling.",
        "With a second model ticked (or later, with Compare two models), NLPsych carries over the source and length policy, aligns documents, saves the second representation, and opens the comparison.",
      ],
      result:
        "You should have two source-aligned representations and a comparison describing where their global geometry, neighborhoods, or individual documents differ.",
    },
    sections: [
      {
        title: "Choose text and a compatible encoder",
        paragraphs: [
          "The model catalog describes supported SentenceTransformer encoders, language coverage, context limit, output dimension, license, local installation state, and approximate download size. NLPsych never silently downloads or switches a model. A custom Hugging Face identifier must already be installed locally and remains the researcher's responsibility to verify.",
        ],
      },
      {
        title: "Curated model comparison",
        terms: [
          {
            term: "MiniLM L6 · English",
            definition:
              "256-token context · 384 dimensions · about 91 MB · Apache-2.0. NLPsych's fast default for ordinary English responses.",
          },
          {
            term: "MPNet · English",
            definition:
              "384-token context · 768 dimensions · about 438 MB · Apache-2.0. A larger English sensitivity comparison, with higher CPU and memory cost.",
          },
          {
            term: "Granite small English R2",
            definition:
              "8,192-token context · 384 dimensions · about 95 MB · Apache-2.0. The most accessible curated option for substantially longer English responses.",
          },
          {
            term: "Nomic Embed v1.5 · deferred",
            definition:
              "8,192-token context · 768 dimensions · about 547 MB · Apache-2.0. It currently requires remote model code under NLPsych's pinned runtime, so it is documented but not downloadable in the app.",
          },
          {
            term: "Multilingual MiniLM",
            definition:
              "128-token context · 384 dimensions · about 471 MB · Apache-2.0. Compact inference across 50 languages, but a short context window.",
          },
          {
            term: "Multilingual E5 small",
            definition:
              "512-token context · 384 dimensions · about 471 MB · MIT. Supports roughly 100 languages; NLPsych uses its documented symmetric-task query prefix.",
          },
          {
            term: "Granite 97M multilingual R2",
            definition:
              "32,768-token context · 384 dimensions · about 195 MB · Apache-2.0. The compute-conscious long-context multilingual choice, with enhanced training support for 52 languages.",
          },
          {
            term: "Granite 311M multilingual R2",
            definition:
              "32,768-token context · 768 dimensions · about 623 MB · Apache-2.0. A larger multilingual alternative when local compute and memory permit.",
          },
          {
            term: "Qwen3 Embedding 0.6B",
            definition:
              "32,768-token context · 1,024 dimensions · about 1.2 GB · Apache-2.0. Broad multilingual coverage with the highest CPU and memory cost in this curated list.",
          },
        ],
      },
      {
        title: "Practical selection guidance",
        bullets: [
          "Begin with MiniLM L6 for English data when responses fit comfortably and you want a fast, reproducible first representation.",
          "For long English responses, Granite small English R2 increases context substantially without a large download.",
          "For multilingual data, choose a model whose stated language coverage includes the study languages; broad coverage does not guarantee equal performance in every language.",
          "Granite 97M multilingual R2 is the accessible long-context multilingual starting point. The 311M Granite and Qwen options require more memory and CPU time.",
          "Treat a second model as a sensitivity analysis. Do not select a model solely because it is larger or has a longer context window.",
        ],
        note: {
          label: "Context is a capacity, not a promise",
          body: "A larger context window prevents forced truncation, but it does not guarantee that very long responses are represented better, remove length effects, or establish validity for a psychological construct.",
          tone: "warning",
        },
      },
      {
        title: "Length handling is separate from length variability",
        terms: [
          {
            term: "Automatic",
            definition:
              "Uses ordinary encoding when text fits; over-limit text uses token-weighted chunks so content is retained.",
          },
          {
            term: "Preserve full text",
            definition: "Uses token-weighted chunk aggregation for over-limit documents.",
          },
          {
            term: "Beginning only",
            definition:
              "Uses the initial token window and records estimated information loss. Explicit acknowledgement is required when content is dropped.",
          },
          {
            term: "Equal-weight sections",
            definition:
              "A more specialized policy in which each chunk contributes equally, including a shorter final chunk.",
          },
        ],
        note: {
          label: "Interpret carefully",
          body: "Chunking addresses model token limits. It does not by itself remove associations between document length and semantic content. Unit-vector normalization changes vector magnitude, not how much text was represented.",
          tone: "warning",
        },
      },
      {
        title: "Compare aligned representations",
        paragraphs: [
          "Choose a saved baseline and either another saved representation or another installed model. NLPsych carries forward source text and length settings, creates the alternate when necessary, aligns shared observations, and focuses the saved comparison.",
        ],
        bullets: [
          "Global geometry summarizes whether pairwise relationships are broadly preserved.",
          "Nearest-neighbor overlap summarizes local agreement.",
          "Per-document displacement identifies narratives whose neighborhoods change most.",
          "These diagnostics describe sensitivity to representation choice; they do not declare one model scientifically correct.",
        ],
      },
      {
        title: "How to read the comparison without choosing a winner too quickly",
        steps: [
          "Start with the plain-language interpretation, which combines the reported metrics rather than presenting a single score as decisive.",
          "Use global agreement to ask whether the broad shape is similar, and neighbor overlap to ask whether local document neighborhoods are similar.",
          "Inspect the most displaced documents. Differences may reveal domain language, very long responses, negation, or model-specific sensitivity.",
          "Prefer a model because its language coverage, intended use, robustness, and downstream validation fit the study—not merely because one agreement statistic is higher.",
        ],
      },
    ],
    references: [
      { label: "Language methods and diagnostics", note: "language" },
      {
        label: "SentenceTransformers model and embedding documentation",
        href: "https://www.sbert.net/docs/",
      },
      {
        label: "MiniLM model card",
        href: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
      },
      {
        label: "MPNet model card",
        href: "https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
      },
      {
        label: "IBM Granite embedding model cards",
        href: "https://huggingface.co/collections/ibm-granite/granite-embedding-models",
      },
      {
        label: "Multilingual E5 model card",
        href: "https://huggingface.co/intfloat/multilingual-e5-small",
      },
      {
        label: "Qwen3 Embedding model card",
        href: "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
      },
    ],
  },
  {
    id: "structure",
    label: "Discover topics",
    group: "Analyze",
    title: "Discover and inspect topic structure",
    summary:
      "Topic solutions are exploratory saved objects tied to a representation, reducer, clustering configuration, and aligned source documents.",
    keywords: [
      "topic",
      "bertopic",
      "hdbscan",
      "umap",
      "pca",
      "cluster",
      "stability",
      "documents",
      "smallest topic",
      "search",
      "coherence",
    ],
    minutes: "12 minute guide",
    tutorial: {
      title: "Explore patterns in open-ended responses",
      scenario:
        "You have 300 reviewed responses and a saved representation. You want to explore recurring themes, not claim a fixed population taxonomy.",
      steps: [
        "Open Structure, choose Find topics, and pick the saved representation under Which texts?. Check the number of texts shown before fitting.",
        "Leave How small can a topic be? on Find it for me. NLPsych tries about six smallest-topic sizes under three random seeds, then fits the middle of the range whose topics agree most across seeds and leave the fewest responses out. Every size it tried stays visible on the result page. Choose Set it myself if you already have a size in mind.",
        "Keep UMAP (the default, under Change settings) for the reduction step unless you have a reason to prefer PCA. NLPsych will not silently swap reducers. Tick Check stability afterwards to refit with other seeds or resampled data and see which topics come back.",
        "Click Find topics. The solution is saved and its page opens with the answer first. Begin with topic sizes, unassigned responses, typical terms, and representative responses.",
        "Click a topic to see it on the document map and read its responses, strongest fit first. Name a topic only after reading both strong and borderline members; NLPsych never names topics for you.",
        "Other views (top terms per topic, topic relationships, a similarity heatmap, the topic hierarchy, term ranks, and a document view) are in the View menu, and Make another view builds one.",
      ],
      result:
        "You have one reproducible exploratory solution. Save and compare plausible alternatives rather than repeatedly tuning until one picture looks persuasive.",
    },
    sections: [
      {
        title: "Defaults and the smallest topic size",
        bullets: [
          "The smallest topic size is the main decision: smaller values give more, narrower topics and more unassigned responses become topics; larger values merge them. By default it is 2% of the documents, kept between 5 and 50. That is a starting point, not an optimum.",
          "Find it for me compares candidate sizes before fitting. Seed agreement (adjusted Rand index; Hubert & Arabie, 1985) near 1 means the same solution appears regardless of the random start; a range of topic counts means it depends on the seed.",
          "Shortlisted sizes are those no other size clearly beats: better on one criterion (agreement, coherence, cluster validity, unassigned share) and no worse on any, beyond small tie margins. Choose among them by reading their topics.",
          "Automatic coherence scores agree only loosely with human judgments (Hoyle et al., 2021), so no number replaces reading representative responses.",
          "Topic words come from c-TF-IDF on one joined document per topic (Grootendorst, 2022). Every word is eligible, so a topic's distinctive words are kept; common English stop words are removed unless the text is in another language.",
          "Clustering uses HDBSCAN (Campello, Moulavi, & Sander, 2013; McInnes, Healy, & Astels, 2017) on a UMAP reduction of the embeddings. Responses that fit no topic stay unassigned rather than being forced into one.",
        ],
      },
      {
        title: "Fit a topic solution",
        steps: [
          "Choose Find topics and a saved representation, and confirm that the number of texts is sufficient.",
          "Let NLPsych find the smallest topic size, or set it yourself. Reducer and clustering settings are under Change settings; runtime requirements are checked without silently substituting another method.",
          "Find topics fits and saves the solution, then opens its page: the answer, the topics, Is it robust?, the other sizes tried, a methods paragraph, and the full record with diagnostics.",
          "Use Save topic membership as variables when later analyses, such as Modeling, need the topics.",
        ],
      },
      {
        title: "Compare and validate alternatives",
        paragraphs: [
          "Compare two solutions matches the same responses across two saved solutions and says which topics stay, merge, or split; neither is refit. A stability check (after fitting, or from a solution's page) refits with other seeds or resampled data. Stability checks distinguish rerun failure, incomplete coverage, unmatched topics, membership agreement, and global stability. Coherence, silhouette, persistence, and lexical diversity describe different properties; none is a single test of topic validity (Lau, Newman, & Baldwin, 2014).",
        ],
        note: {
          label: "Exploratory boundary",
          body: "A coherent or stable topic is not automatically a psychological construct. Topic labels remain researcher annotations, and a stable subset does not imply that the entire solution is stable.",
          tone: "warning",
        },
      },
      {
        title: "Archive behavior",
        advanced: true,
        paragraphs: [
          "Saved figures and assignments remain available after project restoration. Some model-dependent new plots require the in-memory fitted BERTopic object and therefore cannot be regenerated after an archive reopen; the viewer reports this limitation rather than fabricating a substitute.",
        ],
      },
    ],
    references: [
      { label: "Structure discovery and validation", note: "structure" },
      {
        label: "Lau, Newman, & Baldwin (2014): topic coherence",
        href: "https://aclanthology.org/E14-1056/",
      },
      {
        label: "Grootendorst (2022): BERTopic",
        href: "https://arxiv.org/abs/2203.05794",
      },
      {
        label: "Campello, Moulavi, & Sander (2013): HDBSCAN",
        href: "https://doi.org/10.1007/978-3-642-37456-2_14",
      },
      {
        label: "Hoyle et al. (2021): limits of automated coherence",
        href: "https://arxiv.org/abs/2107.02173",
      },
      {
        label: "Moulavi et al. (2014): density-based cluster validity",
        href: "https://doi.org/10.1137/1.9781611973440.96",
      },
    ],
  },
  {
    id: "measures",
    label: "Score questionnaires",
    group: "Analyze",
    title: "Score questionnaires and inspect measurement",
    summary:
      "Measures supports explicit score definitions, contextual internal-consistency checks, and exploratory factor analysis while keeping assumptions visible.",
    keywords: [
      "questionnaire",
      "score",
      "reverse",
      "missing",
      "alpha",
      "omega",
      "reliability",
      "factor",
      "efa",
    ],
    minutes: "12 minute guide",
    tutorial: {
      title: "Score a six-item questionnaire",
      scenario:
        "Your file contains items_1 through items_6, scored from 1 to 5. The published key says items_2 and items_5 are reversed, and a mean may be computed when at least five items are observed.",
      steps: [
        "Open Measures, choose Score a scale, and pick the six items under Choose items. A detected questionnaire is only a convenience; verify it against the actual instrument key.",
        "Set the answer range to 1–5, mark items_2 and items_5 as reverse-keyed, combine answers by Mean, and under Change settings allow one missing item per person.",
        "Read the preview, which updates as you change the form. Check a complete case, a reversed response, and a case at the missingness boundary by hand.",
        "Give the scale a meaningful name and click Save scale. It becomes an ordinary project variable with lineage back to the items and scoring rule.",
        "On the scale's page, read How each item behaves and Does it measure one thing? as contextual checks, not a pass/fail validity test. Use Check item structure only when the sample and research question support an exploratory latent-variable analysis.",
      ],
      result:
        "You have a reproducible score definition and derived variable. NLPsych has not established that the instrument is valid in this sample.",
    },
    sections: [
      {
        title: "Score questionnaire items",
        bullets: [
          "Select items manually or start from a detected questionnaire; suggestions are never treated as an official key.",
          "Declare item ranges, reverse coding, sum or mean aggregation, subscales, and the maximum permitted missing fraction.",
          "Preview scored rows before saving the derived variable and reusable scoring specification. Use this scoring in your own code downloads the rule as a Python or R function.",
          "Prorating a sum and interpreting a composite are substantive assumptions, not formatting choices.",
        ],
      },
      {
        title: "Internal consistency",
        paragraphs: [
          "Each scale's page reports these checks under How each item behaves and Does it measure one thing?. Alpha, corrected item-total correlations, alpha-if-deleted, and an optional one-factor Gaussian omega are contextual checks computed on a stated cohort. They do not establish dimensionality, construct validity, temporal stability, or measurement invariance. Interpret them in relation to the instrument, sample, dimensionality, and assumptions—not a universal cutoff (Flora, 2020).",
        ],
      },
      {
        title: "Item structure (exploratory factors)",
        paragraphs: [
          "Choose Check item structure. How many factors? runs parallel analysis and MAP to suggest candidate counts; Fit N factors fits the model you choose. Correlations can be Pearson, Spearman ranks, or polychoric and polyserial for ordinal items (Automatic or Heterogeneous); maximum likelihood needs Pearson.",
          "Factors are inferred from a statistical model; they are not directly observed psychological traits. Choose correlation, estimator, factor count, rotation, and score method explicitly. Use factorability, scree, parallel analysis, loadings, and residual fit as evidence rather than allowing one diagnostic to decide the interpretation. PCA summarizes total variance and is not interchangeable with common-factor analysis.",
        ],
        note: {
          label: "Prediction boundary",
          body: "A factor score fitted on the full dataset must not be treated as independently known inside predictive validation. Use a supported training-fold procedure when factor estimation is part of a predictive pipeline.",
          tone: "warning",
        },
      },
    ],
    references: [
      { label: "Measures guide and methods", note: "measures" },
      {
        label: "Flora (2020): coefficient alpha and omega",
        href: "https://doi.org/10.1177/2515245920951747",
      },
    ],
  },
  {
    id: "modeling",
    label: "Predict outcomes",
    group: "Analyze",
    title: "Declare the generalization question before fitting",
    summary:
      "Two designs (predict one or more outcomes, or compare feature sets for one outcome) under two evaluation types (all-data cross-validation or a protected test set). Tuning and the valid statistical tests run by default.",
    keywords: [
      "prediction",
      "cross validation",
      "adcv",
      "independent test",
      "its",
      "feature set",
      "compare",
      "tuning",
      "ridge",
      "permutation",
      "confidence interval",
      "nested",
    ],
    minutes: "15 minute guide",
    tutorial: {
      title: "Ask whether language adds predictive information",
      scenario:
        "You want to predict wellbeing_score. Age and condition are established covariates, and you have one saved text representation. Some participants contributed two responses.",
      steps: [
        "Choose Does text add to what I have?. Select wellbeing_score as the outcome and age and condition as covariates, then use the preset Does text add to the covariates? It creates two feature sets, Covariates and Covariates + text, and compares the second with the first.",
        "Because participants repeat, choose grouped validation and participant_id as the unit/group column. Otherwise one participant's language could appear in both training and evaluation data. Permutation tests then move whole participants: each participant's outcomes travel together.",
        "Choose All-data cross-validation when you need held-out predictions for every eligible observation and have no untouched test cohort. Choose Development + protected test only when that test boundary can remain protected during decisions.",
        "Leave tuning on (the default). Imputation, encoding, scaling, and tuning stay inside each training partition.",
        "Check the Statistical tests panel: it lists what this design can test and why anything is unavailable. Run the experiment and first inspect eligible N, baselines, folds, and predictions before reading the tests.",
        "Treat incremental evidence as evidence about this declared comparison—not as causality or proof that the language features measure a construct.",
      ],
      result:
        "The saved experiment should let another reviewer reconstruct who was evaluated, which folds were used, what was tuned, and whether embeddings improved held-out prediction beyond covariates.",
    },
    sections: [
      {
        title: "Two designs",
        terms: [
          {
            term: "Predict an outcome",
            definition:
              "One set of predictors (variables, a saved text representation, or both) predicts up to six outcomes. Each outcome is tested against chance, with a multiple-test correction across outcomes.",
          },
          {
            term: "Does text add to what I have?",
            definition:
              "One outcome, two to four feature sets evaluated on the same rows and folds. Each set can include the shared covariates and/or one text representation. You name a reference and a comparison set in advance; that pair receives the formal test, and other pairs are descriptive.",
          },
        ],
      },
      {
        title: "Two evaluation boundaries",
        terms: [
          {
            term: "All-data cross-validation",
            definition:
              "Every eligible observation receives held-out predictions. It estimates cross-validated generalization but leaves no final untouched test set.",
          },
          {
            term: "Development + protected test",
            definition:
              "Reserves stable test membership before outcome exclusions. Preprocessing, selection, and tuning use development observations only; the protected test is evaluated deliberately.",
          },
        ],
        note: {
          label: "Repeated observations",
          body: "Use grouped validation when observations share a participant or other unit. With all-data cross-validation, permutation tests move whole participants: each participant's outcomes travel together, as a block, to another participant with the same number of rows. Tests that treat rows as independent (test-set permutation, bootstrap intervals, paired comparisons) are unavailable for grouped data.",
          tone: "warning",
        },
        visual: "validation-boundary",
      },
      {
        title: "What the learning pipeline does in each fold",
        steps: [
          "Construct the eligible cohort for the outcome and predictor set, preserving declared participant or grouping boundaries.",
          "Create an outer training/evaluation split. The evaluation rows remain unavailable to every learned training operation.",
          "Within outer training, fit missing-value handling, categorical encoding, scaling, feature selection, and PCA as applicable.",
          "When tuning is enabled, use inner cross-validation inside outer training to select estimator and preprocessing settings (Cawley & Talbot, 2010).",
          "Refit the selected pipeline on the complete outer-training partition, predict the held-out rows once, and retain identities, predictions, settings, and scores.",
          "Rotate the outer fold for all-data CV. Repeats create new partitions and describe split sensitivity, but their scores remain statistically dependent.",
        ],
        note: {
          label: "Information leakage",
          body: "If evaluation rows influence imputation, scaling, PCA, feature selection, tuning, or the choice of a reported model, held-out performance can be optimistically biased (Kapoor & Narayanan, 2023).",
          tone: "warning",
        },
      },
      {
        title: "Choose the metric before reading the result",
        paragraphs: [
          "For regression, MAE expresses average error in the outcome's units, while RMSE emphasizes larger errors and out-of-sample R² compares squared error with a reference. A negative held-out R² is possible. For classification, accuracy can conceal class imbalance; balanced accuracy, precision, recall, F1, ROC AUC, average precision, log loss, and calibration answer different questions.",
        ],
        note: {
          label: "Primary metric",
          body: "Choose the main metric before looking for the most favorable result. Secondary metrics can add context, but should not silently replace the declared one.",
        },
      },
      {
        title: "Training and evidence",
        bullets: [
          "Imputation, categorical encoding, scaling, and supported feature transformations are fitted inside training boundaries.",
          "Tuning is on by default and nested within each outer-training partition. The penalty is searched over a wide grid (17 values on a log scale) because text embeddings often have about as many features as there are participants; untuned or narrowly tuned linear models can then badly overfit and report a large negative R² even when real signal exists.",
          "Dummy baselines match regression or classification tasks.",
          "Permutation tests refit the whole pipeline, tuning included, on every shuffled outcome. To keep this affordable the test statistic is the score of the first cross-validation repeat (computed identically for real and shuffled outcomes); the reported estimate still averages all repeats.",
          "A permutation test is only valid if rows (or whole groups) are exchangeable; the Statistical tests panel states the assumption it relies on.",
          "Repeat-to-repeat CV variation is descriptive partition variation, not a confidence interval.",
        ],
      },
      {
        title: "Which tests each design supports",
        bullets: [
          "All-data cross-validation, any design: does each outcome or feature set predict better than chance? Permutation test (Ojala & Garriga, 2010).",
          "All-data cross-validation, compare design: does the comparison set beat the reference? Corrected repeated cross-validation t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004); ungrouped K-fold designs only.",
          "All-data cross-validation, compare design with grouped data: does the comparison set add to the reference? Freedman–Lane permutation test, moving the reference model's residuals between whole participants (Freedman & Lane, 1983). It needs a continuous outcome and a comparison set that contains everything in the reference.",
          "All-data cross-validation: no confidence interval for the performance estimate exists (Bates, Hastie, & Tibshirani, 2024); repeat-to-repeat spread is descriptive only.",
          "Protected test set, any design: test-set permutation test and a bootstrap interval for test performance, with the model held fixed.",
          "Protected test set, compare design: paired t-test on squared errors (regression) or exact McNemar test (classification) for the two named sets.",
          "Corrections (Holm by default) apply within each question: across outcomes for the chance tests, and across comparisons for the comparison tests.",
        ],
        note: {
          label: "Small test sets",
          body: "A protected test set of a few dozen rows gives a noisy estimate: in NLPsych's own checks, one 48-row test set gave R² near 0 while cross-validation on the same data gave 0.35. Read the bootstrap interval, not just the point estimate.",
          tone: "warning",
        },
      },
      {
        title: "Read statistical evidence at the level it tests",
        paragraphs: [
          "A performance estimate, a null-hypothesis test, and an uncertainty interval are not three versions of the same result. Held-out performance estimates prediction under the declared validation design. A permutation test asks whether that statistic is unusual under a particular null and exchangeability scheme. An interval describes uncertainty only for the quantity and resampling procedure it actually targets.",
          "For a predictive-signal permutation test, the complete eligible evaluation and tuning procedure must be repeated after each permissible outcome rearrangement. Restricted shuffling is required when observations are exchangeable only within groups or blocks (Ojala & Garriga, 2010; Winkler et al., 2014). Evidence that an embeddings model predicts above its null is not automatically evidence that it improves on a covariate model; incremental claims require the matched predictor-block comparison that targets that difference.",
        ],
        visual: "predictive-inference",
        bullets: [
          "Repeated cross-validation changes partitions; it does not create independent datasets.",
          "A Monte Carlo permutation p value uses the +1 correction and is never reported as zero.",
          "Intervals based on already generated out-of-fold predictions are conditional on those predictions and omit training and selection uncertainty.",
          "Testing many outcomes, metrics, predictor sets, or saved runs creates a broader multiplicity problem than the rows visible in one result.",
        ],
        note: {
          label: "Interval boundary",
          body: "Ordinary cross-validation errors are dependent because training sets overlap. Resampling already-generated out-of-fold predictions is therefore conditional and is not a generally calibrated confidence interval for the entire learning procedure (Bengio & Grandvalet, 2004; Bates, Hastie, & Tibshirani, 2024).",
          tone: "warning",
        },
      },
      {
        title: "What is saved",
        advanced: true,
        paragraphs: [
          "Experiments retain outcome and predictor definitions, eligible identities, fold assignments, preprocessing and tuning history, fold-level scores, predictions, baselines, requested statistical evidence, figures, diagnostics, and provenance needed for later inspection.",
        ],
      },
    ],
    references: [
      { label: "Modeling methods and validation", note: "modeling" },
      {
        label: "Poldrack, Huckins, & Varoquaux (2020): evidence for prediction",
        href: "https://doi.org/10.1001/jamapsychiatry.2019.3671",
      },
      {
        label: "Pargent, Schoedel, & Stachl (2023): ML for psychologists",
        href: "https://doi.org/10.1177/25152459231162559",
      },
      {
        label: "Cawley & Talbot (2010): tuning and selection bias",
        href: "https://www.jmlr.org/papers/v11/cawley10a.html",
      },
      {
        label: "Kapoor & Narayanan (2023): information leakage",
        href: "https://doi.org/10.1016/j.patter.2023.100804",
      },
      {
        label: "Ojala & Garriga (2010): predictive permutation tests",
        href: "https://www.jmlr.org/papers/v11/ojala10a.html",
      },
      {
        label: "Winkler et al. (2014): restricted exchangeability",
        href: "https://doi.org/10.1016/j.neuroimage.2014.01.060",
      },
      {
        label: "Bengio & Grandvalet (2004): CV variance",
        href: "https://www.jmlr.org/papers/v5/grandvalet04a.html",
      },
      {
        label: "Nadeau & Bengio (2003): corrected resampled t-test",
        href: "https://doi.org/10.1023/A:1024068626366",
      },
      {
        label: "Bouckaert & Frank (2004): repeated cross-validation tests",
        href: "https://doi.org/10.1007/978-3-540-24775-3_3",
      },
      {
        label: "Freedman & Lane (1983): residual permutation",
        href: "https://doi.org/10.1080/07350015.1983.10509354",
      },
      {
        label: "Bates, Hastie, & Tibshirani (2024): what CV estimates",
        href: "https://doi.org/10.1080/01621459.2023.2197686",
      },
      {
        label: "Hawinkel, Waegeman, & Maere (2024): out-of-sample R²",
        href: "https://doi.org/10.1080/00031305.2023.2216252",
      },
      {
        label: "Phipson & Smyth (2010): permutation p values",
        href: "https://doi.org/10.2202/1544-6115.1585",
      },
      {
        label: "Benjamini & Hochberg (1995): false discovery rate",
        href: "https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
      },
    ],
  },
  {
    id: "figures",
    label: "Make a figure",
    group: "Communicate",
    title: "Refine source-linked scientific figures",
    summary:
      "Figure Studio gathers every figure in the project, restyles them for a paper or slides, and combines them into panels, without changing the analysis behind them.",
    keywords: [
      "figure",
      "plotly",
      "multipanel",
      "export",
      "svg",
      "png",
      "html",
      "revision",
      "gallery",
    ],
    minutes: "8 minute guide",
    tutorial: {
      title: "Turn a result plot into a report-ready figure",
      scenario:
        "A saved predictive experiment has one observed-versus-predicted plot per outcome. You want a two-panel figure with clearer labels and consistent typography.",
      steps: [
        "Open the saved experiment and click Open in Figure Studio under its observed-versus-predicted plot, or find the plot in Figure Studio under From your results: each result adds its key charts there automatically.",
        "Change the title and axis labels, pick a size (Journal, 1 column; Journal, 2 columns; Slide 16:9) and a style, and adjust colours or notes. The preview shows exactly what will be exported.",
        "Click Save as my version. The experiment remains unchanged, and older versions stay available to reports that use them.",
        "Choose New multipanel figure, click the two figures to place them, choose a layout and panel letters, and check spacing at the intended size.",
        "Download the format you need: PNG, SVG, interactive HTML, Plotly JSON, or a Python script that redraws a saved version. Keep the JSON or the script when exact reproducibility matters.",
      ],
      result:
        "You have a presentation-only revision with traceable scientific sources. No model was refitted and no result value changed.",
    },
    sections: [
      {
        title: "Single figures and multipanel compositions",
        bullets: [
          "Every result's key charts appear in Figure Studio automatically, read live from the result; nothing is copied until you save a version. Any other chart is one click away with Open in Figure Studio.",
          "Edit titles, labels, typography, dimensions, template, legend, and compatible presentation settings.",
          "Compose multiple source figures into a panel layout without copying their scientific result tables.",
          "Save a new version rather than changing the old one; reports keep the version they use until you deliberately update them.",
        ],
      },
      {
        title: "Reproducible exports",
        paragraphs: [
          "Available exports include Plotly JSON, interactive HTML, a source-pinned Python reconstruction, and browser-rendered SVG or PNG. The Python script is available for saved versions only. Exact availability depends on figure type and browser/runtime support; unavailable formats are shown as unavailable rather than approximated.",
        ],
        note: {
          label: "Presentation boundary",
          body: "Changing appearance does not recompute a model, topic solution, score, or statistical result.",
        },
      },
    ],
  },
  {
    id: "reports",
    label: "Build a report",
    group: "Communicate",
    title: "Compose reports from saved scientific objects",
    summary:
      "Reports writes a paper draft from your saved results by fixed rules, with a supplement holding every result's full record and the disclosures to read before sharing.",
    keywords: [
      "report",
      "reproducibility",
      "html",
      "markdown",
      "manifest",
      "pin",
      "revision",
      "export",
      "paper draft",
      "supplement",
    ],
    minutes: "10 minute guide",
    tutorial: {
      title: "Draft the results of a study",
      scenario:
        "Your project contains a reviewed representation, a topic solution, a questionnaire score, a predictive experiment, and a revised multipanel figure.",
      steps: [
        "Open Reports, name the report, and under Select saved analyses and figures choose only the results it needs. More results do not automatically make a clearer report.",
        "Click Generate and save report. The paper draft (Summary, Results, Robustness, Methods) is written from each result's saved reading by fixed rules; no language model is involved. Read each statement against its result page.",
        "Use Edit this paragraph where your wording should replace the generated text; Restore generated text undoes it. If the result behind an edited paragraph changes later, NLPsych shows what it would now write.",
        "In the supplement, add or remove results and authored notes, and keep the intended figure version; when a newer one exists, you choose whether to use it. Add your interpretation in the researcher note, where it stays distinct from generated text.",
        "Click Save as new report revision to keep this version alongside earlier ones.",
        "Before exporting, read Before you share about source data and participant-level information in result artifacts.",
      ],
      result:
        "The report is a reproducible composition of named saved objects—not a screenshot of the current screen and not an automatically validated scientific conclusion.",
    },
    sections: [
      {
        title: "Paper draft and supplement",
        terms: [
          {
            term: "Paper draft",
            definition:
              "Summary, results, robustness and methods, composed by fixed templates from the plain-language reading that leads each result page. Prediction runs that ask the same question under different validation are grouped: the first selected run is the main result, the others robustness checks. What a result means is left to you.",
          },
          {
            term: "Supplement",
            definition:
              "Every selected result's full record as blocks, each pinned to the saved version it came from, with methods, tables, diagnostics and provenance.",
          },
        ],
      },
      {
        title: "Build a report",
        steps: [
          "Choose the saved analyses and figures to include.",
          "Generate the report: a paper draft written from the saved results, and a supplement with each result's full record.",
          "Edit paragraphs in place, add or remove supplement blocks, and add clearly separated researcher-authored notes.",
          "Save a new report revision rather than changing the prior record.",
        ],
      },
      {
        title: "Pinned evidence",
        paragraphs: [
          "A report records the exact source object and figure revision used. When a newer figure exists, the report remains pinned and offers an explicit update; missing sources are disclosed and never silently replaced.",
        ],
      },
      {
        title: "Disclosure and replay",
        bullets: [
          "Exports: the paper draft as Markdown or HTML (print to PDF), the supplement as HTML or Markdown, or the reproducibility package (.nlpsych, which includes the data).",
          "Exports identify whether source data are included and whether result artifacts contain row-level information.",
          "The manifest records project, analysis, dependency, environment, and replay information supported by the current result type.",
          "Downloaded model revisions and runtime libraries can affect reproducibility; inspect the manifest and reported limitations.",
        ],
      },
    ],
    references: [
      { label: "Reporting and reproducibility", note: "reporting" },
      {
        label: "REFORMS reporting recommendations",
        href: "https://doi.org/10.1126/sciadv.adk3452",
      },
    ],
  },
  {
    id: "interpretation",
    label: "Interpret results safely",
    group: "Reference",
    title: "What the evidence does—and does not—support",
    summary:
      "NLPsych exposes diagnostics and provenance, but software cannot decide construct validity, causal interpretation, exchangeability, or the appropriateness of a research design.",
    keywords: ["limitations", "causal", "validity", "ethics", "bias", "inference", "exploratory"],
    minutes: "10 minute guide",
    tutorial: {
      title: "Before writing the Results section",
      scenario:
        "You found visible groups on a map, interpretable topics, alpha above .80, and above-baseline cross-validated prediction. It is tempting to combine these into one strong story.",
      steps: [
        "Write one sentence stating exactly what each analysis measured. Do not use the topic model as validation of the questionnaire or the reliability coefficient as validation of the topics.",
        "List which choices were made before results were viewed and which were chosen after exploration.",
        "Check alternative representations, projections, topic configurations, scoring rules, and validation schemes that were scientifically plausible.",
        "Describe held-out predictive performance as prediction. Do not replace “predicted” with “caused,” “explained,” or “diagnosed.”",
        "State sample, language, model, missingness, dependence, and privacy limitations that affect transportability.",
      ],
      result:
        "A cautious account may be less dramatic, but it tells readers which observations are robust, which are exploratory, and which claims the design cannot support.",
    },
    sections: [
      {
        title: "Representations are measurements with assumptions",
        paragraphs: [
          "Embeddings compress patterns learned from a model's training data. Semantic proximity is not logical truth, causal structure, clinical equivalence, or proof that a construct has been measured. Language, domain, demographics, text length, and model training data can all affect the geometry.",
        ],
      },
      {
        title: "Exploration and confirmation",
        bullets: [
          "A PCA map is a projection, not the high-dimensional space itself.",
          "Topic models organize co-occurrence and geometry; researcher interpretation remains necessary.",
          "Selecting a model, topic solution, outcome, or metric after inspecting results changes the evidential status of later claims.",
          "Predictive association is not causal effect, and above-baseline performance is not automatically practically meaningful.",
          "Reliability is not validity, and factorability diagnostics do not select the correct substantive model.",
        ],
      },
      {
        title: "Privacy and responsibility",
        paragraphs: [
          "Free text can contain direct identifiers and sensitive information even when ordinary ID columns have been removed. Review consent, governance, data minimization, model licenses, representation bias, and disclosure risks before analysis or sharing.",
        ],
        note: {
          label: "Alpha software",
          body: "Verify important findings independently, retain source data and environment records, and inspect saved diagnostics before using results in consequential decisions.",
          tone: "warning",
        },
      },
    ],
    references: [
      { label: "Concepts", note: "concepts" },
      { label: "Methods reference", note: "README" },
      {
        label: "Poldrack, Huckins, & Varoquaux (2020): prediction evidence",
        href: "https://doi.org/10.1001/jamapsychiatry.2019.3671",
      },
    ],
  },
  {
    id: "install",
    label: "Install the local app",
    group: "Reference",
    title: "Run NLPsych on your computer",
    summary:
      "NLPsych runs as a small Python server on your own computer and opens in your browser. It is installed from a copy of the repository.",
    keywords: ["install", "launch", "command", "fastapi", "react", "python", "package"],
    minutes: "5 minute reference",
    tutorial: {
      title: "Choose local or prepared demo",
      scenario: "You want to explore NLPsych now, and later analyze confidential research data.",
      steps: [
        "Use the prepared public demo to inspect synthetic saved outputs and interface behavior. It requires no Python and cannot access your files.",
        "For your own data, create a dedicated Python environment and install the web dependencies from a verified repository checkout.",
        "Launch nlpsych-web on 127.0.0.1. The browser interface talks only to the local Python process unless a method explicitly requires and you approve a model download.",
        "Keep the terminal open while working. Stop the server when the session is finished, and store exported .nlpsych projects according to your data-governance requirements. To pick up where you left off, start with nlpsych-web --open followed by a saved .nlpsych file.",
      ],
      result:
        "The badge in the header should read Local before you open files or run analyses. The Read-only demo cannot open files or compute anything.",
    },
    sections: [
      {
        title: "Source installation",
        code: `git clone https://github.com/shwnmnl/nlpsych.git\ncd nlpsych\npython -m venv .venv\nsource .venv/bin/activate\npython -m pip install -e .\ncd frontend && npm ci && npm run build:local && cd ..\nnlpsych-web`,
        note: {
          label: "Windows",
          body: "Activate with .venv\\Scripts\\activate. Use a dedicated environment because the scientific dependency set is substantial.",
        },
      },
      {
        title: "Prepared public build",
        code: `cd frontend\nnpm ci\nnpm run build:public`,
        paragraphs: [
          "The generated public artifact contains the landing site and a nested read-only demo. It uses relative paths suitable for GitHub Pages and performs no scientific computation in the browser.",
        ],
      },
    ],
    references: [
      { label: "Development setup, tests and builds", note: "development" },
      { label: "Architecture", note: "architecture" },
    ],
  },
];

export const documentationGroups = ["Begin", "Analyze", "Communicate", "Reference"] as const;
export const documentationSequence = [
  "start",
  "foundations",
  "data",
  "language",
  "structure",
  "measures",
  "modeling",
  "figures",
  "reports",
  "projects",
  "interpretation",
  "install",
] as const;

export function documentationSearchText(page: DocumentationPage) {
  return [
    page.label,
    page.title,
    page.summary,
    ...page.keywords,
    ...page.sections.flatMap((section) => [
      section.title,
      ...(section.paragraphs ?? []),
      ...(section.steps ?? []),
      ...(section.bullets ?? []),
      ...(section.terms ?? []).flatMap((term) => [term.term, term.definition]),
      section.note?.label ?? "",
      section.note?.body ?? "",
    ]),
  ]
    .join(" ")
    .toLowerCase();
}
