type VisualKind = "embedding-similarity" | "validation-boundary" | "predictive-inference";

function EmbeddingSimilarity() {
  return (
    <figure
      className="documentation-visual embedding-visual"
      aria-labelledby="embedding-visual-title"
    >
      <figcaption>
        <strong id="embedding-visual-title">From language to a model-dependent geometry</strong>
        <span>Schematic example—not computed project data</span>
      </figcaption>
      <div
        className="embedding-flow"
        aria-label="Text passes through an encoder to become a numerical vector"
      >
        <div>
          <small>Text</small>
          <strong>“My friends helped me cope.”</strong>
        </div>
        <b aria-hidden="true">→</b>
        <div>
          <small>Encoder</small>
          <strong>Language model</strong>
        </div>
        <b aria-hidden="true">→</b>
        <div>
          <small>Embedding</small>
          <code>[0.18, −0.42, …, 0.07]</code>
        </div>
      </div>
      <svg
        className="embedding-map"
        viewBox="0 0 720 270"
        role="img"
        aria-label="Illustrative embedding map with two social-support texts close together and a planning text farther away"
      >
        <defs>
          <marker
            id="similarity-arrow"
            markerWidth="8"
            markerHeight="8"
            refX="7"
            refY="4"
            orient="auto"
          >
            <path d="M0,0 L8,4 L0,8 z" />
          </marker>
        </defs>
        <line className="docs-axis" x1="70" y1="220" x2="680" y2="220" />
        <line className="docs-axis" x1="70" y1="220" x2="70" y2="32" />
        <text className="docs-axis-label" x="575" y="250">
          illustrative dimension 1
        </text>
        <text className="docs-axis-label" transform="translate(24 165) rotate(-90)">
          illustrative dimension 2
        </text>
        <line
          className="similarity-link"
          x1="215"
          y1="82"
          x2="310"
          y2="117"
          markerEnd="url(#similarity-arrow)"
        />
        <text className="similarity-label" x="218" y="55">
          higher model similarity
        </text>
        <circle className="map-point support" cx="205" cy="83" r="10" />
        <text className="map-label" x="105" y="106">
          friends helped me
        </text>
        <circle className="map-point support" cx="310" cy="117" r="10" />
        <text className="map-label" x="278" y="146">
          family supported me
        </text>
        <circle className="map-point planning" cx="545" cy="175" r="10" />
        <text className="map-label" x="486" y="202">
          planned tomorrow
        </text>
      </svg>
      <div className="visual-explanation-grid">
        <div>
          <strong>Vector</strong>
          <p>
            The full embedding may have hundreds of coordinates. Individual coordinates usually do
            not have stable human-readable meanings.
          </p>
        </div>
        <div>
          <strong>Similarity score</strong>
          <p>
            Cosine similarity compares vector direction. It is neither a probability nor “percent
            psychologically alike.”
          </p>
        </div>
        <div>
          <strong>Map distance</strong>
          <p>
            The screen shows a reduced view. Two-dimensional distance can distort relationships in
            the original embedding space.
          </p>
        </div>
      </div>
    </figure>
  );
}

function ValidationBoundary() {
  return (
    <figure
      className="documentation-visual validation-visual"
      aria-labelledby="validation-visual-title"
    >
      <figcaption>
        <strong id="validation-visual-title">
          Where learning is allowed during predictive evaluation
        </strong>
        <span>One outer fold shown</span>
      </figcaption>
      <div className="validation-row sample-strip" aria-label="Outer evaluation split">
        <span className="development">Outer training observations</span>
        <span className="heldout">Outer held-out observations</span>
      </div>
      <div className="validation-arrow" aria-hidden="true">
        ↓
      </div>
      <div className="validation-process">
        <section>
          <small>Inside outer training only</small>
          <h4>Preprocess and tune</h4>
          <p>
            Fit imputation, encoding, scaling, feature selection, PCA, and inner-CV hyperparameter
            search without seeing outer held-out outcomes.
          </p>
          <div className="inner-folds">
            <span>inner train</span>
            <span>inner validate</span>
            <span>repeat settings</span>
          </div>
        </section>
        <div className="process-arrow" aria-hidden="true">
          →
        </div>
        <section>
          <small>Chosen procedure</small>
          <h4>Refit on outer training</h4>
          <p>
            Use the selected settings to fit once on all observations allowed inside this
            outer-training partition.
          </p>
        </section>
        <div className="process-arrow" aria-hidden="true">
          →
        </div>
        <section className="heldout-card">
          <small>Evaluation only</small>
          <h4>Predict held-out rows</h4>
          <p>
            Store predictions and fold identity. These rows did not determine preprocessing,
            settings, or fitted parameters.
          </p>
        </section>
      </div>
      <div className="validation-comparison">
        <div>
          <strong>All-data CV</strong>
          <p>
            Rotate the outer held-out fold so every eligible observation receives a held-out
            prediction.
          </p>
        </div>
        <div>
          <strong>Repeats</strong>
          <p>
            Generate new valid partitions to describe sensitivity to the split. Repeats are
            dependent—not new datasets.
          </p>
        </div>
        <div>
          <strong>Protected test design</strong>
          <p>
            Make development decisions without using the reserved test cohort, then evaluate the
            locked procedure deliberately.
          </p>
        </div>
      </div>
    </figure>
  );
}

function PredictiveInference() {
  return (
    <figure
      className="documentation-visual inference-visual"
      aria-labelledby="inference-visual-title"
    >
      <figcaption>
        <strong id="inference-visual-title">
          Performance, null evidence, and uncertainty answer different questions
        </strong>
        <span>Illustrative higher-is-better metric</span>
      </figcaption>
      <svg
        viewBox="0 0 720 260"
        role="img"
        aria-label="Illustrative permutation null distribution with the observed performance marked in the upper tail"
      >
        <line className="docs-axis" x1="58" y1="218" x2="680" y2="218" />
        {[28, 54, 84, 118, 150, 176, 156, 118, 82, 52, 30, 17].map((height, index) => (
          <rect
            key={index}
            className={index >= 10 ? "null-bar tail" : "null-bar"}
            x={82 + index * 43}
            y={218 - height}
            width="31"
            height={height}
            rx="4"
          />
        ))}
        <line className="observed-line" x1="574" y1="30" x2="574" y2="222" />
        <text className="observed-label" x="585" y="49">
          observed score
        </text>
        <text className="null-label" x="250" y="28">
          scores after permissible outcome rearrangements
        </text>
        <text className="tail-label" x="563" y="239">
          as or more favorable
        </text>
      </svg>
      <div className="inference-questions">
        <div>
          <span>1</span>
          <section>
            <strong>Estimate</strong>
            <p>
              How well did the declared procedure predict held-out observations, relative to its
              baseline?
            </p>
          </section>
        </div>
        <div>
          <span>2</span>
          <section>
            <strong>Permutation evidence</strong>
            <p>
              How unusual is that statistic under this null and exchangeability scheme? Use{" "}
              <code>(b+1)/(B+1)</code>; the p value is not effect size.
            </p>
          </section>
        </div>
        <div>
          <span>3</span>
          <section>
            <strong>Uncertainty</strong>
            <p>
              What source of sampling variation does this interval procedure cover? Prediction-only
              resampling does not include training or tuning uncertainty.
            </p>
          </section>
        </div>
        <div>
          <span>4</span>
          <section>
            <strong>Multiplicity</strong>
            <p>
              How many outcomes, metrics, predictor sets, and searches belong to the inferential
              family? Correction cannot recover unrecorded selection.
            </p>
          </section>
        </div>
      </div>
    </figure>
  );
}

export function DocumentationVisual({ kind }: { kind: VisualKind }) {
  if (kind === "embedding-similarity") return <EmbeddingSimilarity />;
  if (kind === "validation-boundary") return <ValidationBoundary />;
  return <PredictiveInference />;
}
