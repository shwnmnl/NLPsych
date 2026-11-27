// Two text models compared, answer first: do they organise the same texts the same way? Then a
// plain reading guide, the responses they disagree about most, and what it means for analysis.
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { ObjectDetailResponse, RepresentationComparisonStory } from "../types/contracts";
import { StoryAnswer } from "./RepresentationViewer";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const BANDS = [
  { name: "Different", range: "0 – .3", until: 0.3 },
  { name: "Partly alike", range: ".3 – .6", until: 0.6 },
  { name: "Broadly alike", range: ".6 – .85", until: 0.85 },
  { name: "Nearly identical", range: ".85 – 1", until: 1 },
];

export function RepresentationComparisonViewer({
  detail,
  onOpenObject,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
  onAddToReport?: (id: string) => void;
}) {
  const view = detail.view;
  const story = view.story as RepresentationComparisonStory | null | undefined;
  const representations = view.related.filter((object) => object.kind === "representation");
  return (
    <section className="model-result-shell" data-viewer-type="representation_comparison">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Language · Model comparison</p>
          <h1>{detail.object.name}</h1>
          {story && (
            <p className="model-lede">The same texts, encoded by {story.names.join(" and ")}</p>
          )}
        </div>
        <div className="model-header-actions">
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add to report
            </button>
          )}
        </div>
      </header>
      <div className="model-story">
        {view.notices.map((notice) => (
          <div className="inline-note" key={notice}>
            {notice}
          </div>
        ))}
        {story && (
          <StoryAnswer
            verdict={story.verdict}
            overline={story.verdict === "ready" ? "Consistent" : "Worth a closer look"}
            headline={story.headline}
            detail={story.detail}
            facts={story.facts}
            methods={story.methods_text}
          />
        )}
        {story && (
          <div className="model-chart-grid">
            <section className="model-chart-card">
              <h3>How close is close?</h3>
              <div className="language-scale">
                <div className="language-scale-bar">
                  <span
                    style={{ left: `${Math.min(100, Math.max(0, story.agreement * 100))}%` }}
                    title={`This comparison: ${story.agreement.toFixed(2)}`}
                  />
                </div>
                <div className="language-scale-labels">
                  {BANDS.map((band) => (
                    <span
                      key={band.name}
                      className={story.band === band.name.toLowerCase() ? "on" : ""}
                    >
                      {band.name}
                      <small>{band.range}</small>
                    </span>
                  ))}
                </div>
              </div>
              <p>
                A rough reading guide for overall agreement. It describes how the models arrange the
                texts; it is not a significance test.
              </p>
            </section>
            {story.differences.length > 0 && (
              <section className="model-chart-card">
                <h3>Where they differ most</h3>
                <div className="language-differences">
                  {story.differences.map((item) => (
                    <div key={item.id}>
                      <small>
                        {item.id} · {item.shared} of {item.k} neighbours shared
                      </small>
                      <p>“{item.text}”</p>
                      <div>
                        {[item.first[0], item.second[0]].map((closest, index) => (
                          <span key={index}>
                            <strong>{story.names[index]}'s closest</strong>
                            {closest === item.text
                              ? "Another response with identical wording"
                              : closest}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
                <p>
                  Reading the responses the models disagree about is the quickest way to judge
                  whether a disagreement matters.
                </p>
              </section>
            )}
          </div>
        )}
        <section className="model-tested">
          <h2>What it means for your analysis</h2>
          <p className="model-tested-text">
            {story?.verdict === "ready"
              ? "With agreement this high, topics and predictions built on either model should tell the same story. To show it directly, run your model with each representation as a predictor set and compare them."
              : "The models arrange these texts differently, so results may depend on which one you use. Run your analysis with both and report whether the conclusions hold."}
          </p>
          <div className="language-action-row">
            {representations.map((item) => (
              <button key={item.id} className="button" onClick={() => onOpenObject(item.id)}>
                Open {item.name}
              </button>
            ))}
          </div>
        </section>
        <details className="model-record">
          <summary>Full record: both maps aligned, all metrics and settings</summary>
          <div className="model-record-body">
            {view.figure && (
              <Plot
                data={view.figure.data as never}
                layout={{ ...view.figure.layout, autosize: true } as never}
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                style={{ width: "100%", height: 420 }}
              />
            )}
            {view.sections.map((section) => (
              <section key={section.title}>
                <h3>{section.title}</h3>
                <ul>
                  {section.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </section>
            ))}
            {Object.entries(view.tables).map(([name, table]) => (
              <ScientificTable key={name} name={name} table={table} />
            ))}
            <pre className="object-json">
              {JSON.stringify(
                { settings: detail.settings, provenance: detail.provenance },
                null,
                2,
              )}
            </pre>
          </div>
        </details>
      </div>
    </section>
  );
}
