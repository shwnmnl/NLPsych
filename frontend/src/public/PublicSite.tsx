import { useEffect, useMemo, useState } from "react";
import logoUrl from "../assets/NLPsych_logo.png";
import { DocumentationHub } from "../documentation/DocumentationHub";
import "../styles/tokens.css";
import "./public-site.css";

type Page = "overview" | "demo" | "documentation" | "install";
type DemoView = "data" | "language" | "structure" | "modeling" | "figures";

const observations = [
  ["I felt more organized after setting aside time to plan the week.", "Daily life", "A"],
  ["Talking with a friend helped me see things differently.", "Relationships", "B"],
  ["I keep thinking about whether I will meet my goals next month.", "Future plans", "A"],
  ["The morning walk gave my day a better rhythm.", "Daily life", "B"],
  ["It was difficult to ask for help when I needed it.", "Relationships", "A"],
  ["I am excited but uncertain about making a change.", "Future plans", "B"],
  ["Cooking dinner felt like the only predictable part of the day.", "Daily life", "A"],
  ["My family has been a reliable source of support.", "Relationships", "B"],
  ["I find myself rehearsing decisions before making them.", "Future plans", "A"],
  ["A regular routine has helped me stay focused.", "Daily life", "B"],
  ["I wondered if my friend was upset with me.", "Relationships", "A"],
  ["Next year feels like an open question rather than a plan.", "Future plans", "B"],
] as const;

const colors = ["#7771d6", "#3ea9aa", "#e5a768"];
const topicNames = ["Daily life", "Relationships", "Future plans"];

function points(count = 66) {
  let seed = 39;
  const random = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  return Array.from({ length: count }, (_, index) => {
    const topic = index % 3;
    const x = Math.max(26, Math.min(475, [115, 250, 345][topic] + (random() - 0.5) * 135));
    const y = Math.max(20, Math.min(226, [130, 92, 151][topic] + (random() - 0.5) * 114));
    return { x, y, topic, observation: index % observations.length };
  });
}

function SemanticMap({
  interactive = false,
  onSelect,
}: {
  interactive?: boolean;
  onSelect?: (index: number) => void;
}) {
  const plotted = useMemo(() => points(), []);
  return (
    <svg
      className="public-map"
      viewBox="0 0 500 248"
      role="img"
      aria-label="Illustrative two-dimensional scatter of synthetic text responses"
    >
      <line x1="20" y1="226" x2="480" y2="226" />
      <line x1="20" y1="18" x2="20" y2="226" />
      {plotted.map((point, index) => (
        <circle
          key={index}
          cx={point.x}
          cy={point.y}
          r={index % 9 === 0 ? 5.4 : 3.7}
          fill={colors[point.topic]}
          opacity=".72"
          tabIndex={interactive ? 0 : undefined}
          role={interactive ? "button" : undefined}
          onClick={() => interactive && onSelect?.(point.observation)}
          onKeyDown={(event) => {
            if (interactive && (event.key === "Enter" || event.key === " "))
              onSelect?.(point.observation);
          }}
        />
      ))}
    </svg>
  );
}

function ModelPlot() {
  const plotted = useMemo(() => {
    let seed = 131;
    const random = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    return Array.from({ length: 34 }, () => {
      const x = 35 + random() * 300;
      return { x, y: Math.max(20, Math.min(180, 170 - (x - 35) * 0.32 + (random() - 0.5) * 105)) };
    });
  }, []);
  return (
    <svg
      className="public-model-plot"
      viewBox="0 0 370 200"
      role="img"
      aria-label="Illustrative observed versus predicted scatter plot"
    >
      <line x1="31" y1="178" x2="355" y2="178" />
      <line x1="31" y1="15" x2="31" y2="178" />
      <path d="M31 164 L355 36" />
      {plotted.map((point, index) => (
        <circle key={index} cx={point.x} cy={point.y} r="4.2" />
      ))}
      <text x="270" y="196">
        Observed
      </text>
      <text x="8" y="28">
        Predicted
      </text>
    </svg>
  );
}

function DemoWorkbench() {
  const [view, setView] = useState<DemoView>("data");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(0);
  const [topic, setTopic] = useState(0);
  const visible = observations
    .map((row, index) => ({ row, index }))
    .filter(({ row }) => row.join(" ").toLowerCase().includes(query.toLowerCase()));
  return (
    <div className="public-workbench">
      <aside className="workbench-nav">
        <span>Sample project</span>
        {(["data", "language", "structure", "modeling", "figures"] as DemoView[]).map((item) => (
          <button
            key={item}
            className={view === item ? "active" : ""}
            onClick={() => setView(item)}
          >
            {
              {
                data: "▤  Working Data",
                language: "✧  Language",
                structure: "◈  Structure",
                modeling: "▥  Modeling",
                figures: "▦  Figures",
              }[item]
            }
          </button>
        ))}
        <span className="state-label">Project state</span>
        <small>Illustrative prepared content</small>
      </aside>
      <section className="workbench-body">
        <header>
          <div>
            <small>Public preview</small>
            <h2>
              {
                {
                  data: "Working Data",
                  language: "Language",
                  structure: "Topic exploration",
                  modeling: "Modeling",
                  figures: "Scientific figures",
                }[view]
              }
            </h2>
          </div>
          <span className="public-chip">Synthetic · illustrative</span>
        </header>
        {view === "data" && (
          <>
            <p>Browse a small set of synthetic open responses. Search and select an observation.</p>
            <div className="demo-search">
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search responses or topics"
                aria-label="Search illustrative responses"
              />
              <span>
                {visible.length} of {observations.length}
              </span>
            </div>
            <div className="demo-panels">
              <div className="demo-panel">
                <h3>Dataset table</h3>
                <div className="public-table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Response</th>
                        <th>Topic</th>
                        <th>Group</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visible.map(({ row, index }) => (
                        <tr
                          key={index}
                          className={selected === index ? "selected" : ""}
                          onClick={() => setSelected(index)}
                        >
                          <td>{String(index + 1).padStart(3, "0")}</td>
                          <td>{row[0]}</td>
                          <td>{row[1]}</td>
                          <td>{row[2]}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <div className="demo-panel muted-panel">
                <h3>Selected observation</h3>
                <blockquote>“{observations[selected][0]}”</blockquote>
                <dl>
                  <div>
                    <dt>Topic</dt>
                    <dd>{observations[selected][1]}</dd>
                  </div>
                  <div>
                    <dt>Group</dt>
                    <dd>{observations[selected][2]}</dd>
                  </div>
                </dl>
              </div>
            </div>
          </>
        )}
        {view === "language" && (
          <div className="demo-panels">
            <div className="demo-panel">
              <h3>Illustrative semantic map</h3>
              <div className="map-frame">
                <SemanticMap interactive onSelect={setSelected} />
              </div>
              <small>Click a point to inspect its synthetic response.</small>
            </div>
            <div className="demo-panel muted-panel">
              <h3>Selected response</h3>
              <p>{observations[selected][0]}</p>
              <div className="demo-legend">
                {topicNames.map((name, index) => (
                  <span key={name}>
                    <i style={{ background: colors[index] }} />
                    {name}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
        {view === "structure" && (
          <div className="demo-panels">
            <div className="demo-panel">
              <h3>Illustrative topic sizes</h3>
              {[
                ["Daily life", 43],
                ["Relationships", 32],
                ["Future plans", 25],
              ].map(([name, value]) => (
                <div className="topic-bar" key={name}>
                  <span>
                    <strong>{name}</strong>
                    <small>{value}%</small>
                  </span>
                  <i>
                    <b style={{ width: `${Number(value) * 2}%` }} />
                  </i>
                </div>
              ))}
            </div>
            <div className="demo-panel muted-panel">
              <h3>Inspect topic</h3>
              <div className="topic-buttons">
                {topicNames.map((name, index) => (
                  <button
                    className={topic === index ? "active" : ""}
                    onClick={() => setTopic(index)}
                    key={name}
                  >
                    {name}
                  </button>
                ))}
              </div>
              <p>
                {
                  [
                    "Routine · morning · time · plans",
                    "Friend · family · support · conversations",
                    "Goals · change · decisions · future",
                  ][topic]
                }
              </p>
            </div>
          </div>
        )}
        {view === "modeling" && (
          <>
            <div className="demo-stats">
              <span>
                <strong>0.21</strong>
                <small>Illustrative R²</small>
              </span>
              <span>
                <strong>0.74</strong>
                <small>Illustrative MAE</small>
              </span>
              <span>
                <strong>5</strong>
                <small>Example CV folds</small>
              </span>
            </div>
            <div className="demo-panels">
              <div className="demo-panel">
                <h3>Observed versus predicted</h3>
                <ModelPlot />
              </div>
              <div className="demo-panel muted-panel">
                <h3>Interpretation matters</h3>
                <p>
                  These values are not scientific findings. Real results retain their evaluation
                  design, baselines, uncertainty, and provenance.
                </p>
              </div>
            </div>
          </>
        )}
        {view === "figures" && (
          <div className="demo-panels">
            <div className="demo-panel">
              <h3>Figure 01 · Representation</h3>
              <div className="map-frame">
                <SemanticMap />
              </div>
            </div>
            <div className="demo-panel">
              <h3>Figure 02 · Model summary</h3>
              <ModelPlot />
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function PublicSite() {
  const fromHash = (): Page => {
    const value = location.hash.slice(1);
    return (["overview", "demo", "documentation", "install"] as Page[]).includes(value as Page)
      ? (value as Page)
      : "overview";
  };
  const [page, setPage] = useState<Page>(fromHash);
  useEffect(() => {
    document.documentElement.dataset.theme = "light";
    document.documentElement.style.colorScheme = "light";
    document.title = "NLPsych · Scientific language research";
    const changed = () => setPage(fromHash());
    addEventListener("hashchange", changed);
    return () => removeEventListener("hashchange", changed);
  }, []);
  function navigate(next: Page) {
    location.hash = next;
    setPage(next);
    scrollTo({ top: 0, behavior: "smooth" });
  }
  return (
    <div className="public-site">
      <header className="public-nav public-container">
        <button className="public-brand" onClick={() => navigate("overview")}>
          <img src={logoUrl} alt="" />
          <span>NLPsych</span>
        </button>
        <nav aria-label="Public site navigation">
          <button
            className={page === "overview" ? "active" : ""}
            onClick={() => navigate("overview")}
          >
            Overview
          </button>
          <button className={page === "demo" ? "active" : ""} onClick={() => navigate("demo")}>
            Demo
          </button>
          <button
            className={page === "documentation" ? "active" : ""}
            onClick={() => navigate("documentation")}
          >
            Documentation
          </button>
          <button
            className={page === "install" ? "active" : ""}
            onClick={() => navigate("install")}
          >
            Install
          </button>
          <a className="public-nav-cta" href="./demo/">
            Prepared demo ↗
          </a>
        </nav>
      </header>
      <main className="public-container">
        {page === "overview" && (
          <>
            <section className="public-hero">
              <div>
                <p className="public-eyebrow">A scientific workspace for language research</p>
                <h1>
                  Explore language.
                  <br />
                  Understand patterns.
                </h1>
                <p className="hero-lead">
                  NLPsych brings natural language analysis, psychological measures, and predictive
                  modeling together in one local research workspace.
                </p>
                <div className="public-actions">
                  <button className="public-button primary" onClick={() => navigate("demo")}>
                    Explore the demo ↗
                  </button>
                  <button className="public-button" onClick={() => navigate("install")}>
                    Install locally
                  </button>
                </div>
                <small>
                  Explore prepared results in your browser. Use the full local application for your
                  own data.
                </small>
              </div>
              <div className="hero-preview">
                <header>
                  <strong>Language · Semantic exploration</strong>
                  <span>Illustrative preview</span>
                </header>
                <div className="preview-grid">
                  <aside>
                    {[
                      "Working Data",
                      "Language",
                      "Structure",
                      "Measures",
                      "Modeling",
                      "Figures",
                    ].map((item) => (
                      <span className={item === "Language" ? "active" : ""} key={item}>
                        {item}
                      </span>
                    ))}
                  </aside>
                  <div>
                    <small>Sample project / Representations / Overview</small>
                    <h3>Response space</h3>
                    <div className="map-frame">
                      <SemanticMap />
                    </div>
                    <div className="demo-legend">
                      {topicNames.map((name, index) => (
                        <span key={name}>
                          <i style={{ background: colors[index] }} />
                          {name}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </section>
            <section className="public-section">
              <div className="section-copy">
                <p className="public-eyebrow">From observations to interpretation</p>
                <h2>One workspace, connected analyses</h2>
                <p>
                  Browse text responses, build representations, investigate structure, and examine
                  relationships with psychological variables.
                </p>
              </div>
              <div className="public-features">
                <article>
                  <span>▤</span>
                  <h3>Inspect your data</h3>
                  <p>
                    Review variables, browse observations, and understand the dataset before
                    modeling.
                  </p>
                </article>
                <article>
                  <span>✧</span>
                  <h3>Explore language</h3>
                  <p>
                    Navigate embedding spaces, inspect topics, and compare saved language
                    representations.
                  </p>
                </article>
                <article>
                  <span>▥</span>
                  <h3>Evaluate and communicate</h3>
                  <p>
                    Connect language features to measures, evaluate predictive models, and prepare
                    reproducible outputs.
                  </p>
                </article>
              </div>
            </section>
            <section className="public-strip">
              <div>
                <h3>Curious what the analyses look like?</h3>
                <p>
                  The public demo uses synthetic prepared results. No installation or personal data
                  required.
                </p>
              </div>
              <button className="public-button primary" onClick={() => navigate("demo")}>
                Open interactive preview ↗
              </button>
            </section>
          </>
        )}
        {page === "demo" && (
          <>
            <section className="public-intro">
              <p className="public-eyebrow">Explore before installing</p>
              <h1>Interactive public demo</h1>
              <p>
                A guided look at the NLPsych research interface using conspicuously synthetic
                illustrative content and prepared results.
              </p>
            </section>
            <div className="public-note">
              <strong>Illustrative preview:</strong> the responses, coordinates, topics, and model
              values below are interface examples—not scientific analyses or findings.
            </div>
            <DemoWorkbench />
            <section className="public-strip">
              <div>
                <h3>Inspect the real static workspace</h3>
                <p>
                  The prepared demo reuses NLPsych’s existing React viewers and Python-generated
                  fixture. It performs no browser-side scientific computation.
                </p>
              </div>
              <a className="public-button primary" href="./demo/">
                Open prepared workspace ↗
              </a>
            </section>
          </>
        )}
        {page === "documentation" && (
          <div className="public-documentation">
            <DocumentationHub />
          </div>
        )}
        {page === "install" && (
          <>
            <section className="public-intro">
              <p className="public-eyebrow">Private, local analysis</p>
              <h1>Run NLPsych locally</h1>
              <p>
                Use the complete research workspace with your own datasets, local models, analyses,
                and portable projects.
              </p>
            </section>
            <div className="install-grid">
              <article>
                <p className="public-eyebrow">Source installation</p>
                <h2>Local React workspace</h2>
                <p>
                  NLPsych is currently alpha software. For review builds, install from a verified
                  repository checkout into a dedicated environment.
                </p>
                <pre>
                  <code>{`git clone https://github.com/shwnmnl/nlpsych.git\ncd nlpsych\npython -m venv .venv\nsource .venv/bin/activate\npython -m pip install -e ".[web]"\nnlpsych-web --host 127.0.0.1 --port 8768`}</code>
                </pre>
                <small>
                  Windows activation uses <code>.venv\Scripts\activate</code>. Scientific model
                  caches remain local and are never downloaded silently by the React workflow.
                </small>
              </article>
              <article>
                <p className="public-eyebrow">Browser demonstration</p>
                <h2>No Python required</h2>
                <p>
                  Explore a precomputed synthetic project using the existing static NLPsych
                  frontend. Uploads and scientific computation are disabled.
                </p>
                <a className="public-button primary" href="./demo/">
                  Open prepared demo ↗
                </a>
                <button className="public-button" onClick={() => navigate("documentation")}>
                  Read documentation
                </button>
              </article>
            </div>
            <div className="public-note">
              <strong>Alpha status:</strong> dependency installation is substantial, project
              archives can contain sensitive source material, and supported packaging instructions
              may change before a stable release.
            </div>
          </>
        )}
      </main>
      <footer className="public-footer public-container">
        <span>NLPsych · Natural Language Psychometrics</span>
        <span>
          <button onClick={() => navigate("overview")}>Overview</button> ·{" "}
          <button onClick={() => navigate("documentation")}>Documentation</button> ·{" "}
          <button onClick={() => navigate("demo")}>Demo</button>
        </span>
      </footer>
    </div>
  );
}

export default PublicSite;
