import { useEffect, useMemo, useRef, useState } from "react";
import {
  documentationGroups,
  documentationPages,
  documentationSearchText,
  documentationSequence,
  type DocumentationSection,
} from "./content";
import { DocumentationVisual } from "./DocumentationVisual";
import "./documentation.css";

export function DocumentationHub({
  dialog = false,
  onClose,
}: {
  dialog?: boolean;
  onClose?: () => void;
}) {
  const [activeId, setActiveId] = useState("start");
  const [query, setQuery] = useState("");
  const closeButton = useRef<HTMLButtonElement>(null);
  const normalized = query.trim().toLowerCase();
  const orderedPages = useMemo(
    () =>
      documentationSequence
        .map((id) => documentationPages.find((page) => page.id === id))
        .filter((page): page is (typeof documentationPages)[number] => Boolean(page)),
    [],
  );
  const visiblePages = useMemo(
    () =>
      normalized
        ? orderedPages.filter((page) => documentationSearchText(page).includes(normalized))
        : orderedPages,
    [normalized, orderedPages],
  );
  const active = orderedPages.find((page) => page.id === activeId) ?? orderedPages[0];
  const activeIndex = orderedPages.findIndex((page) => page.id === active.id);

  useEffect(() => {
    if (!dialog) return;
    const priorOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeButton.current?.focus();
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose?.();
    };
    addEventListener("keydown", escape);
    return () => {
      document.body.style.overflow = priorOverflow;
      removeEventListener("keydown", escape);
    };
  }, [dialog, onClose]);

  useEffect(() => {
    if (normalized && visiblePages.length && !visiblePages.some((page) => page.id === activeId))
      setActiveId(visiblePages[0].id);
  }, [activeId, normalized, visiblePages]);

  function choose(id: string) {
    setActiveId(id);
    const article = document.getElementById("documentation-article");
    if (typeof article?.scrollTo === "function") article.scrollTo({ top: 0, behavior: "smooth" });
    else if (article) article.scrollTop = 0;
  }

  function sectionContent(section: DocumentationSection) {
    return (
      <>
        {section.paragraphs?.map((paragraph) => (
          <p key={paragraph}>{paragraph}</p>
        ))}
        {section.visual && <DocumentationVisual kind={section.visual} />}
        {section.steps && (
          <ol>
            {section.steps.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        )}
        {section.bullets && (
          <ul>
            {section.bullets.map((bullet) => (
              <li key={bullet}>{bullet}</li>
            ))}
          </ul>
        )}
        {section.terms && (
          <dl>
            {section.terms.map((term) => (
              <div key={term.term}>
                <dt>{term.term}</dt>
                <dd>{term.definition}</dd>
              </div>
            ))}
          </dl>
        )}
        {section.code && (
          <pre>
            <code>{section.code}</code>
          </pre>
        )}
        {section.note && (
          <aside className={`documentation-note ${section.note.tone ?? "info"}`}>
            <strong>{section.note.label}</strong>
            <p>{section.note.body}</p>
          </aside>
        )}
      </>
    );
  }

  const hub = (
    <section
      className={`documentation-hub ${dialog ? "dialog" : "embedded"}`}
      aria-labelledby="documentation-title"
    >
      <header className="documentation-header">
        <div>
          <p className="documentation-eyebrow">NLPsych guide</p>
          <h1 id="documentation-title">Documentation</h1>
          <p>
            Current workflow guidance, scientific context, and carefully retained v1/v2 foundations.
          </p>
        </div>
        <div className="documentation-header-actions">
          <span>Local + prepared demo</span>
          {dialog && (
            <button
              ref={closeButton}
              className="documentation-close"
              onClick={onClose}
              aria-label="Close documentation"
            >
              ×
            </button>
          )}
        </div>
      </header>
      <div className="documentation-layout">
        <aside className="documentation-nav" aria-label="Documentation topics">
          <label>
            <span>Find guidance</span>
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search topics and methods"
            />
          </label>
          {visiblePages.length === 0 && (
            <p className="documentation-empty">No guide matches “{query}”.</p>
          )}
          {documentationGroups.map((group) => {
            const pages = visiblePages.filter((page) => page.group === group);
            return pages.length ? (
              <div className="documentation-nav-group" key={group}>
                <strong>{group}</strong>
                {pages.map((page) => (
                  <button
                    key={page.id}
                    className={page.id === active.id ? "active" : ""}
                    aria-current={page.id === active.id ? "page" : undefined}
                    onClick={() => choose(page.id)}
                  >
                    {page.label}
                  </button>
                ))}
              </div>
            ) : null;
          })}
        </aside>
        <article id="documentation-article" className="documentation-article">
          <header>
            <div className="documentation-lesson-meta">
              <span>Research guide</span>
              <span>{active.minutes}</span>
            </div>
            <p className="documentation-eyebrow">{active.group}</p>
            <h2>{active.title}</h2>
            <p className="documentation-summary">{active.summary}</p>
          </header>
          {active.tutorial && (active.id === "structure" || active.id === "modeling") && (
            <section className="documentation-tutorial">
              <div className="documentation-tutorial-heading">
                <span>Guided example</span>
                <div>
                  <h3>{active.tutorial.title}</h3>
                  <p>{active.tutorial.scenario}</p>
                </div>
              </div>
              <ol>
                {active.tutorial.steps.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ol>
              <div className="documentation-result">
                <strong>What this establishes</strong>
                <p>{active.tutorial.result}</p>
              </div>
            </section>
          )}
          {active.sections.map((section) =>
            section.advanced ? (
              <details className="documentation-advanced" key={section.title}>
                <summary>
                  <span>Advanced detail</span>
                  {section.title}
                </summary>
                <div>{sectionContent(section)}</div>
              </details>
            ) : (
              <section key={section.title}>
                <h3>{section.title}</h3>
                {sectionContent(section)}
              </section>
            ),
          )}
          <footer>
            {active.references && (
              <>
                <strong>References and further reading</strong>
                <div>
                  {active.references.map((reference) => (
                    <a key={reference.href} href={reference.href} target="_blank" rel="noreferrer">
                      {reference.label} ↗
                    </a>
                  ))}
                </div>
              </>
            )}
            <nav className="documentation-pager" aria-label="Documentation topics">
              {activeIndex > 0 ? (
                <button onClick={() => choose(orderedPages[activeIndex - 1].id)}>
                  ← {orderedPages[activeIndex - 1].label}
                </button>
              ) : (
                <span />
              )}
              {activeIndex < orderedPages.length - 1 && (
                <button onClick={() => choose(orderedPages[activeIndex + 1].id)}>
                  {orderedPages[activeIndex + 1].label} →
                </button>
              )}
            </nav>
          </footer>
        </article>
      </div>
    </section>
  );

  return dialog ? (
    <div
      className="documentation-overlay"
      role="dialog"
      aria-modal="true"
      aria-label="NLPsych documentation"
    >
      <button
        className="documentation-backdrop"
        aria-label="Close documentation backdrop"
        onClick={onClose}
      />
      {hub}
    </div>
  ) : (
    hub
  );
}
