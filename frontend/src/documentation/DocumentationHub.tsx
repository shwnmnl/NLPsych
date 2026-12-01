import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import {
  documentationGroups,
  documentationPages,
  documentationSearchText,
  documentationSequence,
  type DocumentationSection,
} from "./content";
import { DocumentationVisual } from "./DocumentationVisual";
import {
  findMethodNote,
  methodNoteGroups,
  methodNotes,
  resolveNoteLink,
  type MethodNote,
} from "./methodNotes";
import "./documentation.css";

const notePrefix = "note:";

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
  const visibleNotes = useMemo(
    () =>
      normalized ? methodNotes.filter((note) => note.searchText.includes(normalized)) : methodNotes,
    [normalized],
  );
  const activeNote = activeId.startsWith(notePrefix)
    ? findMethodNote(activeId.slice(notePrefix.length))
    : undefined;
  const active = orderedPages.find((page) => page.id === activeId) ?? orderedPages[0];
  const activeIndex = orderedPages.findIndex((page) => page.id === active.id);
  // Note sections start folded; a reader opens what they need, or follows a link to one.
  const [openSections, setOpenSections] = useState<Set<string>>(new Set());
  const [pendingAnchor, setPendingAnchor] = useState<string | null>(null);

  useEffect(() => {
    if (!pendingAnchor) return;
    document.getElementById(`note-section-${pendingAnchor}`)?.scrollIntoView?.({ block: "start" });
    setPendingAnchor(null);
  }, [pendingAnchor, openSections]);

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
    if (!normalized) return;
    const visibleIds = [
      ...visiblePages.map((page) => page.id),
      ...visibleNotes.map((note) => notePrefix + note.id),
    ];
    if (visibleIds.length && !visibleIds.includes(activeId)) setActiveId(visibleIds[0]);
  }, [activeId, normalized, visiblePages, visibleNotes]);

  function choose(id: string) {
    setActiveId(id);
    setOpenSections(new Set());
    const article = document.getElementById("documentation-article");
    if (typeof article?.scrollTo === "function") article.scrollTo({ top: 0, behavior: "smooth" });
    else if (article) article.scrollTop = 0;
  }

  function openNote(id: string, anchor?: string) {
    if (activeId !== notePrefix + id) choose(notePrefix + id);
    if (anchor) {
      setOpenSections((current) => new Set([...current, anchor]));
      setPendingAnchor(anchor);
    }
  }

  function toggleSection(id: string, open: boolean) {
    setOpenSections((current) => {
      const next = new Set(current);
      if (open) next.add(id);
      else next.delete(id);
      return next;
    });
  }

  // Links inside a note: other notes and anchors open in place; outside links open a new tab.
  function followNoteLink(event: MouseEvent<HTMLElement>) {
    const link = (event.target as HTMLElement).closest("a");
    const href = link?.getAttribute("href");
    if (!link || !href) return;
    const target = resolveNoteLink(href);
    if (target) {
      event.preventDefault();
      if (target.note) openNote(target.note, target.anchor);
      else if (target.anchor) openNote(activeId.slice(notePrefix.length), target.anchor);
    } else if (/^https?:/.test(href)) {
      event.preventDefault();
      window.open(href, "_blank", "noopener,noreferrer");
    }
  }

  function noteArticle(note: MethodNote) {
    const allOpen = note.sections.every((section) => openSections.has(section.id));
    const index = methodNotes.findIndex((item) => item.id === note.id);
    return (
      <article
        id="documentation-article"
        className="documentation-article documentation-method-note"
        onClick={followNoteLink}
      >
        <header>
          <div className="documentation-lesson-meta">
            <span>Method reference</span>
            <span>
              {note.sections.length} {note.sections.length === 1 ? "section" : "sections"}
            </span>
          </div>
          <p className="documentation-eyebrow">{note.group}</p>
          <h2>{note.title}</h2>
        </header>
        {/* Bundled from the repository's own docs/ at build time; see methodNotes.ts. */}
        <div
          className="documentation-markdown"
          dangerouslySetInnerHTML={{ __html: note.introHtml }}
        />
        {note.sections.length > 1 && (
          <button
            className="documentation-expand"
            onClick={() =>
              setOpenSections(
                allOpen ? new Set() : new Set(note.sections.map((section) => section.id)),
              )
            }
          >
            {allOpen ? "Fold all sections" : "Open all sections"}
          </button>
        )}
        {note.sections.map((section) => (
          <details
            key={section.id}
            id={`note-section-${section.id}`}
            className="documentation-advanced documentation-note-section"
            open={openSections.has(section.id)}
            onToggle={(event) => toggleSection(section.id, event.currentTarget.open)}
          >
            <summary>{section.heading}</summary>
            <div
              className="documentation-markdown"
              dangerouslySetInnerHTML={{ __html: section.html }}
            />
          </details>
        ))}
        <footer>
          <nav className="documentation-pager" aria-label="Method notes">
            {index > 0 ? (
              <button onClick={() => choose(notePrefix + methodNotes[index - 1].id)}>
                ← {methodNotes[index - 1].label}
              </button>
            ) : (
              <span />
            )}
            {index < methodNotes.length - 1 && (
              <button onClick={() => choose(notePrefix + methodNotes[index + 1].id)}>
                {methodNotes[index + 1].label} →
              </button>
            )}
          </nav>
        </footer>
      </article>
    );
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
          <p>How to use each part of NLPsych, with the methods behind it one step away.</p>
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
          {visiblePages.length === 0 && visibleNotes.length === 0 && (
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
          {methodNoteGroups.map((group) => {
            const notes = visibleNotes.filter((note) => note.group === group);
            if (!notes.length) return null;
            const holdsActive = notes.some((note) => notePrefix + note.id === activeId);
            return (
              <details
                className="documentation-nav-group documentation-nav-notes"
                key={`${group}:${holdsActive || Boolean(normalized)}`}
                open={holdsActive || Boolean(normalized)}
              >
                <summary>{group}</summary>
                {notes.map((note) => (
                  <button
                    key={note.id}
                    className={notePrefix + note.id === activeId ? "active" : ""}
                    aria-current={notePrefix + note.id === activeId ? "page" : undefined}
                    onClick={() => choose(notePrefix + note.id)}
                  >
                    {note.label}
                  </button>
                ))}
              </details>
            );
          })}
        </aside>
        {activeNote ? (
          noteArticle(activeNote)
        ) : (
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
                    {active.references.map((reference) =>
                      reference.note ? (
                        <button
                          key={reference.note}
                          className="documentation-note-link"
                          onClick={() => openNote(reference.note!)}
                        >
                          Method details: {reference.label} →
                        </button>
                      ) : (
                        <a
                          key={reference.href}
                          href={reference.href}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {reference.label} ↗
                        </a>
                      ),
                    )}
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
        )}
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
