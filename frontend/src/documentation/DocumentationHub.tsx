import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { DocumentationVisual } from "./DocumentationVisual";
import {
  docGroups,
  docPages,
  findDocPage,
  resolveDocLink,
  type DocPage,
  type DocPart,
} from "./docs";
import "./documentation.css";

const firstPage = "getting-started";
const kindLabel: Record<string, string> = {
  "Begin here": "Start",
  Concepts: "Concept",
  Guides: "Guide",
  Reference: "Reference",
  "For developers": "Developers",
};

function Parts({ parts }: { parts: DocPart[] }) {
  return (
    <>
      {parts.map((part, index) =>
        "visual" in part ? (
          <DocumentationVisual key={index} kind={part.visual} />
        ) : (
          // Bundled from the repository's own docs/ at build time; see docs.ts.
          <div
            key={index}
            className="documentation-markdown"
            dangerouslySetInnerHTML={{ __html: part.html }}
          />
        ),
      )}
    </>
  );
}

export function DocumentationHub({
  dialog = false,
  onClose,
}: {
  dialog?: boolean;
  onClose?: () => void;
}) {
  const [activeId, setActiveId] = useState(findDocPage(firstPage) ? firstPage : docPages[0]?.id);
  const [query, setQuery] = useState("");
  // Folded sections a reader has opened (or that a link pointed to), per page.
  const [openSections, setOpenSections] = useState<Set<string>>(new Set());
  const [pendingAnchor, setPendingAnchor] = useState<string | null>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const normalized = query.trim().toLowerCase();
  const visible = useMemo(
    () =>
      new Set(
        docPages
          .filter((page) => !normalized || page.searchText.includes(normalized))
          .map((page) => page.id),
      ),
    [normalized],
  );
  const active = findDocPage(activeId) ?? docPages[0];
  const order = useMemo(
    () =>
      docGroups.flatMap((group) =>
        group.pages.flatMap((id) => [id, ...(findDocPage(id)?.children ?? [])]),
      ),
    [],
  );
  const index = order.indexOf(active.id);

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
    if (normalized && visible.size && !visible.has(activeId))
      setActiveId(order.find((id) => visible.has(id)) ?? activeId);
  }, [activeId, normalized, order, visible]);

  useEffect(() => {
    if (!pendingAnchor) return;
    document.getElementById(`doc-section-${pendingAnchor}`)?.scrollIntoView?.({ block: "start" });
    setPendingAnchor(null);
  }, [pendingAnchor, openSections]);

  function choose(id: string, anchor?: string) {
    setActiveId(id);
    setOpenSections(new Set(anchor ? [anchor] : []));
    if (anchor) setPendingAnchor(anchor);
    else {
      const article = document.getElementById("documentation-article");
      if (typeof article?.scrollTo === "function") article.scrollTo({ top: 0, behavior: "smooth" });
      else if (article) article.scrollTop = 0;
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

  // Links between pages and to sections stay inside the documentation; others open a new tab.
  function followLink(event: MouseEvent<HTMLElement>) {
    const link = (event.target as HTMLElement).closest("a");
    const href = link?.getAttribute("href");
    if (!link || !href) return;
    const target = resolveDocLink(href, active.id);
    if (target?.page) {
      event.preventDefault();
      choose(target.page, target.anchor);
    } else if (target?.anchor) {
      event.preventDefault();
      toggleSection(target.anchor, true);
      setPendingAnchor(target.anchor);
    } else if (/^https?:/.test(href)) {
      event.preventDefault();
      window.open(href, "_blank", "noopener,noreferrer");
    }
  }

  function navButton(page: DocPage, nested = false) {
    return (
      <button
        key={page.id}
        className={[page.id === active.id ? "active" : "", nested ? "nested" : ""].join(" ").trim()}
        aria-current={page.id === active.id ? "page" : undefined}
        onClick={() => choose(page.id)}
      >
        {page.label}
      </button>
    );
  }

  const allOpen = active.sections.every((section) => openSections.has(section.id));

  const hub = (
    <section
      className={`documentation-hub ${dialog ? "dialog" : "embedded"}`}
      aria-labelledby="documentation-title"
    >
      <header className="documentation-header">
        <div>
          <p className="documentation-eyebrow">NLPsych guide</p>
          <h1 id="documentation-title">Documentation</h1>
          <p>Start with the basics; concepts, guides and full method detail are a click away.</p>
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
          {visible.size === 0 && <p className="documentation-empty">No guide matches “{query}”.</p>}
          {docGroups.map((group) => {
            const pages = group.pages
              .map((id) => findDocPage(id))
              .filter(
                (page): page is DocPage =>
                  Boolean(page) &&
                  (visible.has(page!.id) || page!.children.some((child) => visible.has(child))),
              );
            if (!pages.length) return null;
            const items = pages.flatMap((page) => {
              // Nested pages (method notes) show once their guide is open, or when searching.
              const expanded =
                Boolean(normalized) || page.id === active.id || page.children.includes(active.id);
              const children = expanded
                ? page.children
                    .filter((child) => visible.has(child))
                    .map((child) => navButton(findDocPage(child)!, true))
                : [];
              return [...(visible.has(page.id) ? [navButton(page)] : []), ...children];
            });
            const holdsActive = pages.some(
              (page) => page.id === active.id || page.children.includes(active.id),
            );
            return group.collapsed ? (
              <details
                className="documentation-nav-group documentation-nav-folded"
                key={`${group.title}:${holdsActive || Boolean(normalized)}`}
                open={holdsActive || Boolean(normalized)}
              >
                <summary>{group.title}</summary>
                {items}
              </details>
            ) : (
              <div className="documentation-nav-group" key={group.title}>
                <strong>{group.title}</strong>
                {items}
              </div>
            );
          })}
        </aside>
        <article id="documentation-article" className="documentation-article" onClick={followLink}>
          <header>
            <div className="documentation-lesson-meta">
              <span>
                {active.folded ? "Method notes" : (kindLabel[active.group] ?? active.group)}
              </span>
              <span>{active.minutes} min read</span>
            </div>
            <p className="documentation-eyebrow">
              {active.parent ? findDocPage(active.parent)?.label : active.group}
            </p>
            <h2>{active.title}</h2>
          </header>
          <Parts parts={active.intro} />
          {active.folded && active.sections.length > 1 && (
            <button
              className="documentation-expand"
              onClick={() =>
                setOpenSections(
                  allOpen ? new Set() : new Set(active.sections.map((section) => section.id)),
                )
              }
            >
              {allOpen ? "Fold all sections" : "Open all sections"}
            </button>
          )}
          {active.sections.map((section) => {
            const guided = section.heading.match(/^Guided example:\s*(.+)$/);
            if (guided)
              return (
                <section
                  key={section.id}
                  id={`doc-section-${section.id}`}
                  className="documentation-tutorial"
                >
                  <div className="documentation-tutorial-heading">
                    <span>Guided example</span>
                    <div>
                      <h3>{guided[1]}</h3>
                    </div>
                  </div>
                  <Parts parts={section.parts} />
                </section>
              );
            return active.folded ? (
              <details
                key={section.id}
                id={`doc-section-${section.id}`}
                className="documentation-advanced documentation-note-section"
                open={openSections.has(section.id)}
                onToggle={(event) => toggleSection(section.id, event.currentTarget.open)}
              >
                <summary>{section.heading}</summary>
                <Parts parts={section.parts} />
              </details>
            ) : (
              <section key={section.id} id={`doc-section-${section.id}`}>
                <h3>{section.heading}</h3>
                <Parts parts={section.parts} />
              </section>
            );
          })}
          <footer>
            {active.children.length > 0 && (
              <div>
                {active.children.map((child) => (
                  <button
                    key={child}
                    className="documentation-note-link"
                    onClick={() => choose(child)}
                  >
                    Method details: {findDocPage(child)?.label} →
                  </button>
                ))}
              </div>
            )}
            <nav className="documentation-pager" aria-label="Documentation pages">
              {index > 0 ? (
                <button onClick={() => choose(order[index - 1])}>
                  ← {findDocPage(order[index - 1])?.label}
                </button>
              ) : (
                <span />
              )}
              {index < order.length - 1 && (
                <button onClick={() => choose(order[index + 1])}>
                  {findDocPage(order[index + 1])?.label} →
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
