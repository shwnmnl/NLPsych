import { afterEach, describe, expect, it } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { DocumentationHub } from "./DocumentationHub";
import { headingSlug, methodNotes, parseMethodNote, resolveNoteLink } from "./methodNotes";

describe("method notes bundled from docs/", () => {
  it("loads every repository note with a title and its sections", () => {
    const ids = methodNotes.map((note) => note.id);
    for (const id of ["measures", "language", "structure", "reporting", "for-reviewers"]) {
      expect(ids).toContain(id);
    }
    for (const note of methodNotes) {
      expect(note.title.length).toBeGreaterThan(0);
      expect(note.sections.every((section) => section.html.length > 0)).toBe(true);
    }
  });

  it("splits on level-two headings outside code blocks only", () => {
    const note = parseMethodNote(
      "example",
      "# Example note\n\nIntro text.\n\n## First part\n\n```python\n## not a heading\n```\n\n## Second part\n\nBody.",
    );
    expect(note.title).toBe("Example note");
    expect(note.introHtml).toContain("Intro text.");
    expect(note.sections.map((section) => section.heading)).toEqual(["First part", "Second part"]);
    expect(note.sections[0].html).toContain("## not a heading");
  });

  it("resolves links to other notes and to anchors the way GitHub does", () => {
    expect(headingSlug("Dataset audit")).toBe("dataset-audit");
    expect(headingSlug("Factor scores, saving and provenance")).toBe(
      "factor-scores-saving-and-provenance",
    );
    expect(resolveNoteLink("measures.md")).toEqual({ note: "measures", anchor: undefined });
    expect(resolveNoteLink("measures.md#reliability")).toEqual({
      note: "measures",
      anchor: "reliability",
    });
    expect(resolveNoteLink("#dataset-audit")).toEqual({ anchor: "dataset-audit" });
    expect(resolveNoteLink("no-such-note.md")).toBeNull();
    expect(resolveNoteLink("https://example.org")).toBeNull();
  });
});

describe("the guide opens method notes in place", () => {
  afterEach(cleanup);

  it("opens a page's method note with its sections folded", () => {
    render(<DocumentationHub />);
    fireEvent.click(screen.getByRole("button", { name: "Score questionnaires" }));
    fireEvent.click(screen.getByRole("button", { name: /Method details: Measures/ }));
    const article = document.getElementById("documentation-article")!;
    expect(within(article).getByRole("heading", { level: 2 }).textContent).toMatch(/Measures/);
    const sections = article.querySelectorAll("details.documentation-note-section");
    expect(sections.length).toBeGreaterThan(1);
    expect([...sections].every((section) => !(section as HTMLDetailsElement).open)).toBe(true);
    fireEvent.click(within(article).getByRole("button", { name: "Open all sections" }));
    expect(
      [...article.querySelectorAll("details.documentation-note-section")].every(
        (section) => (section as HTMLDetailsElement).open,
      ),
    ).toBe(true);
  });

  it("follows links between notes and to a section within a note", () => {
    render(<DocumentationHub />);
    fireEvent.click(screen.getByRole("button", { name: "Interpret results safely" }));
    fireEvent.click(screen.getByRole("button", { name: /Method details: Methods reference/ }));
    const article = () => document.getElementById("documentation-article")!;
    const heading = () => within(article()).getByRole("heading", { level: 2 }).textContent;
    expect(heading()).toBe("Methods reference");
    // Another note, opened at a section: data.md#dataset-audit.
    fireEvent.click(within(article()).getAllByRole("link", { name: "Data methods" })[0]);
    expect(heading()).toBe("Data methods");
    const audit = document.getElementById("note-section-dataset-audit") as HTMLDetailsElement;
    expect(audit.open).toBe(true);
    // Back to the overview from the sidebar, then a plain link to another note.
    fireEvent.click(screen.getByRole("button", { name: "Overview" }));
    fireEvent.click(within(article()).getAllByRole("link", { name: "Measures methods" })[0]);
    expect(heading()).toBe("Measures methods");
  });

  it("finds method notes through search", () => {
    render(<DocumentationHub />);
    fireEvent.change(screen.getByPlaceholderText("Search topics and methods"), {
      target: { value: "parallel analysis" },
    });
    const nav = screen.getByRole("complementary", { name: "Documentation topics" });
    expect(within(nav).getByRole("button", { name: "Measures" })).toBeInTheDocument();
  });
});
