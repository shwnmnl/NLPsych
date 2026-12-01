import { afterEach, describe, expect, it } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { DocumentationHub } from "./DocumentationHub";
import {
  docGroups,
  docPages,
  findDocPage,
  headingSlug,
  parsePage,
  renderMarkdown,
  resolveDocLink,
} from "./docs";

const files = Object.keys(
  import.meta.glob("../../../docs/**/*.md", { query: "?raw", import: "default" }),
).map((path) => path.replace("../../../docs/", "").replace(/\.md$/, ""));

describe("the docs/ folder as the documentation", () => {
  it("lists every page in the table of contents, grouped from basics to developer notes", () => {
    expect(docGroups.map((group) => group.title)).toEqual([
      "Begin here",
      "Concepts",
      "Guides",
      "Reference",
      "For developers",
    ]);
    const listed = docPages.map((page) => page.id).sort();
    expect(listed).toEqual(files.filter((id) => id !== "README").sort());
    expect(findDocPage("methods/structure")?.parent).toBe("guides/structure");
    expect(findDocPage("guides/structure")?.children).toEqual(["methods/structure"]);
  });

  it("splits a page on level-two headings outside code blocks", () => {
    const page = parsePage(
      "example",
      "# Example\n\nIntro.\n\n## First\n\n```python\n## not a heading\n```\n\n## Second\n\nBody.",
    );
    expect(page.title).toBe("Example");
    expect(page.sections.map((section) => section.heading)).toEqual(["First", "Second"]);
  });

  it("turns callouts into notes and figure markers into live diagrams", () => {
    expect(renderMarkdown("> [!WARNING]\n> **Careful.** Body.")).toContain(
      '<aside class="documentation-note warning">',
    );
    const page = parsePage(
      "example",
      "# T\n\n## S\n\nBefore.\n\n<!-- figure: validation-boundary -->\n\nAfter.",
    );
    expect(page.sections[0].parts.map((part) => ("visual" in part ? part.visual : "html"))).toEqual(
      ["html", "validation-boundary", "html"],
    );
  });

  it("resolves relative links and GitHub-style anchors", () => {
    expect(headingSlug("Choosing the topic size")).toBe("choosing-the-topic-size");
    expect(
      resolveDocLink("../methods/structure.md#choosing-the-topic-size", "guides/structure"),
    ).toEqual({
      page: "methods/structure",
      anchor: "choosing-the-topic-size",
    });
    expect(resolveDocLink("#reliability", "methods/measures")).toEqual({ anchor: "reliability" });
    expect(resolveDocLink("https://example.org", "guides/structure")).toBeNull();
  });

  it("has no broken links between pages", () => {
    const broken: string[] = [];
    for (const page of docPages) {
      const html = [...page.intro, ...page.sections.flatMap((section) => section.parts)]
        .map((part) => ("html" in part ? part.html : ""))
        .join("");
      for (const [, href] of html.matchAll(/href="([^"]+)"/g)) {
        if (/^[a-z]+:/i.test(href)) continue;
        const target = resolveDocLink(href, page.id);
        const destination = findDocPage(target?.page ?? page.id);
        if (
          !target ||
          (target.anchor && !destination?.sections.some((s) => s.id === target.anchor))
        )
          broken.push(`${page.id} → ${href}`);
      }
    }
    expect(broken).toEqual([]);
  });
});

describe("reading the documentation", () => {
  afterEach(cleanup);
  const article = () => document.getElementById("documentation-article")!;
  const heading = () => within(article()).getByRole("heading", { level: 2 }).textContent;

  it("starts on Getting started with installation folded into dropdowns", () => {
    render(<DocumentationHub />);
    expect(heading()).toBe("Getting started");
    const install = article().querySelectorAll("details.install");
    expect(install.length).toBe(3);
  });

  it("opens a guide's method notes beneath it, with their sections folded", () => {
    render(<DocumentationHub />);
    const nav = screen.getByRole("complementary", { name: "Documentation topics" });
    expect(within(nav).queryByRole("button", { name: "Structure methods" })).toBeNull();
    fireEvent.click(within(nav).getByRole("button", { name: "Structure (topics)" }));
    expect(within(nav).getByRole("button", { name: "Structure methods" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Method details: Structure methods →" }));
    expect(heading()).toBe("Structure: discovery and validation");
    const sections = [...article().querySelectorAll("details.documentation-note-section")];
    expect(sections.length).toBeGreaterThan(1);
    expect(sections.every((section) => !(section as HTMLDetailsElement).open)).toBe(true);
    fireEvent.click(within(article()).getByRole("button", { name: "Open all sections" }));
    expect(
      [...article().querySelectorAll("details.documentation-note-section")].every(
        (section) => (section as HTMLDetailsElement).open,
      ),
    ).toBe(true);
  });

  it("follows links between pages and into a folded section", () => {
    render(<DocumentationHub />);
    fireEvent.click(within(article()).getByRole("link", { name: "How prediction works" }));
    expect(heading()).toBe("How prediction works");
    fireEvent.click(screen.getByRole("button", { name: "Methods overview and limits" }));
    fireEvent.click(within(article()).getAllByRole("link", { name: "Data methods" })[0]);
    expect(heading()).toBe("Data methods");
    expect((document.getElementById("doc-section-dataset-audit") as HTMLDetailsElement).open).toBe(
      true,
    );
  });

  it("finds pages through search, including nested method notes", () => {
    render(<DocumentationHub />);
    fireEvent.change(screen.getByPlaceholderText("Search topics and methods"), {
      target: { value: "parallel analysis" },
    });
    const nav = screen.getByRole("complementary", { name: "Documentation topics" });
    expect(within(nav).getByRole("button", { name: "Measures methods" })).toBeInTheDocument();
  });
});
