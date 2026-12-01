import { marked } from "marked";

/**
 * The repository's docs/*.md notes, bundled into the app at build time so that the guide can open
 * them in place: one copy of each note, readable offline and in the static demo.
 *
 * The Markdown is our own and fixed at build time, so its rendered HTML is trusted.
 */
const sources = import.meta.glob("../../../docs/*.md", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

export const methodNoteGroups = ["Method reference", "Project and code"] as const;
export type MethodNoteGroup = (typeof methodNoteGroups)[number];

export type MethodNoteSection = { id: string; heading: string; html: string; text: string };

export type MethodNote = {
  id: string;
  label: string;
  title: string;
  group: MethodNoteGroup;
  introHtml: string;
  sections: MethodNoteSection[];
  searchText: string;
};

/** Where each note sits in the guide's sidebar. A note not listed here joins the method reference. */
const placement: Record<string, { label: string; group: MethodNoteGroup }> = {
  README: { label: "Overview", group: "Method reference" },
  concepts: { label: "Concepts", group: "Method reference" },
  data: { label: "Data", group: "Method reference" },
  measures: { label: "Measures", group: "Method reference" },
  language: { label: "Language", group: "Method reference" },
  structure: { label: "Topics", group: "Method reference" },
  modeling: { label: "Modeling", group: "Method reference" },
  reporting: { label: "Reports and replay", group: "Method reference" },
  references: { label: "References", group: "Method reference" },
  "for-reviewers": { label: "For reviewers", group: "Project and code" },
  architecture: { label: "Architecture", group: "Project and code" },
  development: { label: "Development", group: "Project and code" },
};

/** GitHub's heading anchors, so in-note links such as `#dataset-audit` keep working. */
export function headingSlug(heading: string) {
  return heading
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");
}

function render(markdown: string) {
  return marked.parse(markdown, { async: false, gfm: true }) as string;
}

/** Split a note into its title, the text before the first `##`, and one part per `##` section. */
export function parseMethodNote(id: string, markdown: string): MethodNote {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  let title = placement[id]?.label ?? id;
  const intro: string[] = [];
  const parts: Array<{ heading: string; lines: string[] }> = [];
  let fence: string | null = null;
  for (const line of lines) {
    const marker = line.match(/^(```|~~~)/)?.[1];
    if (marker) fence = fence === marker ? null : (fence ?? marker);
    if (!fence && !marker) {
      const h1 = line.match(/^# (.+)$/);
      if (h1 && !parts.length && !intro.some((text) => text.trim())) {
        title = h1[1].trim();
        continue;
      }
      const h2 = line.match(/^## (.+)$/);
      if (h2) {
        parts.push({ heading: h2[1].trim(), lines: [] });
        continue;
      }
    }
    (parts.length ? parts[parts.length - 1].lines : intro).push(line);
  }
  const sections = parts.map((part) => {
    const body = part.lines.join("\n");
    return { id: headingSlug(part.heading), heading: part.heading, html: render(body), text: body };
  });
  const introText = intro.join("\n");
  return {
    id,
    label: placement[id]?.label ?? title,
    title,
    group: placement[id]?.group ?? "Method reference",
    introHtml: render(introText),
    sections,
    searchText: [
      title,
      introText,
      ...parts.map((part) => `${part.heading}\n${part.lines.join("\n")}`),
    ]
      .join("\n")
      .toLowerCase(),
  };
}

const order = Object.keys(placement);

export const methodNotes: MethodNote[] = Object.entries(sources)
  .map(([path, markdown]) => parseMethodNote(path.split("/").pop()!.replace(/\.md$/, ""), markdown))
  .sort((a, b) => {
    const rank = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length);
    return rank(a.id) - rank(b.id) || a.id.localeCompare(b.id);
  });

export function findMethodNote(id: string) {
  return methodNotes.find((note) => note.id === id);
}

/** Resolve a link inside a note: another note (`measures.md#scoring-rules`) or an anchor here. */
export function resolveNoteLink(href: string): { note?: string; anchor?: string } | null {
  const local = href.match(/^#([\w-]+)$/);
  if (local) return { anchor: local[1] };
  const other = href.match(/^(?:\.\/)?([\w-]+)\.md(?:#([\w-]+))?$/);
  if (other && findMethodNote(other[1])) return { note: other[1], anchor: other[2] };
  return null;
}
