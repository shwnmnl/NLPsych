import { marked } from "marked";

/**
 * The documentation is the repository's docs/ folder, bundled at build time: one copy of every
 * page, readable on GitHub and offline in the app. docs/README.md is the table of contents; its
 * `## ` headings are the sidebar groups and its (nested) links are the pages, in order.
 *
 * The Markdown is our own and fixed at build time, so its rendered HTML is trusted.
 */
const sources = import.meta.glob("../../../docs/**/*.md", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

const root = "../../../docs/";
const visuals = ["embedding-similarity", "validation-boundary", "predictive-inference"] as const;
export type DocVisual = (typeof visuals)[number];
export type DocPart = { html: string } | { visual: DocVisual };
export type DocSection = { id: string; heading: string; parts: DocPart[] };

export type DocPage = {
  id: string;
  label: string;
  title: string;
  group: string;
  parent?: string;
  children: string[];
  intro: DocPart[];
  sections: DocSection[];
  /** Method notes open with their sections folded; everything else reads straight through. */
  folded: boolean;
  minutes: number;
  searchText: string;
};

export type DocGroup = { title: string; pages: string[]; collapsed: boolean };

/** GitHub's heading anchors, so links such as `methods/data.md#dataset-audit` keep working. */
export function headingSlug(heading: string) {
  return heading
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");
}

// The read-only demo and public site can't run anything, so their install steps start open.
const openInstall =
  import.meta.env.VITE_NLPSYCH_DATA_SOURCE === "static" ||
  import.meta.env.VITE_NLPSYCH_SITE_MODE === "public";

/** Markdown to HTML, with GitHub-style callouts (`> [!WARNING]`) as the guide's note boxes. */
export function renderMarkdown(markdown: string) {
  let html = marked.parse(markdown, { async: false, gfm: true }) as string;
  html = html.replace(
    /<blockquote>\s*<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*([\s\S]*?)<\/blockquote>/g,
    (_match, kind: string, body: string) =>
      `<aside class="documentation-note ${kind === "WARNING" || kind === "CAUTION" ? "warning" : "info"}"><p>${body}</aside>`,
  );
  if (openInstall)
    html = html.replace(/<details class="install">/g, '<details class="install" open>');
  return html;
}

/** Split rendered HTML around `<!-- figure: name -->` markers, which become live diagrams. */
function parts(markdown: string): DocPart[] {
  const pieces = renderMarkdown(markdown).split(/<!-- figure: ([\w-]+) -->/);
  return pieces.flatMap((piece, index): DocPart[] => {
    if (index % 2 === 0) return piece.trim() ? [{ html: piece }] : [];
    return (visuals as readonly string[]).includes(piece) ? [{ visual: piece as DocVisual }] : [];
  });
}

/** A page's title, the text before its first `##`, and one part per `##` (outside code). */
export function parsePage(id: string, markdown: string) {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  let title = id;
  const intro: string[] = [];
  const raw: Array<{ heading: string; lines: string[] }> = [];
  let fence: string | null = null;
  for (const line of lines) {
    const marker = line.match(/^(```|~~~)/)?.[1];
    if (marker) fence = fence === marker ? null : (fence ?? marker);
    if (!fence && !marker) {
      const h1 = line.match(/^# (.+)$/);
      if (h1 && !raw.length && !intro.some((text) => text.trim())) {
        title = h1[1].trim();
        continue;
      }
      const h2 = line.match(/^## (.+)$/);
      if (h2) {
        raw.push({ heading: h2[1].trim(), lines: [] });
        continue;
      }
    }
    (raw.length ? raw[raw.length - 1].lines : intro).push(line);
  }
  const words = markdown.split(/\s+/).filter(Boolean).length;
  return {
    title,
    intro: parts(intro.join("\n")),
    sections: raw.map((part) => ({
      id: headingSlug(part.heading),
      heading: part.heading,
      parts: parts(part.lines.join("\n")),
    })),
    minutes: Math.max(1, Math.round(words / 200)),
    searchText: markdown.toLowerCase(),
  };
}

/** The sidebar from docs/README.md: groups, pages, and pages nested under a parent. */
export function parseToc(markdown: string) {
  const groups: DocGroup[] = [];
  const entries: Array<{ id: string; label: string; group: string; parent?: string }> = [];
  let parent: string | undefined;
  for (const line of markdown.split("\n")) {
    const heading = line.match(/^## (.+)$/);
    if (heading) {
      const title = heading[1].trim();
      groups.push({ title, pages: [], collapsed: /developer/i.test(title) });
      continue;
    }
    const item = line.match(/^(\s*)- \[([^\]]+)\]\(([^)]+)\.md\)/);
    if (!item || !groups.length) continue;
    const group = groups[groups.length - 1];
    const id = item[3].replace(/^\.\//, "");
    if (item[1].length) entries.push({ id, label: item[2], group: group.title, parent });
    else {
      parent = id;
      group.pages.push(id);
      entries.push({ id, label: item[2], group: group.title });
    }
  }
  return { groups, entries };
}

const files = Object.fromEntries(
  Object.entries(sources).map(([path, markdown]) => [
    path.slice(root.length).replace(/\.md$/, ""),
    markdown,
  ]),
);
const toc = parseToc(files.README ?? "");

export const docGroups: DocGroup[] = toc.groups;
export const docPages: DocPage[] = toc.entries
  .filter((entry) => files[entry.id] !== undefined)
  .map((entry) => ({
    ...entry,
    ...parsePage(entry.id, files[entry.id]),
    children: toc.entries.filter((child) => child.parent === entry.id).map((child) => child.id),
    folded: entry.id.startsWith("methods/"),
  }));

export function findDocPage(id: string) {
  return docPages.find((page) => page.id === id);
}

/** Resolve a link inside a page: another page (relative path, optional #anchor) or an anchor. */
export function resolveDocLink(
  href: string,
  fromId: string,
): { page?: string; anchor?: string } | null {
  if (/^[a-z]+:/i.test(href)) return null;
  const [path, anchor] = href.split("#");
  if (!path) return anchor ? { anchor } : null;
  if (!path.endsWith(".md")) return null;
  const segments = fromId.split("/").slice(0, -1);
  for (const part of path.replace(/\.md$/, "").split("/")) {
    if (part === "..") segments.pop();
    else if (part && part !== ".") segments.push(part);
  }
  const id = segments.join("/");
  return findDocPage(id) ? { page: id, anchor: anchor || undefined } : null;
}
