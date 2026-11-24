import { useEffect, useState } from "react";

export type AppTheme = "light" | "dark";

export const THEME_STORAGE_KEY = "nlpsych-ui-theme";
const DARK_MEDIA_QUERY = "(prefers-color-scheme: dark)";

function savedTheme(): AppTheme | null {
  try {
    const value = window.localStorage.getItem(THEME_STORAGE_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

export function systemTheme(): AppTheme {
  return typeof window.matchMedia === "function" && window.matchMedia(DARK_MEDIA_QUERY).matches
    ? "dark"
    : "light";
}

export function initialTheme(): AppTheme {
  const applied = document.documentElement.dataset.theme;
  if (applied === "light" || applied === "dark") return applied;
  return savedTheme() ?? systemTheme();
}

export function applyTheme(theme: AppTheme) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  document
    .querySelector<HTMLMetaElement>('meta[name="theme-color"]')
    ?.setAttribute("content", theme === "dark" ? "#151820" : "#f7f8fa");
}

function rememberTheme(theme: AppTheme) {
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    /* Preference persistence is best effort. */
  }
}

export function ThemeToggle() {
  const [theme, setTheme] = useState<AppTheme>(initialTheme);

  useEffect(() => {
    applyTheme(theme);
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia(DARK_MEDIA_QUERY);
    const followSystem = (event: MediaQueryListEvent) => {
      if (savedTheme() === null) setTheme(event.matches ? "dark" : "light");
    };
    query.addEventListener("change", followSystem);
    return () => query.removeEventListener("change", followSystem);
  }, [theme]);

  const nextTheme: AppTheme = theme === "light" ? "dark" : "light";
  const changeTheme = () => {
    rememberTheme(nextTheme);
    applyTheme(nextTheme);
    setTheme(nextTheme);
  };

  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={changeTheme}
      aria-label={`Switch to ${nextTheme} theme`}
      title={`Switch to ${nextTheme} theme`}
    >
      <svg aria-hidden="true" viewBox="0 0 20 20">
        {theme === "light" ? (
          <>
            <circle cx="10" cy="10" r="3.25" />
            <path d="M10 2v1.5M10 16.5V18M2 10h1.5M16.5 10H18M4.35 4.35l1.06 1.06M14.59 14.59l1.06 1.06M15.65 4.35l-1.06 1.06M5.41 14.59l-1.06 1.06" />
          </>
        ) : (
          <path d="M16.2 12.7A7 7 0 0 1 7.3 3.8 7 7 0 1 0 16.2 12.7Z" />
        )}
      </svg>
    </button>
  );
}
