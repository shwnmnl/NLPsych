import { StrictMode, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";

const publicSite = import.meta.env.VITE_NLPSYCH_SITE_MODE === "public";
const Surface = lazy(() => (publicSite ? import("./public/PublicSite") : import("./App")));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Suspense
      fallback={<div style={{ padding: 32, fontFamily: "system-ui" }}>Loading NLPsych…</div>}
    >
      <Surface />
    </Suspense>
  </StrictMode>,
);
