# NLPsych public site

The public GitHub Pages artifact is intentionally separate from the local
FastAPI application while sharing the same React repository and brand assets.

```bash
cd frontend
npm ci
npm run build:public
python -m http.server 8790 --bind 127.0.0.1 --directory dist-public
```

`dist-public/` contains:

- the lightweight Overview, Demo, Documentation, and Install website;
- `demo/`, built from the existing `App` and `StaticFixtureDataSource`;
- relative asset URLs and `.nojekyll` for repository or user GitHub Pages.

The Documentation route and the workspace's Docs dialog render the same
versioned React content from `frontend/src/documentation/`. The shared guide
adapts the durable v1/v2 concepts and method references to the current
React/FastAPI workflow, while retaining links to the detailed Markdown sources.
It is available in local mode, the prepared static workspace, and the public
landing site without requiring a Python request.

The public workbench is explicitly illustrative. Its example responses,
coordinates, topics, and modeling values are not scientific results. The
nested prepared demo uses the existing synthetic fixture and performs no API
requests or browser-side scientific computation.

`.github/workflows/pages.yml` builds and deploys this directory after a push to
`main` or a manual workflow run. The feature branch itself is not deployed.

## Remaining integration

- Continue editorial and scientific review as methods evolve; the in-product
  guide should remain the concise current entry point and the Markdown files
  the detailed reference layer.
- Decide which prepared `.nlpsych` examples and saved analyses should be
  represented in the generated static fixture.
- Add stable release/package commands only after distribution verification.
- Add a custom domain or repository Pages base configuration if desired; the
  current relative paths work at either location.
