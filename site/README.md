# OU Research

The Astro site builds the study, interactive validation explorer, Terms of Use and Privacy Policy as static pages. Use Node.js 24 and npm. From the repository root, run

```sh
cd site
npm ci
npm run dev
```

Open the local URL printed by Astro, including the project path `/Ornstein-Uhlenbeck-half-life-pairs-trading/`. For a production check, run

```sh
npm test
npm run check
npm run build
npm run preview
```

## Refresh the study

Run `python main.py` at the repository root with the Python dependencies installed, then rebuild the site. The build reads the committed results without contacting Yahoo Finance. Include the regenerated `csv/`, `charts/`, `REPORT.md` and matching price cache in the same revision. Restart the dev server after updating those files.

- `src/lib/data.ts` reads the report, README, Python defaults and CSVs. The daily exports `equity_curves.csv` and `rolling_half_life.csv` supply the charts. `src/pages/series.json.ts` packages them for the browser.
- `src/components/` contains the sections, KaTeX equations and Shiki excerpts. `src/pages/` defines the routes and copies the nine original PNGs. `src/styles/` contains the layout and chart styles.
- `src/lib/model.ts` implements the daily model and rules. `src/lib/plot.ts` loads uPlot on demand. `tests/` checks the data and compares the port with Python. To regenerate the fixture, run `python site/tests/fixture.py` from the repository root. Python and the browser use different random streams, so the test supplies identical innovations.
- `public/` holds the project mark and dependency license notices. The research repository has no declared license. [AUDIT.md](AUDIT.md) records the design and validation checks.

## Overview video and display settings

The [46-second film, *Can the gap close in time?*](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#video) uses the MP4 files, WebP poster, English WebVTT captions and transcript in the repository's `media/` folder. The player offers 720p on screens up to 800 CSS pixels wide and 1080p elsewhere. The download link always points to the full-resolution MP4. The MP4s carry video and audio only. The external captions follow the narration and move to the top on the closing card to keep the disclaimer visible. The transcript marks the disclaimer as on-screen text. When replacing the film, update the captions, transcript, poster, displayed runtime and media version in `OverviewVideo.astro`. Check the figures in the narration against the 2005–2024 release.

The header follows the device's color scheme until a visitor selects light or dark mode. The choice is saved locally under `ou-research:theme`. The study, both research explorers, Terms of Use and Privacy Policy share this setting.

## Follow-up research

The [validation section](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#validation) compares two 2005–2024 accounts. Its monthly curves and the [explorer](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/validation/) share `research/midcap/payoff/visual/balances.json`. This export contains account summaries and monthly balances. Individual quotes and journals stay private. The explorer uses the same HTML template as the offline viewer. Its URL fragment can open any portfolio, such as `validation/#combined`.

The build copies only the six reports listed in `src/lib/studies.ts` from `research/reports/` into the matching path in `dist/`. The tests reconcile the public account balances with the summary tables and check the report files. Updating the original study does not regenerate the separate follow-up studies. Update the balance export, reference tables and reports together when refreshing a follow-up.

## Forecast explorer

The homepage links to the four-session study at `horizon/`. Both pages use `research/horizon/reference/briefing.json`. The forecast page and offline report share `research/horizon/report.html.in`. The public snapshot contains aggregate accounts, year-end returns, accuracy checks and filing coverage. It contains no stock paths or paper journals.

To update after a reviewed change to the [study](../research/horizon/README.md), run `python briefing.py` in `research/horizon`. Review `runs/briefing.json` against the reference tables before replacing the public snapshot. The Python tests require the saved snapshot to agree with the report. The website tests separately check the account totals and annual figures against all 180 simulations.

## Final release

The opening section now shows the two primary portfolios and the 2005–2024 year-end returns from the checked fieldwork snapshot. The full synthesis is the first of six technical papers. The original notebook, results, live calculator and earlier research remain available. The [audit](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#audit) shows adjusted intervals for average annual returns. The release decision comes from `research/release/decision.json` and its chart reads the public fieldwork snapshot. The 14 website tests reported in the audit refer to the tagged release. The current site has three more tests for the downloads and audit display.

The [downloads section](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/#downloads) serves the research ZIP, offline HTML and checksums from `downloads/v1.0.0/`. Its PDF uses the original report path with a versioned download name. Public tables, the decision and the inventory come directly from the tagged study files. The list in `src/lib/release.ts` is shared by the page and the Astro file route. Use only reviewed files here. Avoid copying research directories recursively because they can include private data. The source archive link points to GitHub’s v1.0.0 tag.

## Cost and cash explorer

The homepage also links to `fieldwork/`. The route and standalone version share `research/fieldwork/report.html.in` and use only `research/fieldwork/reference/brief.json`. Run `python brief.py --verify` from the [new study](../research/fieldwork/README.md) to check the aggregate snapshot. The site tests cover 30 historical accounts, 28 intervals, eight IJR capacity cases and 16 interest scenarios. Keep input files, nearby daily receipts and paper records out of the web build.

## Publish from the main branch

[GitHub Pages](https://grisheet.github.io/Ornstein-Uhlenbeck-half-life-pairs-trading/) serves the root of `main`. After a source or data change, run `npm run pages:prepare` in `site/` and commit the generated files with the changes. The command tests the data, checks types, builds and copies the static pages and assets to the repository root. The chart and video sources already live there. Keep `.nojekyll` so GitHub serves the HTML and `_astro/` assets directly.

## Optional Actions deployment

To switch from branch publishing to the Astro workflow, choose **Settings → Pages → Build and deployment → Source → GitHub Actions** and run **Publish research site**. In Actions mode the workflow publishes `site/dist/` on pushes to `main`, using the repository name for the base path and commit SHA for source links.
