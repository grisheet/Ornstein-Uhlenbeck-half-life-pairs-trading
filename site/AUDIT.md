# Site audit

## Design and copy

| # | Constraint | Implementation |
| --- | --- | --- |
| 1 | Gradients | All surfaces use solid fills. Plot bands use flat translucent fills. |
| 2 | Icon packs | The wave mark and small line icons use original SVG paths. |
| 3 | White backgrounds | Pages and panels use warm ivory or charcoal. Original chart backgrounds blend into the surface. |
| 4 | Rainbow colors | Interactive series use teal, gold and slate. The multicolor report figures display in greyscale. |
| 5 | Shadows | Thin rules and spacing separate content. No elevation effects are used. |
| 6 | Three feature cards | The overview uses a comparison table with aligned columns. |
| 7 | Emoji | Copy and controls use text, mathematical symbols and SVG. |
| 8 | Glass effects | Navigation and panels have opaque backgrounds with no blur. |
| 9 | Em dashes | The page copy uses sentences, commas and parentheses. |
| 10 | Excluded fonts | The title pairs IBM Plex Sans with a system italic serif. Self-hosted IBM Plex Sans and Mono use swap. KaTeX supplies the math fonts. |
| 11 | Colored callout stripes | Section boundaries use neutral horizontal rules. Color keys appear only with plotted data. |
| 12 | Testimonials | The study relies on the report, source files and measured outcomes. |
| 13 | Bento layout | Sections follow a continuous document grid with a uniform figure gallery. |
| 14 | Terminal mockups | Source and commands use plain preformatted blocks. |
| 15 | Rhetorical contrasts | The overview states the question, method and observed loss directly. |
| 16 | Checkmark bullets | Headings, data tables and definition lists organize the study. |
| 17 | Pricing | The site contains no commercial offers or tiers. |
| 18 | Working demo | Sliders and a seed drive exact simulation, daily OLS, confidence intervals, AR(1) and trading rules locally. |
| 19 | Rounded corners | Authored surfaces, form controls and plot cursors have square or nearly square corners, at most 2 px. |
| 20 | Purple | The interface uses slate neutrals and the plotted data use the limited palette above. |
| 21 | Skeletons | The demo and historical chart reserve space and display static grey placeholders while initializing. Historical tables arrive as HTML. |
| 22 | Blurred orbs | The overview uses a still from the narrated study. The model section shows simulated paths. There are no blurred decorations. |
| 23 | Dot patterns | Page surfaces are plain. Plot grid lines align with measured axes. |
| 24 | Sparkles | The mark shows a wave. Controls use simple lines and text. |
| 25 | Animated arrows | Link indicators are static. |
| 26 | Terms | The footer links to the project-relative terms page covering educational use, warranty and investment risk. |
| 27 | Privacy | The footer links to the privacy page covering local input handling, saved theme preferences and GitHub hosting logs. The site uses no cookies or analytics. |
| 28 | Hover motion | Link and focus feedback is instantaneous. The dialog has no zoom animation. Reduced motion is respected. |
| 29 | Neon colors | Series use muted strokes with a separate palette for each theme. |
| 30 | Pastels | The UI uses neutral surfaces. Data shading encodes uncertainty, flagged periods or Sharpe values. |

The research copy uses no exclamatory punctuation, slogans, endorsements, user logos or sales language. Original Python operators such as `!=` remain intact. The full-size figure links retain the original files. The browser simulation and its control values are illustrative. Historical numbers come from the repository exports. Section identifiers and source line numbers are navigation aids.

## Validation

- Compare the Python path, OLS coefficients, half-life, interval bounds and AR(1) calculation with the TypeScript implementation on identical inputs. Verify the non-reverting case and trading limits.
- Compare the daily paths to reported returns, drawdowns and regime flags. Check every PNG source. Run the Python suite, Node tests, Astro type check and production build.
- Exercise keyboard navigation, sliders, sorting, chart selection, date inspection, dialog controls, clipboard actions and the policy links in Chromium. Inspect mobile and desktop layouts from 360 to 1600 CSS pixels.
- Play both video sizes, seek to the final disclaimer with captions enabled, open the transcript and check playback without JavaScript. Verify both theme settings across page loads and check that switching themes preserves chart selections.
- Run axe on the study and both policy pages. Check Lighthouse on the local production build. Automated accessibility checks cover only the issues those tools can detect. Hosted performance depends on the network and serving environment.

### Overview video and theme checks

Chromium played the 1080p and 720p files with audio, loaded all 17 English caption cues and sought to the closing question. The last two cues sit above the title and the on-screen disclaimer. The native controls also played the video with JavaScript disabled. Switching themes preserved the simulation inputs and selected chart dates. Axe found no violations in either theme on the study, terms or privacy pages.

### Original study launch checks

A clean Node 24 install completed successfully. Astro reported zero type errors, warnings or hints and built all three pages. The 18 Python tests and five site tests passed. All 25 relocated source files matched their original bytes.

Chromium passed interaction checks at 360, 1024 and 1600 px and a page width sweep across 17 sizes. The nine figures loaded and the historical tables and chart links remained available with JavaScript disabled. Axe reported no violations on the study, terms or privacy pages.

Local mobile Lighthouse scored 100 for performance, accessibility, best practices and SEO. The measured largest contentful paint was 1.2 seconds, cumulative layout shift was zero and total blocking time was zero. These local scores predate the video and theme controls.
