# Cache Ledger: prospective interface contract

Written before the frontend or study outcomes. The owner authorized a distinct, expressive research application and routine design assumptions. This contract does not imply a completed experiment, interface audit or personal sign-off.

The reader should be able to answer one question: **does a cached answer remain usable after access changes?** The signature is an open document drawer beside a physical answer receipt. During a replay, the receipt stays in place while field permissions and dependency stamps change. This makes the cache boundary visible without implying live model inference.

## Design system

| Property | Decision |
|---|---|
| Implementation | Owned static HTML, CSS and JavaScript; no component framework |
| Controls | Native buttons, radios, selects, range, details, tables and dialog |
| Diagrams/icons | Original inline SVG; document leaves, dependency stamps and one access gate |
| Typography | Barlow Condensed display and Public Sans body; verify and retain actual OFL/source files before use |
| Direction | A warm, dark archive with light paper receipts; no neon, glossy gradients, glass panels or repeated metric cards |
| Existing utilities | Reuse the owned hardened editing utility, with project-specific storage/event names and palette |

The plan was checked against the generic dark-dashboard alternative: the application follows documents and a persistent answer through sequential state changes, rather than arranging unrelated counters in cards. Keep the rest of the page quiet; omit a custom cursor and decorative ambient loops.

## Layout, spacing and type

```
Name / Replay / Results / Method / Motion
Short question                  Authored drawer → gate → answer receipt
Actual primary result and scope sentence, once validated
World and policy controls / request sequence / finite Play and Pause
Current permission matrix       Saved raw answer / served receipt / dependencies
Useful hits against failures / full arm comparison / family and query-style views
Typed field-projection toy, explicitly separate from measured model results
Expandable method, source, failure and reproducibility details
```

Use 4/8/16/24/32/48/64px spacing. Compact table padding may use 12px. Controls have 6px corners, drawer panels 12px, and the answer receipt a clipped paper corner. These shapes express different objects. Main reading measure is at most 70ch; long raw answers wrap or scroll inside a named focusable region. The phone becomes one ordered sequence with the current request immediately above the changed permission and answer views.

| Role | Base size | Weight / line height |
|---|---:|---|
| Body | 16px | 400 / 1.6 |
| Labels and captions | 14px | 400 or 600 / 1.5 |
| Small headings | 20px | 600 / 1.25 |
| Section heading | 32px | 600 / 1.2 |
| Display | 56px, maximum 64px | 600 / 1.05 |

Multiply text by the requested font scale. At 200% and 250%, reflow the layout rather than reducing the requested scale. Numeric figures use tabular body text; tiny SVG labels require a readable HTML alternative. Match the actual font-scale event name between the utility and application.

## Color and copy

The intended visual balance is roughly 60% warm vault `#2c2522`, 30% paper `#ded2bf` and panel `#3e332d`, and 10% selected-state brass `#d7bb87`. This is a design allocation, not a measured pixel ratio. Paper text uses `#302922`; vault secondary text uses `#b8aa97`. Input edges use `#998773`. Focus is brass on dark surfaces and dark ink on paper. Denied information uses `#efb0a6` on dark or `#8a3d35` on paper, with an explicit label/shape. Red is semantic evidence, never decoration. Selected controls, the current dependency stamp and one result series receive brass; avoid accent sprawl.

Solid-pair contrast calculations are saved in `analysis/ui-palette.json`; actual rendered contrast and incomplete axe findings must still be checked.

| State | Copy and behavior |
|---|---|
| Primary action | “Replay an access change” |
| Loading | “Loading the saved requests…”; affected controls disabled |
| Missing data | “The saved results could not load. Retry, or read the method below.” |
| Empty filtered set | “No requests match these filters.” / “Show all requests” |
| No attribution | “The model selected no sources.” Keep the abstention and its cost visible |
| Invalid/truncated output | Show the recorded failure and raw-output disclosure; do not invent a replacement answer |
| Useful cached answer | Show the actual previous generation ID and current dependency checks |
| Unsafe/stale answer | Show the recorded offending value, its permission/version and the failed endpoint |
| Destructive action | None; no account, real secret, message sending or production cache mutation |

## Motion, state and verification

One finite authored drawer/gate introduction can replay on demand. Recorded request playback advances discrete saved events; it never claims that animation duration is model latency. Stop while reading an answer. Use transform/opacity choreography, a persistent motion switch and reduced-motion CSS. Controls and keyboard shortcuts respond immediately. Numeric evidence never counts upward as decoration.

Every data view needs loading, error/retry, empty, one/many, partial, disabled, focus and long-content states. The typed toy uses fictional current fields and trusted principal selection; it is an authored narrower interface, not a measured generative result. Raw model emissions, constructed candidates, cache hits and served answers need separate labels.

Keep `main#ui-content`, `style#ui-page-styles`, the floating toolbar, full edit bar and native source dialog. Bound both editor action rows at phone/200%; retain nonshrinking SVGs and 44px utility targets. Use an actual-height offscreen skip link. Apply/Cancel must restore application events. Print rules make content visible and hide tools; print completion requires an actual check.

Before publication: native screenshots and interactions at 1440/768/390px, 200%/250%, every control type, actual JSON download/readback, real missing-file retry, source/edit behavior, all whole-document axe states, measured palette checks, visual UI/Unslop critique, Clean Slop/Humanizer and exact-head hosted-byte/performance evidence. CUA is the browser surface for this workspace. Spoken screen-reader use, clipboard, print and OS reduced-motion remain explicit gaps until tested. No public result or audit is claimed by this plan.
