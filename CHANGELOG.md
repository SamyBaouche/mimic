# Changelog

All notable changes to Mimic. Versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

- Long invoices: Ollama gets an 8192-token context (`OLLAMA_NUM_CTX`); two pages no longer
  overflow the default 4096.
- Spreadsheets and email bodies are read by the text model, not the vision model; categories
  are chosen from the line items and the seller.
- Vendor names drop a trailing desk ("Hydro Services billing team" -> "Hydro Services").

- `mimic extract eval` starts the demo app itself to read the form's choices, keeps going when
  one document cannot be read (listed in `documents_failed`), and stacks the pages of a long
  invoice into one picture for vision models that take a single image.
- Ollama errors now say why (for example a model that is not pulled) instead of a bare 400.

- Duplicate check: an invoice already entered (same form, vendor and number) is flagged before
  it is entered again; the CLI skips it, the dashboard asks. Kept in `~/.mimic/entered.jsonl`.
- A text field that is not printed on the document is left empty for you to type, instead of
  a value the model made up.
- Approve never sends a plan with an empty value: Mimic asks for it.
- `mimic start` falls back to the built-in database when Postgres is not answering.
- Dashboard: light and dark mode, green, shorter text; the Form list remembers the last form.

### Added
- `mimic start`: one command for everyone. It checks the computer, explains how to get Ollama
  if it is missing, downloads the models the first time, starts the demo app with its invoice
  form already learned, and opens the dashboard.
- Teach a form from the dashboard: "Teach a new form", give the page address, fill one invoice
  in the window that opens, press Finish; each step shows up live and the skill is learned.
- A simpler dashboard: Form, Teach a new form, the invoices ready, Start. Every other setting is
  under "Advanced", and "Ask before sending" is on by default.
- Drop invoices on the dashboard (or choose files): they are saved in `~/.mimic/inbox/`, read
  one by one, typed into the form by the agent's cursor, and each form waits for your OK
  ("Submit and continue" or "Don't submit") before anything is sent.
- Invoices in more shapes: long PDFs (the first two pages and the last, where totals are),
  phone photos stored sideways (EXIF orientation applied), spreadsheets (.xlsx, .csv), HTML and
  plain-text invoices, and emails with no attachment (the body is read instead). The attachment
  read is the invoice, not the signature logo.
- The final total: when the model copies the subtotal or a tax line (GST/TPS, QST/TVQ, HST,
  VAT), the amount on the document's "Total" line is used instead and the field is flagged.
  "Total incl. GST" counts as a total, "excluding GST" does not.
- A harder benchmark set, generated with the sandbox in `sandbox/data/documents-hard`: two-page
  invoices, French invoices with TPS/TVQ, sideways photos, spreadsheets and email bodies
  (`mimic extract eval --docs sandbox/data/documents-hard`, results by layout).
- A visible mouse cursor: with `mimic run --cursor`, `mimic workflow run --cursor`,
  `MIMIC_CURSOR=true` or "Show cursor" in the dashboard (on by default there), a pointer glides
  to each field, ripples on clicks and types text a few letters at a time, so you can follow
  what the agent does. It is an overlay that never takes the clicks; runs are slower with it
  (about 3.5 s instead of 0.2 s per invoice on the sandbox), so benchmarks leave it off.

### Changed
- MLflow telemetry is turned off by default: nothing leaves the machine.

## [1.0.0] - 2026-11-21

The first complete version: learn a task from one demo, run it on spreadsheets or documents,
chain skills across apps, approve everything from a live dashboard, and track every model
with MLflow. Every number in the README comes from a measured run; the failure-risk results
were measured again for this release.

### Changed
- Failure-risk model retrained on 1 938 steps (12 runs) and tested again on 50 flaky tasks:
  83% fewer failed actions than no mitigation, 58% faster than fixing every step, 90% of
  tasks done (96% when every step is fixed). The README shows these numbers, not the old ones.

### Added
- MLflow tracking and model registry (`pip install "mimic-agent[mlflow]"`): `mimic risk train`,
  `mimic risk evaluate`, `mimic matcher train`, `mimic extract eval` and `mimic extract receipts`
  log their parameters, metrics and files; trained models are registered as versions and Mimic
  loads the one with the `production` alias (the first version is promoted by itself).
  `mimic models` lists versions with their metrics, `mimic models promote KIND N` switches,
  `mimic models ui` opens the MLflow UI. Runs live in `~/.mimic/mlflow.db` or on any server
  (`MLFLOW_TRACKING_URI`); `MIMIC_TRACKING=off` turns it off. `mimic doctor` shows it.
- Workflows in the dashboard: choose "Run: Workflow" to start any workflow file found in the
  current folder, `workflows/` or `examples/`. Each email's plan is shown skill by skill (values
  read, flags, skills skipped by a rule and why); approve, skip, approve the rest, pause or stop
  from the page, and every skill's steps are streamed live. `GET /api/workflows` lists them.
- `mimic extract receipts --n N`: benchmark on real scanned receipts (ICDAR 2019 SROIE,
  downloaded at run time), scoring store name, date and total, with every mistake in a CSV.
  On 50 receipts with 7B models: 95.3% of fields right before this release, 97.3% after.
- Scans and photos (no text layer to check against) are read twice, worded differently and at
  another resolution; fields where the two readings disagree are flagged for review
  (`DOUBLE_CHECK_SCANS=false` to turn it off).
- Dates as printed on real receipts: two-digit years (12-01-19), month names in English and
  French (28 MAR 18, 15 janv. 2026), compact dates (20180304). 626 of 626 SROIE dates now parse,
  up from 463.
- `mimic skills edit`: fix a value, remove a step, turn a step into an input, rename inputs,
  change the description, interactively or with flags; every edit is checked, and the previous
  version is backed up. `mimic skills export` / `import` to share a skill or undo an edit.
- Model profiles picked from the hardware: 7B models with a GPU or 16 GB+ of RAM, 3B models
  ("light") otherwise; `MIMIC_PROFILE=auto|standard|light`.
- `mimic doctor` shows the hardware and the profile it chose, warns when models are too large
  for the machine, and `mimic doctor --pull` downloads the missing models.
- Document reading: labels printed before identifiers ("No.", "Ref #", "Facture n°") are
  removed; an identifier misread by a digit is repaired from the PDF's own text when exactly one
  printed token matches. Measured on the 50 demo invoices: 7B models 99.2% of fields right
  (96% of documents), 3B models 98.4% (92%, up from 6%), every error flagged in both cases.

### Fixed
- A workflow whose app is not running now stops at once with "Nothing answers at …, start the
  app first", instead of failing on every email; the dashboard shows the run's notes (rules,
  dropdown choices that could not be read).
- Workflows with a skill learned before 0.3 (no start address saved) stopped on "Cannot
  navigate to invalid URL"; they now start on the sandbox, like `mimic run`. The dropdown
  choices of such skills are read from the live app, so a document's text is matched to a real
  choice instead of being typed as free text.
- `mimic workflow check` (and starting a workflow from the dashboard) now refuses a workflow
  whose `with:` gives an input the skill does not have, or uses a `{field}` nothing provides,
  and says how to fix it (`mimic skills edit SKILL --rename OLD=NEW`, or the closest field).
  Before, every email failed at run time.
- `mimic record` says to start the app first instead of a long traceback when nothing answers.
- A one-character demo value (for example "X") was kept as literal text in the learned
  confirmation, so a replay whose value was different failed its check. Short demo values now
  match any word in their place.
- The dashboard showed step results against the wrong row when a skill's steps were not
  numbered from 0.
- An identifier read with a missing digit passed the PDF text check because it was part of a
  longer printed number; the check now needs the whole word.
- `mimic doctor` says when VISION_MODEL / PLANNER_MODEL in .env override the chosen profile.
- `mimic extract eval` warns clearly when dropdown choices cannot be read from the app.

## [0.3.0] - 2026-11-20

### Added
- WorkSuite sandbox: a mailbox (supplier emails with invoice PDFs, replies) and an approvals app.
- Workflows (`mimic workflow check | run`): chain skills across apps for every email or row;
  read attachments; `if:` conditions in plain words, translated into checked rules; one plan
  per email; every step verified with its own confirmation.
- Messages with email addresses or links are recognised as varying in success signals.
- New actions: checkboxes, radio buttons, Enter in a field, file uploads, multi-page flows.
- Success signal learned from the end of the demo (final page + confirmation message); runs are
  graded with it on any site.
- Excel / CSV input with your own column names; a results file per run; `--only-failed` retries.
- Steps on pages the app skips (already signed in) are skipped.
- Real-app test and benchmark on a stock Django admin: 30/30 rows saved correctly.
- The fine-tuned element matcher is published on the Hugging Face Hub and downloaded on first
  use; `mimic matcher push` publishes your own, with a model card.
- CI on Linux, Windows and macOS; releases published to PyPI by GitHub Actions.

### Fixed
- Labels without `for`, fields named by a `<fieldset>` legend, buttons written as
  `<input value="Save">`, dropdowns whose label differs from their value.

## [0.2.0] - 2026-11-19

### Added
- `pip install mimic-agent` and a single `mimic` command, with `mimic doctor`.
- SQLite storage by default (no Docker); Postgres + pgvector as an option.
- Passwords and other secret fields are never recorded.
- Live dashboard (`mimic serve`): streamed agent browser, approve / edit / skip / pause.

## [0.1.0] - 2026-11-17

### Added
- Learn a web task from one demonstration, replay it on a batch, review each plan.
- Self-healing with memory, embeddings, a fine-tuned matcher and a vision model.
- XGBoost failure-risk model; reading inputs from invoice PDFs.
