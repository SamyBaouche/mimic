<div align="center">

# Mimic

### Any invoice in. Clean books out.

[Lire le README en français](README.fr.md)

**A local AI agent that reads your invoices and types them into your accounting software.<br/>
Show it your form once. It fills every invoice the same way, and asks you before it sends.**

[![PyPI](https://img.shields.io/pypi/v/mimic-agent?color=3776AB&label=PyPI)](https://pypi.org/project/mimic-agent/)
[![CI](https://github.com/SamyBaouche/mimic/actions/workflows/ci.yml/badge.svg)](https://github.com/SamyBaouche/mimic/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-element--matcher-FFD21E)](https://huggingface.co/SamyBaouche/mimic-element-matcher)
[![Ollama](https://img.shields.io/badge/Models-100%25%20local-000000?logo=ollama&logoColor=white)](#quickstart)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](#under-the-hood)
[![Docker](https://img.shields.io/badge/Docker-compose%20%2B%20GPU-2496ED?logo=docker&logoColor=white)](#under-the-hood)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/SamyBaouche/mimic/blob/main/LICENSE)

<img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/demo.gif" alt="Mimic: three invoices dropped, read, typed into the form by the agent's cursor, approved, then emailed for approval with the Excel file" width="880"/>

[Watch in HD](https://github.com/SamyBaouche/mimic/blob/main/docs/demo.mp4) · [Install](#quickstart) · [Guide](https://github.com/SamyBaouche/mimic/blob/main/docs/GUIDE.md) · [Results](#results) · [Under the hood](#under-the-hood)

</div>

---

## See it work

<table>
<tr>
<td width="50%"><b>1. Drop invoices</b><br/><sub>PDF, phone photo, Excel or an email from Outlook</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/home.png" alt="Start page: three invoices dropped"/></td>
<td width="50%"><b>2. Check, then send</b><br/><sub>The agent fills your form. Nothing is saved until you press Send</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/review.png" alt="The form filled by the agent, waiting for Send"/></td>
</tr>
<tr>
<td><b>3. Email it for approval</b><br/><sub>A draft with the summary, the total and the Excel file attached</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/email.png" alt="Approval email draft with the Excel file attached"/></td>
<td><b>4. One Excel file</b><br/><sub>Every invoice entered, ready for your books</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/excel.png" alt="Excel file of the invoices entered"/></td>
</tr>
<tr>
<td><b>Pick your models</b><br/><sub>Any Ollama model installed on your computer</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/settings.png" alt="Settings: choose the Ollama models"/></td>
<td><b>Model health</b><br/><sub>What you corrected, and whether new invoices look different</sub><br/><img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/screens/health.png" alt="Model health page in dark mode"/></td>
</tr>
</table>

> **Everything runs on your machine.** Invoices, screens and form data never leave it.
>
> Under the hood it is a general agent: it learns any repetitive web task from one demonstration
> and repairs itself when the interface changes. Invoices are where it starts.

## Results

<sub>Local models on a consumer PC, every result checked against what the app really saved</sub>

| | Result |
|:--|:--|
| **Real scanned receipts** (300, ICDAR 2019 SROIE) | **97.4%** of fields right |
| **Hard invoices** (two pages, French taxes, phone photos, Excel, emails) | **30/30** fully right |
| **A real app it was not built for** (stock Django admin) | **30/30** rows saved |
| **After a UI redesign** | **0% → 100%** with self-healing |
| **Flaky pages** (cookie banners, slow buttons) | **−83%** failed actions |
| **Repairing a broken button** | **8.4 s → 7.7 ms** with a fine-tuned model |

<img src="https://raw.githubusercontent.com/SamyBaouche/mimic/main/docs/robustness.svg" alt="Fields read right on degraded invoices: clean 98%, strong blur 79%, every other condition 98 to 100%" width="640"/>

<details>
<summary><b>All results</b></summary>

<sub>Local models on a consumer PC · every result checked against what the app really saved</sub>

| | Without Mimic's safeguards | With Mimic |
|:--|:--:|:--:|
| Replay of a learned task (sandbox, 50 invoices) | — | **100%** success (50/50) |
| **Real app it was not built for** (stock Django admin, 30 rows from Excel) | — | **30/30** saved correctly, **0.44 s** per row |
| After a UI redesign | **0%** | **100%** |
| Cost of a repair | — | **8.4 s** with vision → **7.7 ms** with the fine-tuned matcher |
| **Cross-app workflow** (5 supplier emails: invoice PDF → ledger → approval above 2 500 $ → reply), 7B | — | **5/5** emails done in 3 apps, approved from the dashboard |
| Reading invoice PDFs (50 docs, 3 layouts), 7B models | 76% of fields right | **100%** of documents fully right (50/50) |
| **Hard invoices** (two pages, French with TPS/TVQ, sideways phone photos, Excel, email bodies), 30 docs, 7B | — | **100%** of documents fully right (30/30), 7.1 s each |
| Same with the light 3B models (laptops without a GPU) | 6% of documents right | **98.4%** of fields right, **100%** of errors flagged |
| **Real scanned receipts** (ICDAR 2019 SROIE, 50 receipts, 7B) | 95.3% of fields right | **97.3%** of fields right (store, date, total) |
| Flaky pages (cookie banners, slow buttons, errors), 50 tasks | 29 failed actions, 42% of tasks done | **5** failed actions (**−83%**), **90%** of tasks done |
| Speed vs. always fixing the page | 3.2 s / task | **1.3 s** / task (**58% faster**), fixing 11% as many steps |

</details>

## Quickstart

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.ps1 | iex"
```

**macOS / Linux**:

```bash
curl -LsSf https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.sh | sh
```

The installer sets up uv (with its own Python), Mimic and [Ollama](https://ollama.com) (the free
app that runs the AI models on your computer), then opens Mimic. No account, no database,
nothing sent to the cloud. Already have Python? `pip install mimic-agent && mimic start`.

Then, no more terminal ([full guide](https://github.com/SamyBaouche/mimic/blob/main/docs/GUIDE.md)):

1. **Show Mimic your form** (once): press **+**, paste the address of your accounting
   software's "new bill" page, enter one invoice as usual and press Save, then **Finish**. Mimic
   stays signed in. (The demo app's form is already learned, to try Mimic at once.)
2. **Drop your invoices**: PDFs, scans, phone photos, Excel, CSV, HTML or text.
3. **Check and send**: for each invoice, Mimic shows what it read (doubtful values in orange,
   duplicates caught), its cursor fills the form, and it **waits for your OK** before Save.
4. **Hand it over**: **Download Excel** (one row per invoice) or **Email for approval** (a
   draft with the summary, the total and the Excel attached, ready to send).

Next times: `mimic start`.

## Under the hood

<sub>For engineers: models, measurements and operations. Click to open.</sub>

<details>
<summary><b>Learning from use: field checker, supplier memory, continuous learning</b></summary>

<sub>Three pieces that make Mimic better the more it is used, each one measured</sub>

| | What it does | Measured |
|:--|:--|:--|
| **Field checker** | A small model trained on Mimic's own mistakes predicts which values are wrong, says why, and decides what a person checks, instead of a fixed confidence rule. Scores are calibrated. | 300 real receipts, grouped cross-validation by receipt, same review budget: the old rule caught **34.8%** of the wrong values, XGBoost 43.5%, logistic regression **52.2%** (PR AUC 0.03 → 0.18). Logistic regression is in production (`mimic extract checker`) |
| **Supplier memory** (RAG) | Every approved invoice is kept with an embedding of its supplier. When the checker doubts a value, the document is read again with that supplier's approved invoices as worked examples. | 300 real receipts read in order, each learned only after it is read: **no measurable gain** (97.44% of fields right with and without memory; 4 values of 900 changed). The errors left on these receipts are not ones a past receipt can fix (`mimic extract receipts --memory`) |
| **Continuous learning** | Every value a person approves or corrects is a new label. Every 60, a challenger checker is trained and replaces the champion only if it catches more mistakes on the newest corrections. | Champion vs challenger on a held-out set of recent corrections, history on the Model health page |
| **Model health** | Corrections by field and supplier, mistakes caught in real use, and drift of new documents (PSI). | Live in the dashboard (pulse button) |
| **Quality gate** | Real model answers are recorded once on a GPU; CI regenerates the documents, replays the answers, and fails the build if reading gets worse. | `tests/test_quality_gate.py` on every push |

Everything is tracked in MLflow; the checker is registered as `mimic-field-checker` and the
version promoted to `production` is the one Mimic loads.

</details>

<details>
<summary><b>How sure the numbers are: confidence intervals, model comparison, robustness</b></summary>

<sub>Small benchmarks can flatter a model: every number comes with how much it could move</sub>

- **95% confidence intervals** on every benchmark (bootstrap, resampled by document, since the
  fields of one document fail together). `mimic extract eval` and `receipts` print
  `Fields right 97.4% (95% CI ...)` and save the interval with the report.
- **Model comparisons are paired**: `mimic extract compare` reads the same documents with each
  model and says whether the difference with the first one is *real* or *could be luck*.

| Same documents, same PC | Hard invoices (30) | Real receipts (50) | Size |
|:--|--:|--:|--:|
| **qwen2.5vl:7b** | **100%** of fields (100–100), 7.7 s | **97.3%** (94.7–99.3), 8.7 s | 6.0 GB |
| qwen2.5vl:3b | 94.7% (87.3–99.3), 6.1 s | 62.0% (49.3–73.3), 7.4 s | 3.2 GB |

  The 3B model is 1.3 s faster per document and **24 points worse, a real difference**. Most of
  its losses on receipts were answers that never finished (it copied the whole letterhead,
  address and registration number into "vendor" until the answer was cut off: 16 of 50). Since
  1.3.0 answers are capped by the schema, registration numbers are cleaned from supplier names,
  and a looping model gets one more try; the 3B numbers above were measured before those fixes.
- **Robustness**: `mimic extract robustness` reads the same invoices blurred, tilted, dark,
  heavily compressed, shrunk and noisy, and reports for each condition the fields read right
  and, when reading gets worse, whether Mimic still flags its mistakes.

| 20 invoices read as pictures, 7B | Fields right (95% CI) | Documents fully right | Mistakes flagged |
|:--|--:|--:|--:|
| Clean | 98.0% (95.0–100) | 90% | 0 of 2 |
| Tilted 8° | 99.0% (97.0–100) | 95% | 0 of 1 |
| Dim room (35% brightness) | 98.0% (95.0–100) | 90% | 0 of 2 |
| Chat-app JPEG (quality 8) | 98.0% (95.0–100) | 90% | 0 of 2 |
| Thumbnail (30% size) | 100.0% (100–100) | 100% | none to flag |
| Grainy scan (noise σ 35) | 98.0% (95.0–100) | 90% | 0 of 2 |
| **Out of focus (blur radius 3)** | **79.0%** (72.0–86.0) | **25%** | **71%** |

Tilt, darkness, compression, size and noise change nothing measurable. **Strong blur is the
failure mode**: digits are doubled (`INV-202600001`), 2026 becomes 2024, and the `$` is read as an
8 (`82954.54`), but 71% of those mistakes are sent to a person. The one mistake on clean pages is
a supplier name read one letter off with full confidence (`RIDEKO` for `RIDECO`): on a PDF the
text layer catches it, on a picture nothing does yet ([#7](https://github.com/SamyBaouche/mimic/issues/7)).

- **Structured output**: the models answer through a JSON schema (field names, allowed choices,
  confidence between 0 and 1); every benchmark counts the answers that still broke it.

</details>

<details>
<summary><b>Run it like a service: Docker, Prometheus, Grafana</b></summary>

```bash
docker compose up -d
```

| Service | Address | What it is |
|:--|:--|:--|
| Mimic | http://localhost:8765 | The dashboard, the demo app and a headless browser for the agent |
| Ollama | port 11434 | The models, on the NVIDIA GPU (Windows with WSL 2, or Linux) |
| Prometheus | http://localhost:9090 | Scrapes `/metrics` every 15 s |
| Grafana | http://localhost:3000 | The **Mimic** dashboard, ready on first start |

Everything listens on this computer only (the dashboard has no sign-in by design). The first
start downloads the models into a volume. Without an NVIDIA GPU, run Ollama natively and point
Mimic at it: `OLLAMA_HOST=http://host.docker.internal:11434 docker compose up -d mimic`.

The Grafana dashboard shows what a person running Mimic for a team would watch: invoices per
minute and their outcome, time per invoice (p50 / p95), values corrected by field, the share of
mistakes the checker flags in real use, drift of new documents (PSI, with the 0.1 / 0.25
thresholds), self-healed steps by strategy, and the models in use. `/metrics` works without
Docker too (`mimic start`, then http://localhost:8765/metrics).

</details>

<details>
<summary><b>How it works: agent, self-healing, failure prediction, document reading</b></summary>

```mermaid
flowchart LR
    A([Your demo]) --> B[Recorder]
    B --> C[Planner LLM<br/>values → parameters]
    C --> D[(Skill library<br/>pgvector)]
    E([Records]) --> F{You approve}
    D --> F
    F --> G[LangGraph agent<br/>locate → act → verify]
    G -. element lost .-> H[Self-healing]
    G -. before acting .-> I[Risk model]
```

| Step | What happens |
|:--|:--|
| **1. Record** | You do the task once; each field, value, label, position and screenshot is captured. |
| **2. Learn** | A local LLM turns typed values into parameters (`Vendor ← {vendor}`) and stores the skill in pgvector. |
| **3. Review** | You see exactly what will be typed and clicked: approve, edit, skip or approve all. |
| **4. Replay** | A LangGraph loop finds each element, acts, and checks the result really happened. |
| **5. Heal** | If an element is lost: reuse a past fix → match by meaning → ask a vision model. |
| **6. Predict** | Before risky actions, an XGBoost model decides if the page needs fixing first. |

### Self-healing, step by step

When the redesign renames **Save invoice** to **Record** and moves it next to two decoy buttons:

1. **Memory**: was this step already repaired on this page? Reuse the fix instantly.
2. **Matcher**: a small Hugging Face cross-encoder (MiniLM, 22M parameters) fine-tuned on
   synthetic redesigns scores every candidate in milliseconds on a CPU.
3. **Meaning**: compare the old button with every candidate using embeddings.
4. **Vision**: only if the matcher is unsure, Qwen2.5-VL sees the demo with the old button **boxed in red**, and the new
   screen with **numbered boxes**. It answers a number, never a guessed coordinate.

> **Vision proposes, the DOM verifies.** A repair is remembered only after the action worked:
> a submit must navigate, an error page counts as a failure. A wrong guess never spreads.

### Predicting failures

Real pages are flaky. Before each action Mimic checks the element (covered? disabled? on screen?
found how, with what confidence?) and an **XGBoost** model predicts the chance of failure.
Fixing the page costs time, so Mimic only does it when the risk is high: **33 of the 300 steps**
that fixing everything would touch. The trade-off, measured on the same 50 flaky tasks: fixing
every step succeeds a little more often (96% vs 90%) but is 2.4× slower (3.2 s vs 1.3 s per task).

<details>
<summary><b>How the model was evaluated (click to expand)</b></summary>
<br/>

- **No leakage:** train/test split by run, so steps of one run never appear on both sides.
- **Cost-aware threshold:** tuned on training data with F2. A missed failure costs a whole
  task; an unnecessary fix costs ~0.4 s.
- **Fair A/B test:** the three policies (never / always / predicted) replay the exact same
  seeded perturbations.
- **Honest baselines:** compared with logistic regression and hand-written rules on every
  training. On today's data (1 938 steps from 12 runs, 8.6% failures) XGBoost and logistic
  regression rank risk equally well (PR AUC 0.70 vs 0.71); logistic regression has the better F1,
  and the rule "click on a blocked element" the best F1 but a much weaker ranking (PR AUC 0.37).
  XGBoost stays the default because it learns feature interactions without hand-coding them;
  every training and A/B test is tracked in MLflow, so changing that is a measured decision.

| Model (test set: 390 steps) | ROC AUC | PR AUC | F1 |
|:--|:--:|:--:|:--:|
| XGBoost | 0.97 | 0.70 | 0.47 |
| Logistic regression | 0.97 | 0.71 | 0.54 |
| Rule: click on a blocked element | 0.71 | 0.37 | 0.55 |
| Rule: covered or disabled | 0.65 | 0.12 | 0.27 |
| Always predict failure | 0.50 | 0.07 | 0.12 |

</details>

### Reading documents

Point Mimic at a folder of invoices (PDF or photos) instead of a spreadsheet. The skill knows
which values it needs, so Qwen2.5-VL is asked for exactly those, with a confidence per field.
Values are normalised (`22/02/2026` → `2026-02-22`, `3 389,96 $` → `3389.96`, `software` →
`Software`), and anything uncertain is flagged in the plan for you to check.

```bash
mimic sandbox                                       # also writes 50 invoice PDFs, 3 layouts
mimic extract eval                                  # field-level accuracy vs ground truth
mimic run enter_invoice --docs sandbox/data/documents --limit 5
```

### Real receipts, not just generated PDFs

`mimic extract receipts --n 50` downloads real scanned shop receipts (ICDAR 2019 SROIE) and
scores the store name, the date and the total paid. Faded print, handwriting, no text layer.

- **97.3%** of fields right, 92% of receipts fully right, 8.6 s per receipt (7B models).
- The 4 remaining mismatches were checked by hand: 2 typos in the dataset's own answers, 1
  receipt that names both a shop and its owning company, 1 where the dataset expects the total
  before tax and Mimic read the total paid.
- Scans have no text layer to check a reading against, so Mimic reads them twice and flags
  disagreements. This is weaker than on digital PDFs: it sends 20% of fields to review and
  caught 1 of the 4 mismatches. `DOUBLE_CHECK_SCANS=false` halves the time.
- Real receipts also showed 163 of 626 dates in formats Mimic could not read (12-01-19,
  28 MAR 18, 20180304). All 626 now parse.

### Real apps, not just the sandbox

The sandbox was built to be hard in known ways; a real app is hard in unknown ones. So Mimic is
also tested on a **stock Django admin**, the kind of internal tool many companies run, with
markup Mimic was not designed around (labels without `for`, `<fieldset>` legends, buttons
written as `<input value="Save">`, dropdowns whose label differs from their value).

- **Every common action:** text, dates, numbers, dropdowns, radio buttons, checkboxes, file
  uploads, Enter in a search box, and flows over several pages.
- **Knows when it worked:** at the end of the demo Mimic remembers the page and the
  confirmation message ("The expense “Taxi” was added successfully."). On every replay it
  checks for the same kind of message, with the ids and values of that task.
- **Skips what the app skips:** signed in after the first task? The sign-in steps are skipped.
- **Your data as it is:** an Excel or CSV file with your own column names (`Date`, `Montant`);
  each row comes back with `done` / `failed` and the reason, and `--only-failed` retries the rest.

```bash
uv run python scripts/realapp_benchmark.py --rows 30   # starts the admin, records, replays, checks the DB
```

### Work that crosses apps: workflows

Real office work rarely stays in one app. A **workflow** chains skills that were each learned
from one demo in their own app, for every email (or every row of a spreadsheet):

```yaml
for_each:
  emails: sandbox/data/mail              # .eml files, as Outlook / Gmail export them
steps:
  - read: attachment                     # the invoice PDF, read for what enter_invoice needs
    fields_of: enter_invoice
    as: invoice
  - run: enter_invoice                   # ledger app
  - run: request_approval                # approvals app
    if: the total is over 2 500 $        # plain words, shown to you as: invoice.total > 2500
    with: { reference: "{invoice.invoice_number}", amount: "{invoice.total}" }
  - run: reply_to_supplier               # mail app
    url: /mail/{email.id}/reply
    with: { message: "We received invoice {invoice.invoice_number}." }
```

- **Conditions in plain words**, translated once by the local LLM into a rule that is checked
  (known fields only, no code) and shown before anything runs. Or write the rule yourself.
- **One plan per email** to approve: what was read (uncertain values flagged), which steps run,
  which are skipped and why, which values come from the demo.
- **Every step is verified** with the confirmation its own demo ended on; if one fails, that
  email stops there and the next one starts.
- The sandbox's WorkSuite (`/mail`, `/approvals/new`, the ledger) runs this end to end in the
  tests: 6 emails, the rule sends only the large invoices for approval, and each app is checked
  for what it really received. Document reading is measured separately (99.2% of fields).

Each skill is learned once, in its own app (with `mimic sandbox` running):

```bash
mimic record enter_invoice --url http://localhost:8001                          # fill an invoice, Save
mimic record request_approval --url http://localhost:8001/approvals/new        # pick an approver, Request
mimic record reply_to_supplier --url http://localhost:8001/mail/mail-0001/reply # type a message, Send
mimic learn recordings/enter_invoice/recording.json     # and the same for the two others
```

```bash
mimic workflow check examples/process_invoice_emails.yml
mimic workflow run examples/process_invoice_emails.yml --limit 3
mimic serve          # or pick the workflow in the dashboard (Run: Workflow)
```

In the dashboard, each email's plan is shown skill by skill: the values read from the
attachment (uncertain ones flagged), the skills a rule skips and why. Approve, skip or approve
the rest, then watch every skill run in the agent browser.


### Distilling vision into a small model

The 7B vision model repairs well but needs seconds and a GPU. The **element matcher** is a
MiniLM cross-encoder fine-tuned on thousands of synthetic redesigns ("Save invoice" vs
"Submit bill" vs decoys like "Export CSV"), built from banks of real-world synonyms.

- Every label used by the LedgerLite v2 redesign is **held out of training**, so the sandbox
  test measures generalisation, not memorisation.
- Compared with string similarity and with the same model before fine-tuning.
- If its best candidate is not clearly ahead, the vision model still decides.

The trained model is published on the Hugging Face Hub
([SamyBaouche/mimic-element-matcher](https://huggingface.co/SamyBaouche/mimic-element-matcher),
with its model card and measured results) and downloaded once on first use. To retrain it:

```bash
pip install "mimic-agent[matcher]"
mimic matcher train     # downloads MiniLM once, fine-tunes, evaluates
mimic matcher push --repo your-name/mimic-element-matcher   # optional: publish yours
```

<details>
<summary><b>Design decisions (click to expand)</b></summary>
<br/>

- **Numbered boxes instead of coordinates.** A 7B vision model was unreliable at pixel
  coordinates but robust at picking a number, and a number always maps to a real element.
- **Forced choice + confidence gating.** On a submit button a wrong pick is caught by the
  navigation check, so a best guess is safe. On a text field it would go unnoticed, so the
  model must be at least 60% confident.
- **Give up after 3 failed repairs** on the same step, so a broken page does not keep
  paying for model calls.
- **Mapping by meaning.** The data says `total`, the skill says `total_amount`, the screen
  says `Total amount`: all three are understood, by you and by the agent.

</details>

### Experiments and model versions (MLflow)

Every training run and every benchmark is tracked with **MLflow**: parameters, metrics and
files, next to your skills (`~/.mimic/mlflow.db`) or on your own MLflow server
(`MLFLOW_TRACKING_URI`). Each trained model becomes a new **registered version**; Mimic
loads the one behind the `production` alias, so a retrained model is compared first and used
only once you promote it.

```bash
pip install "mimic-agent[mlflow]"
mimic risk train                 # tracked, registered as mimic-risk-model v2
mimic risk evaluate              # A/B test of the new version, tracked too
mimic models                     # versions side by side, which one is in production
mimic models promote risk 2      # Mimic uses v2 from the next run
mimic models ui                  # browse every run in the MLflow UI
```

| Experiment | What is logged |
|:--|:--|
| `mimic-risk` | XGBoost and its baselines (ROC AUC, PR AUC, precision, recall, F1), the A/B test |
| `mimic-matcher` | Fine-tuning settings, loss, top-1 accuracy before / after, on held-out labels |
| `mimic-extraction` | Document and receipt benchmarks per vision model and profile, every mistake |

The first version of a model goes to production by itself; without MLflow (or with
`MIMIC_TRACKING=off`) nothing is logged and the models in `./models` are used as before.

</details>

<details>
<summary><b>For developers: install from source, commands, configuration</b></summary>

```bash
mimic doctor --pull   # picks the models for your machine, downloads them, checks everything else
```

Mimic picks its local models from your hardware: **7B models** with a GPU or 16 GB+ of RAM,
**3B models** ("light") on smaller laptops. Force one with `MIMIC_PROFILE=standard` or
`MIMIC_PROFILE=light`. To use other Ollama models, pick them in the dashboard
(Settings > Models), or compare them first on the same benchmark:

```bash
mimic extract compare --models qwen2.5vl:7b,qwen2.5vl:3b,gemma3:4b
```

Try it on the demo app (a small accounts-payable tool) in a second terminal:

```bash
mimic sandbox       # http://localhost:8001, plus 50 demo invoices and PDFs in ./sandbox/data
```

Then **teach, learn, run**:

```bash
mimic record enter_invoice --url http://localhost:8001   # do the task once in the browser
mimic learn recordings/enter_invoice/recording.json     # turn it into a skill
mimic run enter_invoice --limit 5 --show                 # watch it repeat the task
mimic run enter_invoice --layout v2                      # survive a redesign
mimic serve                                              # or drive it from the live dashboard
```

**Passwords are never recorded.** If a demo types into a password-like field, the value stays in
the browser and the skill gets a secret parameter. Give it for the session:
`MIMIC_SECRET_PASSWORD=...` (PowerShell: `$env:MIMIC_SECRET_PASSWORD="..."`).

<details>
<summary><b>Install from source, optional extras (click to expand)</b></summary>
<br/>

```bash
git clone https://github.com/SamyBaouche/mimic.git && cd mimic
uv sync && uv run playwright install chromium
uv run mimic doctor
uv run pytest
```

| Extra | Adds |
|:--|:--|
| `mimic-agent[ml]` | XGBoost failure-risk model (`mimic risk ...`, `--risk-policy predicted`). On macOS: `brew install libomp` |
| `mimic-agent[matcher]` | Fine-tuned Hugging Face element matcher (`mimic matcher train`) |
| `mimic-agent[postgres]` | Postgres + pgvector storage (`DATABASE_URL=postgresql://...`, `docker compose --profile postgres up -d db`) |
| `mimic-agent[all]` | Everything above |

</details>

<details>
<summary><b>All commands (click to expand)</b></summary>
<br/>

| Command | What it does |
|:--|:--|
| `mimic doctor [--pull]` | Check hardware, browser, local models, storage; `--pull` downloads missing models |
| `mimic sandbox [--port 8001]` | Start the demo app and write demo invoices and PDFs |
| `mimic record NAME --url URL` | Record one demonstration |
| `mimic learn PATH` | Turn a recording into a reusable skill |
| `mimic skills` · `show N` · `search "TEXT"` · `delete N` | Manage the skill library |
| `mimic skills edit N` | Change a skill without recording it again: `--fix input=value`, `--remove STEP`, `--input STEP=name`, `--rename old=new` (or interactive) |
| `mimic skills export N` · `import FILE` | Share a skill as a .json file; undo an edit from its automatic backup |
| `mimic run N --data FILE.xlsx` | Replay on every row of an Excel / CSV / JSON file, with plan review |
| `--only-failed` · `--results out.xlsx` | Retry only the rows not done · choose where results go |
| `--yes` | Skip the review (trusted skills only) |
| `--confirm-submit --show` | Fill the form, then ask before pressing submit |
| `--layout v2` · `--no-heal` · `--debug` | Redesigned UI · baseline · show healing decisions |
| `--chaos 0.4 --risk-policy predicted` | Flaky pages, fix only the risky steps |
| `--docs FOLDER` | Read the inputs from PDFs / photos instead of a data file |
| `mimic workflow check` · `run FILE.yml` | Chain skills across apps for every email / row, with conditions |
| `mimic serve [--port 8765]` | Live dashboard: run a skill or a workflow, approve from the browser |
| `mimic run SKILL --show --cursor` | Watch a mouse pointer move to each field and fill it in |
| `mimic read FILE` · `mimic extract eval` | Extract one document · measure extraction accuracy |
| `mimic extract receipts --n 50` | Benchmark on real scanned receipts (ICDAR 2019 SROIE) |
| `mimic extract compare --models A,B` | Same benchmark on several Ollama models, side by side |
| `mimic extract checker` | Train the field checker on the labelled rows the benchmarks collected |
| `mimic extract robustness` | Same invoices blurred, tilted, dark, compressed, shrunk, noisy |
| `mimic risk collect` · `train` · `evaluate` | Telemetry, XGBoost, A/B test |
| `mimic matcher train` · `evaluate` · `push` | Fine-tune, measure, publish the Hugging Face element matcher |
| `mimic models` · `promote KIND N` · `ui` | Tracked versions (MLflow), the one in production, the UI |

</details>

<details>
<summary><b>The sandbox: LedgerLite (click to expand)</b></summary>
<br/>

A small accounts-payable app used to train and grade the agent.

| URL | What you get |
|:--|:--|
| `/?layout=v1` | Original interface |
| `/?layout=v2` | Redesign: fields reordered, button renamed and moved, decoy buttons, new ids |
| `/?chaos=0.4&seed=1` | Reproducible flakiness: cookie banner, slow buttons, renamed labels, HTTP 500 |
| `/login` | Sign-in page (user `demo`, password `ledger-demo-2026`) to try secret fields |
| `/mail` · `/approvals/new` · `/expenses/new` | WorkSuite: supplier emails with PDFs, approvals, 2-page expense reports |
| `/api/entries` | What was really recorded, used to grade the agent |

</details>

</details>

<details>
<summary><b>Built with</b></summary>

| Layer | Tools |
|:--|:--|
| Agent | LangGraph · Playwright |
| Models (local) | Ollama · Qwen2.5 · Qwen2.5-VL · nomic-embed-text |
| Fine-tuning | Hugging Face Transformers · PyTorch · MiniLM cross-encoder |
| Memory & data | SQLite (default) · PostgreSQL + pgvector |
| Machine learning | XGBoost · scikit-learn · MLflow (tracking, model registry) · bootstrap CIs |
| Operations | Docker · Docker Compose (NVIDIA GPU) · Prometheus · Grafana |
| Dashboard & CLI | FastAPI · WebSocket · Chrome DevTools Protocol screencast · `mimic` CLI |
| Quality | pytest (343 tests on Linux, Windows, macOS) · Ruff · GitHub Actions · Docker build in CI |

</details>

## Contributing

Mimic is open to contributions of every size. Start with a
[good first issue](https://github.com/SamyBaouche/mimic/issues?q=is%3Aopen+label%3A%22good+first+issue%22),
read [CONTRIBUTING.md](https://github.com/SamyBaouche/mimic/blob/main/CONTRIBUTING.md), and
open an issue if Mimic fails on one of your (fake) invoices: that is the most useful report.
If Mimic saves you time, a star helps other people find it.

## Roadmap

- [ ] v1.4: fine-tune the vision model with QLoRA ([#4](https://github.com/SamyBaouche/mimic/issues/4)), retrain on drift ([#5](https://github.com/SamyBaouche/mimic/issues/5)),
      alerts ([#6](https://github.com/SamyBaouche/mimic/issues/6)), QuickBooks and Xero ([#8](https://github.com/SamyBaouche/mimic/issues/8)), Gmail sign-in ([#9](https://github.com/SamyBaouche/mimic/issues/9))
- [ ] v2.0: learn from a screen recording ([#10](https://github.com/SamyBaouche/mimic/issues/10)), desktop apps ([#11](https://github.com/SamyBaouche/mimic/issues/11)), teams with
      sign-in and a Helm chart ([#12](https://github.com/SamyBaouche/mimic/issues/12))

All planned work: [milestones](https://github.com/SamyBaouche/mimic/milestones).

<details>
<summary><b>Done so far</b></summary>

- [x] Learn from one demonstration · replay · plan review
- [x] Self-healing with memory, embeddings and vision
- [x] XGBoost failure risk model with fair A/B evaluation
- [x] Fine-tuned Hugging Face element matcher (vision only when unsure)
- [x] Read inputs from documents (PDF, photos) with per-field confidence
- [x] Live dashboard: streamed agent browser, approve / edit / skip / pause from the page
- [x] `pip install mimic-agent`, a `mimic` CLI, `mimic doctor`, SQLite by default
- [x] Passwords never recorded: secret fields become run-time parameters
- [x] Checkboxes, radio buttons, Enter, uploads, multi-page flows; tested on a real Django admin
- [x] Success learned from the demo's confirmation; Excel / CSV in, results file out
- [x] WorkSuite: mailbox + approvals apps, workflows across apps with plain-words conditions
- [x] Workflows in the dashboard: start one, approve each email's plan, watch every skill run
- [x] MLflow: every training and benchmark tracked, models versioned, `production` alias loaded
- [x] v1.0: one install, every result above measured and reproducible
- [x] v1.1: one-command installer, new dashboard, teach from the page, stay signed in, visible
      cursor, duplicate check, Excel + approval email + audit log, hard invoices 30/30
- [x] v1.2: supplier memory (retrieval of past approved invoices), a field checker trained on
      Mimic's own mistakes, a CI quality gate on recorded model answers, invoices from email,
      model choice and comparison, continuous learning (champion/challenger), Model health
- [x] v1.3: confidence intervals and paired model comparisons, robustness benchmark, schema
      checks, Docker Compose with the GPU, Prometheus metrics and a Grafana dashboard

</details>

<details>
<summary><b>Limitations</b></summary>

- **Web apps only** for now, learned from **live demonstrations** (not videos yet).
- A skill **repeats one path**. Decisions ("if the amount is over 5 000 $, send for approval")
  are written in a workflow, in plain words or as a rule; they are not guessed from demos.
- A field you **leave at its default** during the demo is not learned: change it once if
  other tasks need another value.
- **Captchas and two-factor codes** are not bypassed, by design: you sign in once while
  teaching, and Mimic keeps that session until it expires.
- **Reading is not perfect**: crumpled or dark photos, handwriting and unusual languages are
  read less well. Doubtful values are flagged and nothing is sent without your OK.
- The installer and the dashboard are tested on Windows and Linux; macOS is expected to work
  (Ollama and Playwright support it) but is less tested.
- Measured on a sandbox and on a stock Django admin. Every new app will bring new surprises:
  that is exactly where [contributions](https://github.com/SamyBaouche/mimic/blob/main/CONTRIBUTING.md) help most.

---

<div align="center">

**Found a task Mimic should handle?** [Open an issue](https://github.com/SamyBaouche/mimic/issues/new/choose) · [Contribute](https://github.com/SamyBaouche/mimic/blob/main/CONTRIBUTING.md)

MIT © 2026 [Samy Baouche](https://www.linkedin.com/in/samybaouche)

</div>

</details>
