# Mimic in 5 minutes

Mimic reads your invoices and types them into your accounting software for you. You check each one, it sends. Everything runs on your computer: your invoices never leave it.

## 1. Install (once)

**Windows**: open PowerShell (Windows key, type `PowerShell`, Enter) and paste:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.ps1 | iex"
```

**Mac or Linux**: open Terminal and paste:

```sh
curl -LsSf https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.sh | sh
```

The first time takes 10 to 20 minutes: it downloads the AI models (a few GB). Mimic then opens in your browser at `http://localhost:8765`.

Next times, just type `mimic start`.

## 2. Show Mimic your form (once per form)

1. Click **+** at the top right.
2. Give it a name (for example `enter_bill`) and paste the address of the page where you enter a bill in your accounting software.
3. Click **Open the form**. A browser window opens: sign in if asked, fill **one** invoice as you normally do and save it.
4. Click **Finish**. Mimic has learned the form, and stays signed in for next time.

## 3. Every day

1. Choose your form at the top, if you have more than one.
2. Drop your invoices in the big box: PDF, scan, phone photo, Excel, or emails dragged from
   Outlook. Or click **Get invoices from my email** (Gmail: use an
   [app password](https://myaccount.google.com/apppasswords), not your usual password).
3. Click **Start**.
4. For each invoice, Mimic shows what it read on the right. Fix any value by typing in it. A value in orange is missing or unsure: check it.
5. Click **Fill the form**: you see the cursor fill it in the app. Then **Send**, or **Don't send**.

Mimic warns you when an invoice was already entered, so you never pay twice.

## 4. When it is done

- **Download Excel**: one row per invoice, with what was entered and what you corrected.
- **Email for approval**: opens a ready email in Outlook or Mail, with the summary, the total and the Excel file attached. Add your manager and send.

Every decision is also kept in an audit log on your computer (`.mimic/audit.jsonl` in your user folder).

## Good to know

- **What it reads well**: digital PDFs, Excel, emails, French and English invoices with GST/QST, multi-page invoices, phone photos taken straight on.
- **What to check closely**: crumpled or dark photos, handwriting, unusual languages. Mimic marks what it is unsure of, and never sends without your OK.
- **Sign out, rename or delete a form**: the settings button (the sliders, top right).
- **It learns**: every invoice you approve teaches Mimic how that supplier writes its invoices,
  so the next one from the same supplier is read better.
- **Each correction counts**: when you fix a value, Mimic learns which readings to doubt. It
  updates itself in the background and keeps the new version only if it is better.
- **How it is doing**: the pulse button (top right) shows what you corrected most and whether
  new invoices look different from what it knows.
- **Other models**: Settings > Models lists the models installed on your computer. A smaller
  one is faster on a laptop, a bigger one reads better.
- **Dark mode**: the sun or moon at the top right.

## If something does not work

| You see | Do this |
|---|---|
| "Mimic needs Ollama" | Open the Ollama app (Windows key, type `Ollama`), then `mimic start` again |
| "No form yet" | Teach your form with **+** (step 2) |
| A value is wrong every time for one supplier | Correct it, and tell us: open an issue on GitHub |
| The page looks old after an update | Press **Ctrl+F5** |
