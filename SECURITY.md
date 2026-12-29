# Security

Mimic runs on your own computer and handles invoices, so security reports are welcome.

## Reporting a problem

Please report it privately through
[GitHub security advisories](https://github.com/SamyBaouche/mimic/security/advisories/new),
not in a public issue. You will get an answer within a week.

## What Mimic is designed to do

- The dashboard listens on `127.0.0.1` only and has no sign-in: anyone who can use your
  computer can use it.
- Passwords typed during a demonstration are never recorded; they are asked at run time.
- Email passwords (IMAP) are used for one request and never saved.
- Models run locally through Ollama; invoices are not sent to any online service.

Known open hardening work is tracked with the
[`security` label](https://github.com/SamyBaouche/mimic/issues?q=is%3Aissue+label%3Asecurity).
