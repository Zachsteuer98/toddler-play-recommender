# Security

## Reporting a problem

Use GitHub's private vulnerability reporting (**Security > Report a vulnerability**) if it is enabled
on this repository. Otherwise, open an issue asking for a private contact, without any details.

If you find real personal data in the repository, report it the same way and don't quote it.

Only the latest version on `main` is supported.

## Things to know

- **Model files can run code.** `.joblib` files are Python pickles. Load only files you trained
  yourself, and never one from an issue, a download or a stranger.
- **Models and logs are private data.** Predictions and tree thresholds can reveal details about a
  family's history. Both are ignored by git; keep them out of shared storage.
- **The privacy scan is a heuristic.** `toddler-play validate` finds e-mail addresses, URLs, phone
  numbers and unexpected columns. It cannot recognise names.
- The library makes no network requests and needs no credentials.
