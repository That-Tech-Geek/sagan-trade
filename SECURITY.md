# Security policy

## Reporting a vulnerability

Do not disclose vulnerabilities, credentials, API tokens, session cookies, or private user data in a public issue or pull request.

Use GitHub's private vulnerability reporting feature for this repository when available. If private reporting is not enabled, contact the maintainers through a private channel and include a concise description, impact, and reproduction details.

## Credential handling

- Keep local credentials in ignored files such as `credentials.json` or `.env`.
- Commit only redacted examples such as `credentials.json.example`.
- Treat any credential ever committed to Git or included in a published artifact as compromised.
- Rotate the credential and invalidate associated sessions or tokens before attempting repository-history cleanup.
