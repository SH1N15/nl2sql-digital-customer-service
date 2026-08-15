# Security Policy

## Supported version

Security fixes target the latest release on the `main` branch.

## Deployment boundaries

- Never commit `.env`, API keys, downloaded model snapshots, production
  catalogs, customer records, cloud logs, traces, or PID files.
- The Qwen2.5 and Qwen3.5 vLLM endpoints bind to loopback by default.
- The Web Agent has no built-in user authentication. Public or shared
  deployment must place it behind an authenticated reverse proxy or gateway.
- Catalog updates create local backups that may contain the imported data.
  Protect and rotate those backups according to the data's sensitivity.
- Review generated SQL and trace retention settings before connecting the
  application to a non-demo catalog.

## Reporting a vulnerability

Use the repository's GitHub private vulnerability reporting channel. Do not
open a public issue containing credentials, private data, or an exploitable
proof of concept.
