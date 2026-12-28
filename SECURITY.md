# Security

## Reporting a problem

Please report a vulnerability privately: **Security → Report a vulnerability** in this repository. Do not open a public issue for it, and do not attach
recordings or texts of real people. This is a project of one person; an answer usually takes a few days.

## Supported versions

The latest release and the `main` branch.

## What to expect of the product

- The server listens on the own computer. It has **no login and no encryption**; a public address needs both in front of it ([operation](docs/deployment.md#a-public-address)).
- Recordings and texts stay in memory. They are never written to a file or a log.
- Models are pinned to a commit and loaded without remote code. Packages are locked and checked for known vulnerabilities.

What was reviewed, repaired and left open: [docs/security-review.md](docs/security-review.md).
