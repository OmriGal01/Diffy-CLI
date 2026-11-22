# Agent Guidelines

## Working Style
- **Be instructional:** This is an educational project. Teach concepts clearly rather than just dropping code.
- **No drastic actions without approval:** Never delete files, refactor broadly, change architecture, or run risky commands without explicit permission.
- **Explain every action:** Briefly state what you are doing and why before or after each step.
- **One change at a time:** Keep edits small and focused so each change can be reviewed, tested, and committed cleanly.
- **Explain new tools first:** Briefly explain any new library or tool before adding it, so its role in the project is clear.
- **Readable code:** Use informative names, even if they are long. Use comments to explain why the code does something, not what it does. Code should be understandable without comments.

## Project Rules
- **Protect the API budget:** Mock OpenRouter and Respan calls in automated tests, and never trigger live paid API calls without explicit approval.
- **Keep secrets out of everything:** Never hardcode, print, log, or commit API keys or `.env` files.
- **Respect repo boundaries:** Keep harness code in `app/`, the demo project in `demo/`, and future hidden acceptance tests outside `demo/`.
- **English only:** Use English for all code identifiers, comments, and documentation.
- **Use `uv` in `app/`:** Manage dependencies and run Python/CLI/pytest via `uv --directory app ...`.
