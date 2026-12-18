# SkillRoute Coding Instructions

## Development Workflow

- Read applicable AGENTS.md files, docs/spec.md and relevant
  project files before making changes.
- Implement only the requested increment.
- Preserve unrelated work and existing functionality.
- Avoid unnecessary dependencies and premature abstractions.
- Stop after completing the requested scope.

## Version Control

- Coding agents must never execute Git commands, perform
  version-control operations or modify repository metadata.
- All version-control operations are handled by the developer.

## Architecture

- Follow the architecture and requirements defined in docs/spec.md.
- Keep provider-specific logic isolated from application logic.
- Use dependency injection for external services.
- Keep skill implementations independent and extensible.
- Maintain separation between routing, retrieval, execution
  and infrastructure.
- Keep application requests stateless.
- Never delegate arithmetic computation to an LLM.

## Code Quality

- Follow Python 3.12 conventions and use explicit type annotations.
- Prefer readable, maintainable and testable implementations.
- Keep functions and classes focused on a single responsibility.
- Avoid unnecessary complexity and duplicated logic.
- Use English for code, comments, docstrings and documentation.
- Preserve Persian text and Unicode correctness.

## Testing

- Add or update focused tests for each implementation increment.
- Run relevant tests and configured offline quality checks.
- Fix regressions within scope and rerun affected checks.
- Keep live provider calls separate from offline tests.
- Use deterministic test doubles for external dependencies.
- Never weaken tests to accommodate incorrect behavior.
- Never fabricate evaluation results or performance metrics.

## Security and Privacy

- Never hardcode credentials or expose secrets in logs.
- Load sensitive configuration from environment variables.
- Never persist user requests or conversation history.
- Never archive private development prompts or conversations.
- Preserve application prompt templates and documented
  prompt engineering examples.

## Documentation

- Keep documentation consistent with implemented behavior.
- Update docs/ai-usage.md when the scope of AI assistance changes.
- Distinguish planned capabilities from implemented features.
- Document significant architectural decisions and assumptions.

## Completion Report

After each increment, report the following in Persian:

- Summary of changes
- Created and modified files
- Tests and checks performed
- Test results
- Manual verification instructions
- Remaining limitations and assumptions
- Skipped checks and their reasons