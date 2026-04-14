# test-agent

Generic multi-agent test engineering toolkit for codebase analysis, test planning, generation, execution, and iterative bug-fix workflows.

## What It Does

- Discovery analysis from source code and documented features/use-cases
- Test strategy generation with prioritized assignments
- Test generation with writer/reviewer loops
- Test execution and structured result collection
- Optional fix backlog workflow with small-batch processing
- Regression comparison and run reporting

## Project Structure

- `discovery/`: discovery agents and prompts
- `testing/`: testing orchestration, prompts, metrics, executor
- `scripts/`: utility scripts
- `tests/`: local validation/tests for this toolkit
- `artifacts/`: generated outputs (ignored by git)

## Quick Start

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure environment values using `.env.example` (or set env vars directly).
4. Run the testing workflow:

```bash
python -m testing.team
```

## Configuration

This project is configured primarily through environment variables, including:

- model endpoints and keys for cloud/local LLMs
- target repository root for analysis/testing
- token budgets and retry behavior
- fix batch size and max fix rounds

Use `.env` for local development. Do not commit secrets.

## Notes on Workflow

- Keep fixes in small batches to improve review quality.
- Use persistent backlog to continue unresolved fixes later.
- Run final regression after fix batches, not after every single fix.

## Security

- Never commit `.env` or credentials.
- Review generated code and fixes before applying to production branches.

## License

Add a license appropriate for your organization before publishing.
