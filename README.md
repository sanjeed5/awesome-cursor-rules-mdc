# MDC Rules Generator

Made by [Sanjeed](https://sanjeedm.com). The story behind it: [Awesome Cursor Rules MDC](https://sanjeedm.com/awesome-cursor-rules-mdc).

> **Disclaimer:** This project is not officially associated with or endorsed by Cursor. It is a community-driven initiative to enhance the Cursor experience.

This project generates Cursor MDC (Markdown Cursor) rule files from a structured JSON file containing library information. It uses Exa for semantic search and LLM (Gemini) for content generation.

[![Star History Chart](https://api.star-history.com/svg?repos=sanjeed5/awesome-cursor-rules-mdc&type=Date)](https://www.star-history.com/#sanjeed5/awesome-cursor-rules-mdc&Date)

## Official Skills

If a project publishes its own agent skills, use those first. Most are maintained by the people who build the tool. Our rules for these tools are being phased out.

- **Frontend and mobile:** [Angular](https://github.com/angular/skills), [React (by Vercel)](https://github.com/vercel-labs/agent-skills), [React Router and Remix](https://github.com/remix-run/react-router), [Svelte](https://github.com/sveltejs/ai-tools), [Redux](https://github.com/reduxjs/redux-toolkit), [Apollo Client and GraphQL operations](https://github.com/apollographql/skills), [shadcn/ui](https://github.com/shadcn-ui/ui), [Magic UI](https://github.com/magicuidesign/magicui), [Material UI](https://github.com/mui/material-ui), [Ant Design](https://github.com/ant-design/antd-skill), [Chakra UI](https://github.com/chakra-ui/chakra-ui), [Expo](https://github.com/expo/skills), [Flutter](https://github.com/flutter/agent-plugins), [Android and Jetpack Compose](https://github.com/android/skills)
- **Backend and data:** [FastAPI](https://github.com/fastapi/fastapi), [Typer](https://github.com/fastapi/typer), [uv, Ruff and ty (Astral)](https://github.com/astral-sh/agent-plugins), [Laravel](https://github.com/laravel/boost), [tRPC](https://trpc.io/docs/skills), [Prisma](https://github.com/prisma/skills), [Supabase](https://github.com/supabase/agent-skills), [Firebase](https://github.com/firebase/agent-skills), [MongoDB](https://github.com/mongodb/agent-skills), [Redis](https://github.com/redis/agent-skills), [Elasticsearch](https://github.com/elastic/agent-skills), [Neo4j](https://github.com/neo4j/agent-skills), [Databricks](https://github.com/databricks/databricks-agent-skills), [Snowflake](https://github.com/Snowflake-Labs/snowflake-ai-kit), [Deno](https://github.com/denoland/skills)
- **Cloud and infrastructure:** [AWS](https://github.com/aws/agent-toolkit-for-aws), [AWS Lambda and Amplify](https://github.com/awslabs/agent-plugins), [Azure](https://github.com/microsoft/azure-skills), [Google Cloud](https://github.com/google/skills), [Cloudflare](https://github.com/cloudflare/skills), [Netlify](https://github.com/netlify/context-and-tools), [Railway](https://github.com/railwayapp/railway-skills), [Docker](https://github.com/docker/skills), [Terraform](https://github.com/hashicorp/agent-skills), [Grafana](https://github.com/grafana/skills), [Datadog](https://github.com/datadog-labs/agent-skills), [Sentry](https://github.com/getsentry/agent-plugin)
- **AI:** [Anthropic](https://github.com/anthropics/skills), [Hugging Face](https://github.com/huggingface/skills), [LangChain and LangGraph](https://github.com/langchain-ai/langchain-skills), [CrewAI](https://github.com/crewAIInc/skills), [Modal](https://github.com/modal-labs/modal-client)
- **Auth, payments, testing and other:** [Auth0](https://github.com/auth0/agent-skills), [Clerk](https://github.com/clerk/skills), [Stripe](https://github.com/stripe/ai), [Cypress](https://github.com/cypress-io/ai-toolkit), [Playwright](https://github.com/microsoft/playwright-cli), [Unity](https://github.com/Unity-Technologies/skills), [Hardhat](https://github.com/NomicFoundation/hardhat), [Solidity (OpenZeppelin)](https://github.com/OpenZeppelin/openzeppelin-skills)

Some of these skills live inside a larger repository, so check its README for install steps. Links last checked in December 2026.

## Our Skills

For popular tools without a full official skill, we write our own. Each one names the versions it covers, and its examples were run or linted before release.

| Skill | Covers |
|---|---|
| [python](skills/python/SKILL.md) | Project setup, typing, uv, Ruff, mypy and pytest |
| [django](skills/django/SKILL.md) | Models, queries, migrations, async, tasks and Django REST Framework |
| [sqlalchemy](skills/sqlalchemy/SKILL.md) | SQLAlchemy 2.x models, queries and sessions, sync and async |
| [pytorch](skills/pytorch/SKILL.md) | Training loops, data loading, mixed precision, checkpoints and export |
| [github-actions](skills/github-actions/SKILL.md) | Secure workflows, permissions, pinning, caching and deploys |
| [tanstack-query](skills/tanstack-query/SKILL.md) | TanStack Query v5 in React |
| [quarkus](skills/quarkus/SKILL.md) | REST, CDI, Panache, configuration and tests |

Install one with the [skills CLI](https://github.com/vercel-labs/skills), which supports Cursor, Claude Code, Codex and other agents:

```bash
npx skills add sanjeed5/awesome-cursor-rules-mdc --skill python
```

## Reviewed Community Skills

These are made by other people. We read every file, ran a security scanner, and link to the exact commit we reviewed. Newer versions haven't been reviewed.

| Tool | Skill | Good to know |
|---|---|---|
| Rust | [rust-best-practices](https://github.com/apollographql/skills/tree/7bb6475737811c4e20d6cee177d582b091ad44e0/skills/rust-best-practices) | Some snippets don't compile as written. Light on async. |
| Go | [golang-code-style, golang-concurrency, golang-error-handling and golang-testing](https://github.com/samber/cc-skills-golang/tree/545e9d9aaf00df6a5ac8ff6c7bb3f977a6621bbf/skills) | Recommends the author's own libraries. Audits may start several sub-agents. |
| PostgreSQL | [supabase-postgres-best-practices](https://github.com/supabase/agent-skills/tree/c9be0e931b7930f7d02126d04774d904c381e7d7/skills/supabase-postgres-best-practices) | The row-level security helper example needs `GRANT EXECUTE` to work. PostgreSQL 18 has `uuidv7()` built in. |
| Spring Boot | [java-springboot](https://github.com/github/awesome-copilot/tree/72b50b3a8e3730d0d4f715cb8202740894414f74/skills/java-springboot) | Covers Boot 3 and 4. |
| Vue | [vue-best-practices](https://github.com/vuejs-ai/skills/tree/198f0cd8f7f9c0a3d9b566ccc16de6677519ee78/skills/vue-best-practices) | Opinionated: Composition API, and `shallowRef` for simple values. |
| Vite | [vite](https://github.com/antfu/skills/tree/33347c73b1227a4e15ee653fc4d617ac2e820b86/skills/vite) | Written for Vite 8. |
| Vitest | [vitest](https://github.com/antfu/skills/tree/33347c73b1227a4e15ee653fc4d617ac2e820b86/skills/vitest) | Written for Vitest 5. Ignore `provider: 'playwright'` and `vitest typecheck`, which no longer work. |

To install the reviewed version, put the commit after `#`:

```bash
npx skills add apollographql/skills#7bb6475737811c4e20d6cee177d582b091ad44e0 --skill rust-best-practices
npx skills add samber/cc-skills-golang#545e9d9aaf00df6a5ac8ff6c7bb3f977a6621bbf --skill golang-code-style golang-concurrency golang-error-handling golang-testing
npx skills add supabase/agent-skills#c9be0e931b7930f7d02126d04774d904c381e7d7 --skill supabase-postgres-best-practices
npx skills add github/awesome-copilot#72b50b3a8e3730d0d4f715cb8202740894414f74 --skill java-springboot
npx skills add vuejs-ai/skills#198f0cd8f7f9c0a3d9b566ccc16de6677519ee78 --skill vue-best-practices
npx skills add antfu/skills#33347c73b1227a4e15ee653fc4d617ac2e820b86 --skill vite vitest
```

## Features

- Generates comprehensive MDC rule files for libraries
- Uses Exa for semantic web search to gather best practices
- Leverages LLM to create detailed, structured content
- Supports parallel processing for efficiency
- Tracks progress to allow resuming interrupted runs
- Smart retry system that focuses on failed libraries by default

## Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) for dependency management
- API keys for:
  - Exa (for semantic search)
  - LLM provider (Gemini, OpenAI, or Anthropic)

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/sanjeed5/awesome-cursor-rules-mdc.git
   cd awesome-cursor-rules-mdc
   ```

2. Install dependencies using uv:
   ```bash
   uv sync
   ```

3. Set up environment variables:
   Create a `.env` file in the project root with your API keys (see `.env.example`):
   ```
   EXA_API_KEY=your_exa_api_key
   GEMINI_API_KEY=your_google_gemini_api_key  # For Gemini
   # Or use one of these depending on your LLM choice:
   # OPENAI_API_KEY=your_openai_api_key
   # ANTHROPIC_API_KEY=your_anthropic_api_key
   ```

## Usage

Run the generator script with:

```bash
uv run src/generate_mdc_files.py
```

By default, the script processes new libraries and any that failed in previous runs.

### Command-line Options

- `--test`: Run in test mode (process only one library)
- `--tag TAG`: Process only libraries with a specific tag
- `--library LIBRARY`: Process only a specific library
- `--output OUTPUT_DIR`: Specify output directory for MDC files
- `--verbose`: Enable verbose logging
- `--workers N`: Set number of parallel workers
- `--rate-limit N`: Set API rate limit calls per minute
- `--regenerate-all`: Process all libraries, including previously completed ones
- `--refresh-exa`: Ignore cached Exa results and fetch fresh ones

### Examples

```bash
# Process new and failed libraries (default behavior)
uv run src/generate_mdc_files.py

# Regenerate all libraries
uv run src/generate_mdc_files.py --regenerate-all

# Process only Python libraries
uv run src/generate_mdc_files.py --tag python

# Process a specific library
uv run src/generate_mdc_files.py --library react
```

## Adding New Rules

This catalog covers widely used languages, frameworks, libraries and platforms. We don't add product promotion, links to other rule collections, general agent workflow rules, or a second rule for something already covered. If a tool has its own official skills, we link to them above instead of keeping a separate rule. To improve an existing rule, edit its file in `rules-mdc/`.

To add a library:

1. **Edit the rules.json file**:
   - Add a new entry to the `libraries` array:
   ```json
   {
     "name": "your-library-name",
     "tags": ["relevant-tag1", "relevant-tag2"]
   }
   ```

2. **Generate the MDC files**:
   - Run the generator script:
   ```bash
   uv run src/generate_mdc_files.py
   ```
   - The script automatically detects and processes new libraries

3. **Contribute back**:
   - Test your new rules with real projects
   - If you wrote the `.mdc` file by hand, also add `"your-library-name": "completed"` to `src/mdc_generation_progress.json` so the generator doesn't overwrite it
   - Check code examples against the library's official documentation
   - Consider raising a PR to contribute your additions back to the community

## Configuration

The script uses a `config.yaml` file for configuration. You can modify this file to adjust:

- API rate limits
- Output directories
- LLM model selection
- Processing parameters

## Project Structure

```
.
├── src/                  # Main source code directory
│   ├── generate_mdc_files.py  # Main generator script
│   ├── config.yaml       # Configuration file
│   ├── mdc-instructions.txt   # Instructions for MDC generation
│   ├── logs/             # Log files directory
│   └── exa_results/      # Directory for Exa search results
├── skills/               # Agent skills we maintain
├── rules-mdc/            # Output directory for generated MDC files
├── rules.json            # Input file with library information
├── pyproject.toml        # Project dependencies and metadata
├── .env.example          # Example environment variables
└── LICENSE               # MIT License
```

## License

[MIT License](LICENSE)
