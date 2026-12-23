---
name: python
description: Set up and write modern Python projects with uv, Ruff, mypy and pytest. Use when creating a Python package or app, editing pyproject.toml, adding type hints, managing dependencies, or modernising code written for Python 3.10 or older.
license: MIT
metadata:
  targets: "Python 3.12 to 3.15, uv 0.11+"
  reviewed: "2026-12-23"
---

# Python

Follow the project's existing tools and `requires-python` first. The choices below are for new projects, or for when the project has no convention.

## Project setup

- Put all configuration in `pyproject.toml`. Don't add `setup.py`, `setup.cfg` or `requirements.txt` to a new project.
- Use the `src/` layout for anything that gets installed. It stops tests from importing the working copy by accident.
- Put development tools in `[dependency-groups]`. Use `[project.optional-dependencies]` only for extras that users install.
- Change dependencies with `uv add` and `uv remove`, commit `uv.lock`, and use `uv sync --locked` in CI so a stale lockfile fails.
- Python 3.10 reached end of life in October 2026. Don't start new projects on it.

```toml
# pyproject.toml
[project]
name = "shop"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = []

[dependency-groups]
dev = ["mypy>=2.0", "pytest>=9.0", "ruff>=0.15"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "ASYNC", "DTZ", "S"]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101"]

[tool.mypy]
strict = true

[tool.pytest.ini_options]
testpaths = ["tests"]
```

## Typing

- Use `list[str]`, `X | None`, and `collections.abc` types. Don't import `List`, `Optional` or `Union` from `typing`.
- On 3.12+, write generics as `def first[T](items: Sequence[T]) -> T` and aliases as `type UserId = int`. Don't create a `TypeVar` by hand.
- Accept broad types (`Iterable`, `Mapping`) and return concrete ones (`list`, `dict`).
- Use `Protocol` for "anything with this method". Use an abstract base class only when you also share code.
- Validate data at the edges (HTTP, files, environment). A type hint doesn't check anything at runtime, and `cast()` doesn't either.

```python
# src/shop/orders.py
import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal


class EmptyOrderError(ValueError):
    """Raised when an order has no lines."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Line:
    sku: str
    price: Decimal
    quantity: int = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Order:
    lines: tuple[Line, ...]
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def total(self) -> Decimal:
        if not self.lines:
            raise EmptyOrderError("order has no lines")
        return sum((line.price * line.quantity for line in self.lines), Decimal(0))


def chunked[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


async def fetch_all[T](
    keys: Iterable[str], fetch: Callable[[str], Awaitable[T]], *, limit: int = 10
) -> list[T]:
    gate = asyncio.Semaphore(limit)

    async def one(key: str) -> T:
        async with gate:
            return await fetch(key)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(key)) for key in keys]
    return [task.result() for task in tasks]
```

```python
# tests/test_orders.py
import asyncio
from decimal import Decimal

import pytest

from shop.orders import EmptyOrderError, Line, Order, chunked, fetch_all


@pytest.mark.parametrize(
    ("quantity", "expected"), [(1, Decimal("9.99")), (3, Decimal("29.97"))]
)
def test_total(quantity: int, expected: Decimal) -> None:
    order = Order(lines=(Line(sku="a", price=Decimal("9.99"), quantity=quantity),))
    assert order.total() == expected


def test_empty_order() -> None:
    with pytest.raises(EmptyOrderError, match="no lines"):
        Order(lines=()).total()


def test_chunked() -> None:
    assert chunked([1, 2, 3], 2) == [[1, 2], [3]]


def test_fetch_all_keeps_order() -> None:
    async def fetch(key: str) -> str:
        await asyncio.sleep(0)
        return key.upper()

    assert asyncio.run(fetch_all(["a", "b"], fetch, limit=1)) == ["A", "B"]
```

## Common mistakes

| Avoid | Use instead | Why |
|---|---|---|
| `datetime.utcnow()` | `datetime.now(UTC)` | The old call returns a time with no timezone and is deprecated |
| `asyncio.gather()` for related work | `asyncio.TaskGroup` | If one task fails, `TaskGroup` cancels the others |
| Calling blocking code in `async def` | `await asyncio.to_thread(func)` | A blocking call stops every other task |
| `asyncio.create_task(...)` with the result dropped | Keep a reference, or use `TaskGroup` | The task can be garbage-collected before it finishes |
| `open(path)` for text | `open(path, encoding="utf-8")` | UTF-8 is only the default from Python 3.15 |
| `except Exception: pass` | Catch the specific error, or log and re-raise | It hides real bugs |
| `raise NewError()` inside `except` | `raise NewError() from err` | It keeps the original cause |
| `subprocess.run(cmd, shell=True)` | `subprocess.run([...], check=True)` | Avoids shell injection and ignored failures |
| `assert` to validate input | Raise an exception | `python -O` removes asserts |
| `float` for money | `Decimal("9.99")`, built from a string | Floats can't hold most decimal amounts exactly |
| `zip(a, b)` when lengths must match | `zip(a, b, strict=True)` | The plain version silently drops extra items |

In a library, call `logging.getLogger(__name__)` and never `logging.basicConfig()`. Configuring logging is the application's job.

## Check your work

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests
uv run pytest
```
