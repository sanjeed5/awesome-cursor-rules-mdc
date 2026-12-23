---
name: sqlalchemy
description: Write SQLAlchemy 2.x models, queries and sessions, sync or async. Use when defining ORM models, writing select() queries, fixing N+1 queries, MissingGreenlet or DetachedInstanceError, setting up AsyncSession or Alembic, or moving from 1.4 or 2.0 to 2.1.
license: MIT
metadata:
  targets: "SQLAlchemy 2.1, with 2.0 differences noted"
  reviewed: "2026-12-23"
---

# SQLAlchemy

Check the installed version first with `python -c "import sqlalchemy; print(sqlalchemy.__version__)"`.

## Models

- Use `DeclarativeBase`, `Mapped[...]` and `mapped_column()`. Don't use `declarative_base()` or bare `Column` attributes in new models.
- `Mapped[str]` means NOT NULL, and `Mapped[str | None]` means nullable. Don't repeat it with `nullable=`.
- Set a `naming_convention` before the first migration. Without one, some databases give constraints names that Alembic can't drop reliably.
- Use `back_populates` on both sides of a relationship, not `backref`.
- Index foreign keys you filter or join on. SQLAlchemy doesn't add those indexes for you.

```python
# models.py
from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, MetaData, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(column_0_label)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class Author(Base):
    __tablename__ = "author"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    books: Mapped[list[Book]] = relationship(
        back_populates="author", cascade="all, delete-orphan"
    )


class Book(Base):
    __tablename__ = "book"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    author_id: Mapped[int] = mapped_column(ForeignKey("author.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    author: Mapped[Author] = relationship(back_populates="books")
```

## Queries

- Use `select()` with `session.scalars()` or `session.execute()`. `session.query()` is the legacy API.
- Choose how to load relationships in each query: `selectinload()` for collections, `joinedload()` for single objects.
- After `joinedload()` on a collection, call `.unique()` on the result or SQLAlchemy raises an error.
- Add `raiseload("*")` on hot paths so an unexpected lazy load fails instead of adding a query.
- For bulk changes, use `insert()`, `update()` and `delete()` statements rather than loading objects in a loop.
- Pass values as bound parameters. Never build `text()` SQL with an f-string.

```python
# queries.py
from collections.abc import Sequence

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, joinedload, raiseload, selectinload

from models import Author, Book


def authors_with_books(session: Session) -> Sequence[Author]:
    stmt = (
        select(Author)
        .options(selectinload(Author.books), raiseload("*"))
        .order_by(Author.id)
    )
    return session.scalars(stmt).all()


def book_with_author(session: Session, book_id: int) -> Book | None:
    return session.scalar(
        select(Book).options(joinedload(Book.author)).where(Book.id == book_id)
    )


def book_counts(session: Session) -> dict[str, int]:
    stmt = (
        select(Author.email, func.count(Book.id))
        .outerjoin(Author.books)
        .group_by(Author.email)
    )
    return {email: count for email, count in session.execute(stmt)}


def rename_book(session: Session, book_id: int, title: str) -> bool:
    stmt = update(Book).where(Book.id == book_id).values(title=title).returning(Book.id)
    return session.scalar(stmt) is not None
```

## Sessions

- Create one engine per process and one session per request or job. A `Session` isn't safe to share between threads, and an `AsyncSession` isn't safe to share between tasks.
- Open transactions with `with SessionLocal.begin() as session:`. It commits on success and rolls back on an error.
- After a failed flush, roll back before using the session again.
- Let the caller own the transaction. Helper functions can `flush()` to get an ID, but shouldn't `commit()`.

## Async

- Install `sqlalchemy[asyncio]`. Since 2.1, `greenlet` is no longer installed by default.
- Set `expire_on_commit=False`. Otherwise reading an attribute after a commit triggers a query and fails with `MissingGreenlet`, which may appear inside a `StatementError`.
- Lazy loading doesn't work under async. Load relationships in the query, or call `await session.refresh(obj, ["books"])`.

```python
# async_db.py
from collections.abc import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

from models import Author

engine = create_async_engine("sqlite+aiosqlite:///app.db")
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal.begin() as session:
        yield session


async def find_author(session: AsyncSession, email: str) -> Author | None:
    stmt = (
        select(Author).options(selectinload(Author.books)).where(Author.email == email)
    )
    return await session.scalar(stmt)
```

## Changed in 2.1

- Python 3.11 is the minimum.
- `greenlet` comes only with the `asyncio` extra.
- A session now autoflushes before every statement it executes, including `text()` and Core statements. In 2.0, only ORM statements did.
- With `MappedAsDataclass`, `default=` no longer writes the value into the object when it's created. Reading the attribute still returns the default. Setting a foreign key such as `parent_id=1` is no longer overwritten by `parent=None`.
- To keep a column in the table but not on the class, use `unmapped_column()` (2.1.5+). Using `exclude_properties` for a declared attribute is deprecated.

## Migrations

Autogenerated Alembic migrations are a draft. It can't detect a renamed table or column and writes a drop plus an add, which loses data. Read each migration, then run `alembic upgrade head` followed by `alembic check`.

## Check your work

Set `echo=True` on the engine while testing and count the queries. The number shouldn't grow with the number of rows.
