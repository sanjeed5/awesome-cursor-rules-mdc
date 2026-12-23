---
name: tanstack-query
description: Fetch, cache and update server data in React with TanStack Query v5 (React Query). Use when writing useQuery, useMutation, query keys, invalidation, optimistic updates, infinite queries or server rendering with hydration, or when data is stale, refetches too often, or v4 code needs updating.
license: MIT
metadata:
  targets: "@tanstack/react-query 5.108"
  reviewed: "2026-12-23"
---

# TanStack Query

Use it for data that lives on a server. Keep form state, open menus and similar in React state.

## Queries

- Define each query once with `queryOptions()`, and reuse it in hooks, prefetching and cache updates. It also types `getQueryData()`.
- Put everything the `queryFn` uses in the `queryKey`. A missing variable means users see the wrong cached data.
- The `queryFn` must throw on failure and must not return `undefined`. `fetch()` doesn't throw on a 404 or 500, so check `response.ok`.
- Pass `signal` to `fetch()` so old requests are cancelled.
- Don't copy query data into `useState`. Use it directly, or shape it with `select`.
- Turn off a query with `skipToken` when an input is missing. It keeps the types correct, unlike `enabled: !!id`.

```ts
// todos.ts
import { queryOptions, skipToken } from '@tanstack/react-query'

export type Todo = { id: number; title: string; done: boolean }

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) throw new Error(`Request failed: ${response.status}`)
  return (await response.json()) as T
}

export const todoQueries = {
  all: () => ['todos'] as const,
  list: () =>
    queryOptions({
      queryKey: [...todoQueries.all(), 'list'],
      queryFn: ({ signal }) => request<Todo[]>('/api/todos', { signal }),
      staleTime: 30_000,
    }),
  detail: (id: number | undefined) =>
    queryOptions({
      queryKey: [...todoQueries.all(), 'detail', id],
      queryFn:
        id === undefined
          ? skipToken
          : ({ signal }) => request<Todo>(`/api/todos/${id}`, { signal }),
    }),
}
```

## Defaults that surprise people

- `staleTime` is 0, so data refetches when a component mounts, the window gets focus or the network reconnects. Set a `staleTime` that suits the data rather than turning those refetches off.
- `gcTime` (5 minutes) is how long unused data stays in memory. It isn't how long data stays fresh.
- A failed query retries 3 times before it shows an error. Set `retry: false` in tests.
- `isPending` means there's no data yet. `isFetching` means a request is running. Show a full loading state only for `isPending`.
- A failed background refetch sets `error` but keeps the old `data`. Check for `data` first so that the page doesn't disappear.

## Mutations

- Return the `invalidateQueries()` promise from `onSettled` or `onSuccess`, so the mutation stays pending until fresh data arrives.
- Callbacks passed to `useMutation()` always run. Callbacks passed to `mutate()` don't run if the component unmounts, so use those only for things like navigation.
- For a simple optimistic update, show `mutation.variables` while it's pending and leave the cache alone.
- Update the cache only when several components need the change. Then cancel, save, change, and roll back on error:

```ts
// useToggleTodo.ts
import { useMutation } from '@tanstack/react-query'
import { request, todoQueries, type Todo } from './todos'

export function useToggleTodo() {
  return useMutation({
    mutationFn: (todo: Todo) =>
      request<Todo>(`/api/todos/${todo.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ done: !todo.done }),
      }),
    onMutate: async (todo, context) => {
      const { queryKey } = todoQueries.list()
      await context.client.cancelQueries({ queryKey })
      const previous = context.client.getQueryData(queryKey)
      context.client.setQueryData(queryKey, (old) =>
        old?.map((item) =>
          item.id === todo.id ? { ...item, done: !item.done } : item,
        ),
      )
      return { previous }
    },
    onError: (_error, _todo, result, context) => {
      context.client.setQueryData(todoQueries.list().queryKey, result?.previous)
    },
    onSettled: (_data, _error, _todo, _result, context) =>
      context.client.invalidateQueries({ queryKey: todoQueries.all() }),
  })
}
```

Never change cached data in place. Return a new object from `setQueryData()`.

## Client setup and server rendering

- In a browser-only app, create the `QueryClient` once, outside the component.
- On a server, create a new one for every request. A shared client leaks one user's data to another.
- With server rendering, set `staleTime` above 0, or the browser fetches everything again on load.
- Prefetch with `await queryClient.query(options)`, then pass `dehydrate(queryClient)` to `<HydrationBoundary>`.
- Prefetch every query a page needs at the top. Several `useSuspenseQuery` calls in one component run one after another. Use `useSuspenseQueries` to run them together.

## Changed APIs

| Old | Current |
|---|---|
| `useQuery(key, fn, options)` | `useQuery({ queryKey, queryFn, ...options })` |
| `cacheTime` | `gcTime` |
| `isLoading` for "no data yet" | `isPending` |
| `keepPreviousData: true` | `placeholderData: keepPreviousData` |
| `useQuery({ suspense: true })` | `useSuspenseQuery()` |
| `onSuccess`, `onError` on `useQuery` | Removed. Use `QueryCache` callbacks for global errors |
| `useInfiniteQuery` without a start value | `initialPageParam` is required |
| `queryClient.fetchQuery()` and `prefetchQuery()` | `queryClient.query()`, now that both are deprecated |
| `queryClient.ensureQueryData()` | `queryClient.query({ ...options, staleTime: 'static' })` |

`queryClient.query()` throws if the request fails, and `prefetchQuery()` didn't. Add `.catch(() => {})` if a failed prefetch shouldn't break the page. Check that your installed version has it before replacing the old calls.

## Check your work

- Install `@tanstack/eslint-plugin-query`. It finds missing query key values.
- In tests, give each test a new `QueryClient` with `retry: false`.
- Open the network tab, change filters quickly, and leave and return to the page. Look for wrong data and unexpected requests.
