# ADR 0004: React + TypeScript console replaces Streamlit

* Status: Accepted
* Date: 2026-12-20

## Context
The Streamlit dashboard embedded HTML reports. A product console needs routing, auth, role-aware
actions, live updates and a consistent design system.

## Decision
Vite + React 19 + TypeScript, Tailwind CSS v4, Radix primitives in the shadcn/ui style, TanStack Query,
Recharts. A mock mode (MSW) lets the UI run without a backend for tests, screenshots and demos.

## Consequences
Two toolchains (Python and Node), offset by a far better user experience and testability.
