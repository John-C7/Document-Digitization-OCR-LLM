# ADR-0004: FastAPI instead of Flask

Status: accepted (v3)

The API needed several things:
- streamed progress (NDJSON);
- typed request bodies, with validation errors returned as 422;
- OpenAPI docs to show the API in a viva;
- a test client that works without a server.

FastAPI gives all of these without extra libraries. The v2 Flask endpoints (`/upload`, `/api/process`) are
gone. The studio is the only client, and it moves with the API.
