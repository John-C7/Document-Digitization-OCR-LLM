"""Errors the API turns into clear 4xx responses (everything else is a 500)."""


class InputError(ValueError):
    """The upload or the options can't be processed; the message says how to fix it."""

    status = 422


class NotFound(LookupError):
    status = 404
