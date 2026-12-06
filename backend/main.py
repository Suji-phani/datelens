"""Uvicorn launch entry point for DateLens."""

from __future__ import annotations

import os

import uvicorn

from backend.app import create_app


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    reload_env = os.environ.get("DATELENS_RELOAD")
    use_reload = (
        reload_env.lower() in {"1", "true", "yes"}
        if reload_env is not None
        else host in {"127.0.0.1", "localhost"}
    )

    if use_reload:
        uvicorn.run(
            "backend.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            reload_dirs=["backend", "ml"],
            log_level="info",
        )
    else:
        app = create_app()
        uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
