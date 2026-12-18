"""Local runner for TruthTrace AI."""

import uvicorn

from backend.config import get_settings


def main() -> None:
    cfg = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.app_host,
        port=cfg.app_port,
        reload=cfg.debug,
    )


if __name__ == "__main__":
    main()
