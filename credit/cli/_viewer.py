"""``credit viewer`` — serve forecast output to a local autumnplot-gl web map."""

import logging
import socket

logger = logging.getLogger(__name__)


def _viewer(args) -> None:
    """Run ``credit viewer``: build the app and serve it with uvicorn.

    Args:
        args: Parsed arguments with ``path`` (directory to serve), ``host``, ``port`` and optionally ``styles``
            (YAML file merged into the display defaults).

    Raises:
        SystemExit: If fastapi/uvicorn are not installed, ``path`` does not exist, or the styles file is missing or
            invalid.
    """
    try:
        import uvicorn

        from credit.viewer.server import create_app
    except ImportError as e:
        raise SystemExit(
            f"credit viewer needs fastapi and uvicorn ({e}). Install with: pip install 'miles-credit[serve]'"
        )

    try:
        app = create_app(args.path, host=args.host, styles=getattr(args, "styles", None))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))

    host, port = args.host, args.port
    runs = app.state.store.runs()
    print(f"Serving {len(runs)} run(s) from {args.path}")
    print(f"  Open  http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}")
    if host in ("127.0.0.1", "localhost"):
        node = socket.gethostname().split(".")[0]
        print("  On a remote host (Casper/Derecho), tunnel the port from your laptop:")
        print(f"    ssh -L {port}:localhost:{port} {node}   # then open http://localhost:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
