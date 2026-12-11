"""The desktop app: a local server over the operation registry, and a window onto it.

`llmscan app` starts an HTTP server on 127.0.0.1 (random port, per-launch secret token), serves
the static UI in `web/`, and opens it in a native window (pywebview) or, without pywebview, in the
default browser. The UI is generated from `llmscan.ops`: it lists operations, renders their
parameters, starts jobs and shows progress and results. Nothing leaves the machine.

    from llmscan.app import AppServer
    with AppServer() as server:      # serves until the block exits
        print(server.url)            # http://127.0.0.1:PORT/#token=...

Peak memory: the server itself holds only job records (results are JSON). An operation's memory
is whatever that operation states; jobs run in threads of this process.
"""

from llmscan.app.cli import main
from llmscan.app.server import AppServer, web_root

__all__ = ["AppServer", "main", "web_root"]
