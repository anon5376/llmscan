# PyInstaller runtime hook (Qt window builds): only the Qt backend of pywebview is bundled, so tell
# pywebview to use it instead of trying GTK first and printing a traceback about the missing `gi`.
import os

os.environ.setdefault("PYWEBVIEW_GUI", "qt")
