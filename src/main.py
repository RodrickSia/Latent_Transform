"""Forwarder kept so existing `python src/main.py ...` commands keep working.

The latent attack now lives in the ``vae`` package; prefer ``python -m vae.main``.
"""

from vae.main import main

if __name__ == "__main__":
    main()
