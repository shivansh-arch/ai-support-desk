"""Entry point: `uvicorn app.main:app --reload`"""
import logging

try:  # optional: read a local .env file during development
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from app.api import create_app  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
