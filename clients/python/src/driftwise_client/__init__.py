"""A small Python client for the Driftwise API."""

from driftwise_client.client import Client
from driftwise_client.errors import ApiError, ConnectionFailedError, DriftwiseError

__version__ = "0.1.0"

__all__ = ["ApiError", "Client", "ConnectionFailedError", "DriftwiseError", "__version__"]
