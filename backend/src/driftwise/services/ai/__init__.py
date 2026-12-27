"""AI connection, insights and assistant (X-07). Everything here is off until an admin turns it on.

* :mod:`.providers`  one HTTP adapter per AI service, plain ``httpx``
* :mod:`.crypto`     encryption of stored keys
* :mod:`.connection` the stored settings, what the API may show of them, building the provider
* :mod:`.usage`      tokens per month and the monthly limit
* :mod:`.tools`      read-only functions for the assistant, run with the asker's rights
* :mod:`.insights`   rule-based or AI notes next to charts
* :mod:`.assistant`  chats and streamed answers
"""
