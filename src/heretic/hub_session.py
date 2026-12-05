# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-local Hub credentials; never persist a prompted token."""

from typing import Any

import huggingface_hub
import questionary
from huggingface_hub.errors import HfHubHTTPError
from rich.markup import escape

from .utils import print


class HubSession:
    def __init__(self) -> None:
        self.token: str | None = None

    def authenticate(
        self, interactive: bool = True
    ) -> tuple[dict[str, Any], str] | None:
        token = self.token or huggingface_hub.get_token()
        while True:
            if not token:
                if not interactive:
                    raise ValueError(
                        "Set HF_TOKEN or authenticate with the Hub before an unattended upload"
                    )
                token = questionary.password("Hugging Face access token:").ask()
                if not token:
                    return None
            try:
                user = huggingface_hub.whoami(token)
            except HfHubHTTPError as error:
                if error.response is None or error.response.status_code != 401:
                    raise
                self.token = None
                if not interactive:
                    raise
                print(
                    "[yellow]Hub authentication failed. Please enter another token.[/]"
                )
                token = None
                continue
            # Keep validated credentials even if the subsequent upload fails.
            self.token = token
            name = user.get("fullname") or user.get("name", "unknown user")
            print(f"Logged in as [bold]{escape(str(name))}[/]")
            if not interactive:
                return user, token
            choice = questionary.select(
                "Hugging Face account:", choices=["Use this account", "Switch account"]
            ).ask()
            if choice is None:
                return None
            if choice == "Use this account":
                return user, token
            self.token = None
            token = None
