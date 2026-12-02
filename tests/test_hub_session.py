# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from unittest.mock import patch

import httpx
from huggingface_hub.errors import HfHubHTTPError

from heretic.hub_session import HubSession


class HubSessionTests(unittest.TestCase):
    def test_valid_prompted_token_is_reused_and_never_saved(self):
        session = HubSession()
        with (
            patch("heretic.hub_session.huggingface_hub.get_token", return_value=None),
            patch("heretic.hub_session.questionary.password") as password,
            patch("heretic.hub_session.questionary.select") as select,
            patch(
                "heretic.hub_session.huggingface_hub.whoami",
                return_value={"name": "user"},
            ) as whoami,
            patch("huggingface_hub.login") as login,
        ):
            password.return_value.ask.return_value = "valid"
            select.return_value.ask.return_value = "Use this account"
            self.assertEqual(session.authenticate(), ({"name": "user"}, "valid"))
            session.authenticate()
            password.assert_called_once()
            self.assertEqual(whoami.call_count, 2)
            login.assert_not_called()

    def test_invalid_cached_token_can_be_replaced(self):
        session = HubSession()
        session.token = "invalid"
        error = HfHubHTTPError(
            "bad token",
            response=httpx.Response(
                401, request=httpx.Request("GET", "https://hub.invalid")
            ),
        )
        with (
            patch(
                "heretic.hub_session.huggingface_hub.whoami",
                side_effect=[error, {"name": "new"}],
            ),
            patch("heretic.hub_session.questionary.password") as password,
            patch("heretic.hub_session.questionary.select") as select,
        ):
            password.return_value.ask.return_value = "replacement"
            select.return_value.ask.return_value = "Use this account"
            self.assertEqual(session.authenticate(), ({"name": "new"}, "replacement"))

    def test_switch_overrides_environment_token_and_cancellation_stops(self):
        session = HubSession()
        with (
            patch(
                "heretic.hub_session.huggingface_hub.get_token",
                return_value="environment",
            ),
            patch(
                "heretic.hub_session.huggingface_hub.whoami",
                return_value={"name": "user"},
            ),
            patch("heretic.hub_session.questionary.select") as select,
            patch("heretic.hub_session.questionary.password") as password,
        ):
            select.return_value.ask.side_effect = [
                "Switch account",
                "Use this account",
                None,
            ]
            password.return_value.ask.return_value = "other"
            self.assertEqual(session.authenticate(), ({"name": "user"}, "other"))
            self.assertIsNone(session.authenticate())
            self.assertEqual(session.token, "other")

    def test_transient_error_keeps_cached_token(self):
        session = HubSession()
        session.token = "valid"
        error = HfHubHTTPError(
            "server",
            response=httpx.Response(
                503, request=httpx.Request("GET", "https://hub.invalid")
            ),
        )
        with patch("heretic.hub_session.huggingface_hub.whoami", side_effect=error):
            with self.assertRaises(HfHubHTTPError):
                session.authenticate()
        self.assertEqual(session.token, "valid")

    def test_headless_missing_token_does_not_prompt(self):
        with (
            patch("heretic.hub_session.huggingface_hub.get_token", return_value=None),
            patch("heretic.hub_session.questionary.password") as password,
        ):
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                HubSession().authenticate(interactive=False)
            password.assert_not_called()
