"""Streamlit OpenID Connect authentication and local account mapping."""

from __future__ import annotations

from collections.abc import Mapping

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

import database

_ADVISOR_STATE_KEYS = (
    "profile",
    "assessment",
    "messages",
    "approved",
    "investable_amount",
    "approved_recs",
    "execution_result",
)


def oidc_configuration_issue(config: object) -> str | None:
    """Return safe setup guidance when local OIDC settings are missing or examples."""
    if not isinstance(config, Mapping):
        return "The [auth] section is missing from .streamlit/secrets.toml."

    required = ("client_id", "client_secret", "cookie_secret", "redirect_uri", "server_metadata_url")
    values = {key: config.get(key) for key in required}
    missing = [
        key for key, value in values.items()
        if not isinstance(value, str) or not value.strip()
    ]
    if missing:
        return "Missing OIDC settings in .streamlit/secrets.toml: " + ", ".join(missing) + "."

    placeholders = [
        key for key in required
        if any(
            marker in values[key].upper()
            for marker in ("REPLACE_WITH", "YOUR_", "PLACEHOLDER")
        )
    ]
    if placeholders:
        return (
            "OIDC sign-in is not configured: replace the example value(s) for "
            + ", ".join(placeholders)
            + " in .streamlit/secrets.toml with your real provider values. "
              "For Google, client_secret must match the OAuth client_id."
        )

    return ""


def require_user() -> int:
    """Require a verified OIDC identity and return its local database user ID."""
    try:
        auth_config = st.secrets.get("auth", {})
    except StreamlitSecretNotFoundError:
        auth_config = {}
    configuration_issue = oidc_configuration_issue(auth_config)
    if configuration_issue:
        st.header("Sign-in setup required")
        st.error(configuration_issue)
        st.info(
            "In Google Cloud Console, open APIs & Services → Credentials, select your "
            "Web application OAuth client, and copy its client ID and client secret. "
            "Add http://localhost:8501/oauth2callback as an authorized redirect URI. "
            "Also replace cookie_secret with a long random value. Save the file and "
            "restart Streamlit. Never share or commit these secrets."
        )
        st.stop()

    identity = st.user.to_dict()
    if "is_logged_in" not in identity:
        st.error(
            "OpenID Connect is not configured. Create "
            ".streamlit/secrets.toml from the provided example and set your provider credentials."
        )
        st.stop()
    if not identity["is_logged_in"]:
        st.header("Welcome to InvestXplain")
        st.caption("Sign in with your configured identity provider to continue.")
        if st.button("Sign in", type="primary"):
            st.login()
        st.stop()

    issuer = identity.get("iss")
    subject = identity.get("sub")
    email = identity.get("email") or identity.get("preferred_username")
    name = identity.get("name") or email
    if not issuer or not subject or not email or not name:
        st.error("Your identity provider did not return the required account details.")
        st.stop()

    identity_key = (str(issuer), str(subject))
    cached_user_id = st.session_state.get("user_id")
    if (
        st.session_state.get("_identity_key") == identity_key
        and isinstance(cached_user_id, int)
    ):
        user_id = cached_user_id
    else:
        try:
            user_id = database.get_or_create_user(
                issuer=str(issuer),
                subject=str(subject),
                name=str(name),
                email=str(email),
            )
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        for key in _ADVISOR_STATE_KEYS:
            st.session_state.pop(key, None)
        st.session_state["_identity_key"] = identity_key
    st.session_state["user_id"] = user_id
    st.session_state["user_email"] = str(email)
    return user_id


def render_account_sidebar() -> None:
    with st.sidebar:
        st.caption(f"Signed in as {st.session_state['user_email']}")
        if st.button("Sign out", key="sign_out"):
            st.logout()
