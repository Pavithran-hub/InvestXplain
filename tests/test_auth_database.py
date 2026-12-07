"""Authentication and per-account profile persistence tests."""

import atexit
import os
import tempfile
from pathlib import Path

_test_database = tempfile.TemporaryDirectory(prefix="investxplain-auth-")
_test_database_url = "sqlite:///" + (Path(_test_database.name) / "auth.db").as_posix()
os.environ["DATABASE_URL"] = _test_database_url

import database
import auth

database.initialize_database()


def test_oidc_configuration_issue_detects_example_secrets():
    issue = auth.oidc_configuration_issue({
        "client_id": "configured-client-id",
        "client_secret": "REPLACE_WITH_YOUR_OIDC_CLIENT_SECRET",
        "cookie_secret": "REPLACE_WITH_A_LONG_RANDOM_SECRET",
        "redirect_uri": "http://localhost:8501/oauth2callback",
        "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
    })
    assert issue is not None
    assert "client_secret" in issue
    assert "cookie_secret" in issue
    assert "match the OAuth client_id" in issue


def test_oidc_configuration_issue_accepts_complete_provider_settings():
    issue = auth.oidc_configuration_issue({
        "client_id": "configured-client-id",
        "client_secret": "configured-client-secret",
        "cookie_secret": "a-long-random-cookie-secret",
        "redirect_uri": "http://localhost:8501/oauth2callback",
        "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
    })
    assert issue == ""


def test_oidc_configuration_issue_reports_missing_keys():
    issue = auth.oidc_configuration_issue({"client_id": "configured-client-id"})
    assert issue is not None
    assert "client_secret" in issue
    assert "redirect_uri" in issue


def test_database_initialization_help_identifies_bad_password_without_exposing_it():
    message = database.initialization_help(
        RuntimeError('FATAL: password authentication failed for user "postgres"')
    )
    assert "rejected the password" in message
    assert "local .env" in message
    assert "postgres" not in message


def test_database_initialization_help_explains_unreachable_server():
    message = database.initialization_help(
        RuntimeError("connection refused")
    )
    assert "PostgreSQL could not be reached" in message
    assert "service is running" in message


def test_database_initialization_help_explains_url_encoded_passwords():
    message = database.initialization_help(
        RuntimeError("failed to resolve host 'bad@localhost'")
    )
    assert "host in DATABASE_URL could not be resolved" in message
    assert "URL-encode the password" in message


def _cleanup_test_database():
    database._engine_for(_test_database_url).dispose()
    _test_database.cleanup()


atexit.register(_cleanup_test_database)


def test_oidc_identity_maps_to_stable_database_account():
    user_id = database.get_or_create_user(
        "https://accounts.example.com", "subject-ada",
        "Ada Lovelace", "Ada@example.com",
    )
    assert user_id > 0
    assert database.get_or_create_user(
        "https://accounts.example.com", "subject-ada",
        "Ada Lovelace Updated", "ada.new@example.com",
    ) == user_id


def test_oidc_issuer_and_subject_define_account_identity():
    first_user = database.get_or_create_user(
        "https://accounts.example.com", "subject-1", "First User", "same@example.com"
    )
    second_user = database.get_or_create_user(
        "https://other.example.com", "subject-1", "Second User", "same@example.com"
    )
    assert first_user != second_user


def test_profiles_are_scoped_to_their_account():
    first_user = database.get_or_create_user(
        "https://accounts.example.com", "first-user", "First User", "first@example.com"
    )
    second_user = database.get_or_create_user(
        "https://accounts.example.com", "second-user", "Second User", "second@example.com"
    )
    profile = {
        "age": 34,
        "income": 1_200_000,
        "savings": 300_000,
        "investment_horizon_years": 12,
        "risk_appetite": "Moderate",
        "goals": ["wealth_growth"],
    }
    assessment = {"risk_category": "Moderate", "allocation": {"equity": 50}}
    database.save_profile(first_user, profile)
    database.save_assessment(first_user, assessment)

    assert database.load_profile(first_user) == profile
    assert database.load_assessment(first_user) == assessment
    assert database.load_profile(second_user) is None
