"""
main.py - CLI entry point for the MegaBull trading agent.

A simple REPL: read one line of user input, pass it to agent.py, print
the response, loop. Type 'quit' (or 'exit') to stop.

On startup this calls get_profile() once to confirm the API key works
and to show the current virtual balance and active mode (rule-based or
LLM) in a one-time banner.
"""

import sys

import agent
import client
from client import MegaBullAPIError


def print_banner(provider: str | None) -> None:
    mode_label = f"LLM ({provider})" if provider else "rule-based (MODE A)"
    print("=" * 60)
    print("MegaBull Trading Agent - standalone paper-trading assistant")
    print(f"Mode: {mode_label}")

    try:
        profile = client.get_profile()
    except MegaBullAPIError as exc:
        print(f"Startup check failed: {exc}")
        print("Fix your MEGABULL_API_KEY in .env and try again.")
        sys.exit(1)

    name = f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip() or "trader"
    balance = profile.get("virtualMoneyLeft", profile.get("virtualMoney", "unknown"))
    print(f"Logged in as: {name}")
    print(f"Virtual balance available: {balance}")
    print("=" * 60)
    print("Type a command, 'help' for examples, or 'quit' to exit.\n")


def main() -> None:
    provider = agent.detect_llm_provider()
    print_banner(provider)

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye.")
            break

        reply = agent.handle_message(user_input, provider)
        print(reply)
        print()


if __name__ == "__main__":
    main()
