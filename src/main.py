"""
main.py — CLI REPL entry point for the Real Estate Agent.

Usage:
    uv run python src/main.py
"""

from src.agents import run

_BANNER = """
╔══════════════════════════════════════════════╗
║       Real Estate Agent  —  LangChain        ║
║  Powered by Ollama (llama3.1:8b) + DuckDuckGo ║
║  Type 'exit' or 'quit' to stop              ║
╚══════════════════════════════════════════════╝
"""

_EXIT_COMMANDS = {"exit", "quit"}


def main() -> None:
    print(_BANNER)

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in _EXIT_COMMANDS:
            print("Goodbye!")
            break

        try:
            response = run(user_input)
            print(f"Agent: {response}\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] {exc}\n")


if __name__ == "__main__":
    main()
