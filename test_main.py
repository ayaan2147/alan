import unittest
from datetime import datetime

from main import HELP_TEXT, respond, run_assistant


class RespondTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 29, 8, 24)

    def test_help_is_available_case_insensitively(self) -> None:
        self.assertEqual(respond(" HELP "), HELP_TEXT)

    def test_date_and_time_use_the_supplied_clock(self) -> None:
        self.assertEqual(respond("date", self.now), "Today is Tuesday, December 29, 2026.")
        self.assertEqual(respond("time", self.now), "It is 8:24 AM.")

    def test_unknown_message_gets_honest_fallback(self) -> None:
        self.assertIn("don't know", respond("Tell me a story"))

    def test_exit_commands_return_no_reply(self) -> None:
        self.assertIsNone(respond("quit"))
        self.assertIsNone(respond(" EXIT "))


class RunAssistantTests(unittest.TestCase):
    def test_conversation_continues_until_exit(self) -> None:
        messages = iter(["help", "quit"])
        output: list[str] = []

        run_assistant(read=lambda _prompt: next(messages), write=output.append)

        self.assertEqual(output[0], "Alan is ready. Type 'help' to see what I can do.")
        self.assertTrue(output[1].startswith("Alan: I can tell you the date or time."))
        self.assertEqual(output[2], "Alan: Goodbye!")

    def test_end_of_input_exits_cleanly(self) -> None:
        output: list[str] = []

        def end_input(_prompt: str) -> str:
            raise EOFError

        run_assistant(read=end_input, write=output.append)

        self.assertEqual(output[-1], "Alan: Goodbye!")


if __name__ == "__main__":
    unittest.main()
