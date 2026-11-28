"""
Tests for neuroforge/ai_assistant.py (run: python -m unittest test_ai_assistant -v).

Online providers are MOCKED (no network, no keys). These tests verify the pipeline: routing,
prompt/history/personalization assembly, streaming, follow-up parsing, error handling,
fallback and honest mode labelling. They cannot judge the quality of a real LLM's answers.
"""
import json
import os
import sys
import unittest
from unittest import mock

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neuroforge import ai_assistant as ai  # noqa: E402

GEMINI_KEY = "AIza" + "x" * 30
OPENAI_KEY = "sk-" + "y" * 30

PROFILE = {"name": "Ananya Gupta", "knowledge_level": "Beginner",
           "learning_goal": "Master Python for AI & Data Science",
           "preferred_format": "Practice", "topics_of_interest": ["Loops", "Functions"]}
PATH = {
    "recommended_topic": "Loops", "recommendation_reason": "Mastery in 'Loops' is 52%.",
    "overall_mastery": 41.0,
    "knowledge_gaps": [{"topic": "Loops", "mastery_score": 52.7, "top_mistakes": ["while loop state"]}],
    "path_items": [
        {"topic": "Variables and Data Types", "status": "Mastered", "lesson_completed": True},
        {"topic": "Loops", "status": "Needs Revision", "lesson_completed": False},
        {"topic": "Functions", "status": "Not Started", "lesson_completed": False},
    ],
}


class FakeResp:
    def __init__(self, status=200, lines=None, text="", json_data=None):
        self.status_code, self._lines, self.text = status, lines or [], text
        self._json, self.encoding, self.closed = json_data, None, False

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line

    def json(self):
        return self._json

    def close(self):
        self.closed = True


def gemini_stream(*texts):
    return FakeResp(lines=["data: " + json.dumps(
        {"candidates": [{"content": {"parts": [{"text": t}]}}]}) for t in texts])


def openai_stream(*texts):
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": t}}]}) for t in texts]
    return FakeResp(lines=lines + ["data: [DONE]"])


def err(status, message="x"):
    return FakeResp(status=status, text=json.dumps({"error": {"message": message}}))


class Base(unittest.TestCase):
    def setUp(self):
        ai._MODEL_CACHE.clear()
        for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "GEMINI_MODEL", "OPENAI_MODEL"):
            os.environ.pop(var, None)
        patcher = mock.patch.object(ai.time, "sleep", lambda s: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, prompt, keys=None, **kw):
        kw.setdefault("student_profile", PROFILE)
        kw.setdefault("learning_path", PATH)
        return ai.generate_assistant_reply(prompt, keys=keys or {}, **kw)


class OfflineTests(Base):
    def test_no_key_is_offline_and_says_so(self):
        r = self.ask("Explain loops with an example")
        self.assertEqual(r.mode, "offline")
        full = r.full_text()
        self.assertIn("Mode: OFFLINE", full)
        self.assertIn("not an online LLM", full)
        self.assertIn("Loops Demystified", full)

    def test_twelve_diverse_questions_offline(self):
        qs = ["What is Artificial Intelligence?", "Explain PCA with a numerical example.",
              "Write Python code for binary search.", "Debug: my_list[5] gives IndexError",
              "Explain quantum computing in simple language.",
              "Difference between supervised and unsupervised learning",
              "Explain photosynthesis.", "Help me prepare for an AI/ML internship interview.",
              "Explain your previous answer in Hinglish", "Generate five MCQs on Operating Systems.",
              "Who painted the Mona Lisa?", "give an example"]
        for q in qs:
            with self.subTest(q=q):
                r = self.ask(q)
                text = r.full_text()
                self.assertEqual(r.mode, "offline")
                self.assertIn("OFFLINE", text)
                if "IndexError" not in q:
                    # must not fake an answer or fall into the old Python-only greeting
                    self.assertIn("needs the online AI assistant", text)
                    self.assertNotIn("Hello Ananya", text)
                else:
                    self.assertIn("IndexError", text)

    def test_word_boundary_matching(self):
        # old engine matched "vs"/"is"/"type" inside unrelated words
        self.assertIn("online AI", self.ask("Explain activation function in a neural network").full_text())
        self.assertIn("online AI", self.ask("What is the canvas element used for?").full_text())
        self.assertIn("List vs. Tuple", self.ask("Difference between list and tuple").full_text())
        self.assertIn("Equality", self.ask("difference between == and is").full_text())

    def test_offline_next_topic_uses_learning_path(self):
        text = self.ask("What should I study next?").full_text()
        self.assertIn("Loops", text)
        self.assertIn("Mastery in 'Loops'", text)

    def test_forced_offline_ignores_keys(self):
        with mock.patch.object(ai.requests, "post") as post:
            r = self.ask("Explain loops", keys={"Gemini": GEMINI_KEY}, api_provider="Offline")
        post.assert_not_called()
        self.assertEqual(r.mode, "offline")

    def test_works_without_any_student_data(self):
        r = ai.generate_assistant_reply("Explain loops", keys={})
        self.assertEqual(r.mode, "offline")
        self.assertIn("Loops Demystified", r.full_text())


class OnlineTests(Base):
    def test_gemini_streaming_request_and_followups(self):
        resp = gemini_stream("PCA reduces dimensions ", "using variance.\n<follow", 'ups>["Show the math","Hinglish?"]</followups>')
        with mock.patch.object(ai.requests, "post", return_value=resp) as post:
            r = self.ask("Explain PCA with a numerical example", keys={"Gemini": GEMINI_KEY},
                         history=[{"role": "user", "content": "hi"},
                                  {"role": "assistant", "content": "Hello!\n\n---\n*⚙️ Mode: ONLINE · Gemini (m)*"},
                                  {"role": "user", "content": "Explain PCA with a numerical example"}])
            out = r.full_text()
        self.assertEqual(r.mode, "online")
        self.assertEqual(r.provider, "Gemini")
        self.assertEqual(r.followups, ["Show the math", "Hinglish?"])
        self.assertNotIn("followups", out)
        self.assertIn("PCA reduces dimensions using variance.", out)
        self.assertIn("Mode: ONLINE · Gemini", out)

        args, kwargs = post.call_args
        self.assertNotIn(GEMINI_KEY, args[0])                       # key not in URL
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], GEMINI_KEY)
        body = kwargs["json"]
        system = body["system_instruction"]["parts"][0]["text"]
        self.assertIn("Never refuse or redirect", system)           # general-purpose scope
        self.assertNotIn("Python programming tutor", system)
        self.assertIn("Weak topics", system)                        # personalization present
        self.assertIn("Loops", system)
        roles = [c["role"] for c in body["contents"]]
        self.assertEqual(roles, ["user", "model", "user"])          # history, no duplicate current prompt
        self.assertNotIn("Mode:", body["contents"][1]["parts"][0]["text"])  # footer stripped

    def test_openai_streaming_and_no_temperature(self):
        with mock.patch.object(ai.requests, "post", return_value=openai_stream("Hello ", "world")) as post:
            r = self.ask("hi there friend", keys={"OpenAI": OPENAI_KEY})
            out = r.full_text()
        self.assertIn("Hello world", out)
        self.assertEqual(r.provider, "OpenAI")
        body = post.call_args.kwargs["json"]
        self.assertTrue(body["stream"])
        self.assertNotIn("temperature", body)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][-1], {"role": "user", "content": "hi there friend"})

    def test_hinglish_followup_sees_previous_answer(self):
        hist = [{"role": "user", "content": "What is overfitting?"},
                {"role": "assistant", "content": "Overfitting is when a model memorises noise."}]
        with mock.patch.object(ai.requests, "post", return_value=gemini_stream("ok")) as post:
            self.ask("explain it in Hinglish", keys={"Gemini": GEMINI_KEY}, history=hist,
                     reply_language="Hinglish")
        body = post.call_args.kwargs["json"]
        texts = [c["parts"][0]["text"] for c in body["contents"]]
        self.assertIn("Overfitting is when a model memorises noise.", texts[1])
        self.assertEqual(texts[-1], "explain it in Hinglish")
        self.assertIn("Reply-language setting: Hinglish", body["system_instruction"]["parts"][0]["text"])

    def test_no_student_data_still_online(self):
        with mock.patch.object(ai.requests, "post", return_value=gemini_stream("Paris.")) as post:
            r = ai.generate_assistant_reply("Capital of France?", keys={"Gemini": GEMINI_KEY})
        self.assertEqual(r.mode, "online")
        self.assertIn("none available", post.call_args.kwargs["json"]["system_instruction"]["parts"][0]["text"])

    def test_history_alternation_is_repaired(self):
        hist = [{"role": "assistant", "content": "stray"}, {"role": "user", "content": "a"},
                {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}]
        msgs = ai.clean_history(hist, "d")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertEqual(msgs[0]["content"], "a\n\nb")


class FailureTests(Base):
    def run_failure(self, resp_or_exc, keys=None):
        keys = keys or {"Gemini": GEMINI_KEY}
        eff = resp_or_exc if isinstance(resp_or_exc, Exception) else None
        with mock.patch.object(ai.requests, "post", side_effect=eff,
                               return_value=None if eff else resp_or_exc):
            return self.ask("Explain loops", keys=keys)

    def assert_fallback(self, r, expected):
        self.assertEqual(r.mode, "offline")
        full = r.full_text()
        self.assertIn(expected, full)
        self.assertIn("Mode: OFFLINE", full)
        self.assertNotIn(GEMINI_KEY, full)
        self.assertNotIn(OPENAI_KEY, full)

    def test_invalid_key(self):
        self.assert_fallback(self.run_failure(err(400, "API key not valid. Please pass a valid API key.")),
                             "rejected the API key")
        self.assert_fallback(self.run_failure(err(401, "Incorrect API key provided"),
                                              {"OpenAI": OPENAI_KEY}), "rejected the API key")

    def test_rate_limit_not_retried(self):
        with mock.patch.object(ai.requests, "post", return_value=err(429, "quota")) as post:
            r = self.ask("Explain loops", keys={"Gemini": GEMINI_KEY})
        self.assertEqual(post.call_count, 1)
        self.assert_fallback(r, "rate limit or quota")

    def test_network_error_retries_once_then_offline(self):
        with mock.patch.object(ai.requests, "post", side_effect=requests.ConnectionError("boom")) as post:
            r = self.ask("Explain loops", keys={"Gemini": GEMINI_KEY})
        self.assertEqual(post.call_count, 2)
        self.assert_fallback(r, "network error")

    def test_timeout(self):
        self.assert_fallback(self.run_failure(requests.Timeout("t")), "timed out")

    def test_server_error_then_recovers_on_retry(self):
        with mock.patch.object(ai.requests, "post", side_effect=[err(503), gemini_stream("fine")]):
            r = self.ask("hello there", keys={"Gemini": GEMINI_KEY})
        self.assertEqual(r.mode, "online")

    def test_model_not_found_triggers_discovery(self):
        models = FakeResp(json_data={"models": [
            {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.5-flash-image", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent"]}]})
        with mock.patch.object(ai.requests, "post", side_effect=[err(404, "model not found"), gemini_stream("hi")]) as post, \
                mock.patch.object(ai.requests, "get", return_value=models):
            r = self.ask("hello there", keys={"Gemini": GEMINI_KEY})
        self.assertEqual(r.mode, "online")
        self.assertEqual(r.model, "gemini-3.5-flash")
        self.assertIn("gemini-3.5-flash:streamGenerateContent", post.call_args.args[0])

    def test_blocked_prompt_falls_back(self):
        blocked = FakeResp(lines=["data: " + json.dumps({"promptFeedback": {"blockReason": "SAFETY"}})])
        self.assert_fallback(self.run_failure(blocked), "blocked")

    def test_empty_answer_falls_back(self):
        self.assert_fallback(self.run_failure(FakeResp(lines=[])), "empty answer")

    def test_gemini_fails_openai_succeeds_and_user_is_told(self):
        def post(url, **kw):
            return err(429) if "googleapis" in url else openai_stream("from openai")
        with mock.patch.object(ai.requests, "post", side_effect=post):
            r = self.ask("hello there", keys={"Gemini": GEMINI_KEY, "OpenAI": OPENAI_KEY})
            out = r.full_text()
        self.assertEqual((r.mode, r.provider), ("online", "OpenAI"))
        self.assertIn("Gemini rate limit", out)

    def test_selected_provider_goes_first(self):
        keys = {"Gemini": GEMINI_KEY, "OpenAI": OPENAI_KEY}
        self.assertEqual(ai.provider_order("OpenAI", keys), ["OpenAI", "Gemini"])
        self.assertEqual(ai.provider_order("Auto", keys), ["Gemini", "OpenAI"])
        self.assertEqual(ai.provider_order("Offline", keys), [])

    def test_stream_cut_midway_keeps_partial_answer(self):
        part = FakeResp(lines=["data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": "Partial "}]}}]}),
                               requests.ConnectionError("dropped")])
        with mock.patch.object(ai.requests, "post", return_value=part):
            r = self.ask("hello there", keys={"Gemini": GEMINI_KEY})
            out = r.full_text()
        self.assertIn("Partial", out)
        self.assertIn("cut off", out)
        self.assertEqual(r.mode, "online")


class HelperTests(Base):
    def test_followup_filter_across_boundaries(self):
        raw = 'Answer text.\n<followups>["a","b","c","d"]</followups>'
        for size in (1, 3, 7, 11, 50):
            f, shown = ai._FollowupFilter(), ""
            for i in range(0, len(raw), size):
                shown += f.feed(raw[i:i + size])
            shown += f.finish()
            self.assertEqual(shown.strip(), "Answer text.")
            self.assertEqual(f.followups, ["a", "b", "c"])

    def test_plain_text_is_not_swallowed(self):
        f = ai._FollowupFilter()
        out = f.feed("a < b and c > d, x <fo") + f.feed("o> end") + f.finish()
        self.assertEqual(out, "a < b and c > d, x <foo> end")

    def test_collect_keys_priority_and_detection(self):
        keys = ai.collect_api_keys(OPENAI_KEY, {"GEMINI_API_KEY": GEMINI_KEY})
        self.assertEqual(set(keys), {"Gemini", "OpenAI"})
        self.assertEqual(ai.collect_api_keys("", None), {})
        self.assertEqual(ai.collect_api_keys("short", None), {})

    def test_student_context_content(self):
        ctx = ai.build_student_context(PROFILE, None, PATH)
        for needle in ("Ananya", "Beginner", "while loop state", "Mastered: Variables", "Loops"):
            self.assertIn(needle, ctx)
        self.assertNotIn("Gupta", ctx)           # first name only
        self.assertEqual(ai.build_student_context(None, None, None), "")

    def test_legacy_wrapper_returns_str(self):
        out = ai.generate_ai_response("Explain loops", PROFILE, ["Loops"])
        self.assertIsInstance(out, str)
        self.assertIn("OFFLINE", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
