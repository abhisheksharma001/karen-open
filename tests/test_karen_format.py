"""S-10: unit tests for src/karen/karen_format.py. No server, no API: fake clients and a fake agent. All text invented."""

import copy
import json
from datetime import date

import pytest

from karen import checker, karen_format as kf
from karen.briefs import make_brief
from karen.callers import CONNECT, ModelCaller, build_caller_prompt
from karen.config import BugClass, load_all
from karen.llm import Reply
from karen.runner import END_CALL, EpisodeSpec, run_episode
from pathlib import Path
from shipped import shipped_only

ROOT = Path(__file__).resolve().parents[1]
SB = shipped_only(load_all(ROOT / "configs" / "agents"))["service_booking_tallowmere"]
TODAY = date(2026, 12, 14)


def rep(text="", finish="stop"):
    return Reply(text, (), finish, 50, 10, "fake-model")


class FakeClient:
    def __init__(self, *texts):
        self.replies = [t if isinstance(t, Reply) else rep(t) for t in texts]
        self.requests = []

    def chat(self, messages, *, seed):
        self.requests.append({"messages": copy.deepcopy(messages), "seed": seed})
        return self.replies[len(self.requests) - 1]


def turns(*pairs):
    return [checker.Turn(role=checker.Role(r), text=t) for r, t in pairs]


# --- render_prompt -----------------------------------------------------------------------------------------------------------

GOLDEN = (
    "SYSTEM TEXT\nsecond line\n"
    "\n"
    "The call so far:\n"
    "Agent: Thanks for calling Tallowmere, how can I help?\n"
    "You: Hi, I need an oil change.\n"
    "Agent: Sure. What is your phone number?\n"
    "\n"
    "Write your next line as the customer."
)


def test_golden_render_of_a_short_transcript():
    messages = [
        {"role": "system", "content": "SYSTEM TEXT\nsecond line"},
        {"role": "user", "content": "Thanks for calling Tallowmere, how can I help?"},
        {"role": "assistant", "content": "Hi, I need an oil change."},
        {"role": "user", "content": "Sure. What is your phone number?"},
    ]
    assert kf.render_prompt(messages) == GOLDEN


def test_a_call_that_has_just_connected_shows_the_connect_note():
    out = kf.render_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": CONNECT}])
    assert out == f"S\n\nThe call so far:\n{CONNECT}\n\nWrite your next line as the customer."


def test_an_empty_agent_turn_keeps_the_runtime_placeholder():
    caller_msgs = FakeClient("ok")
    caller = ModelCaller(caller_msgs, make_brief(SB, BugClass.NO_CONSENT, 3, TODAY), SB, TODAY, "k")
    caller.next_turn(turns(("caller", "Hi."), ("agent", "")))
    assert "Agent: (The agent says nothing.)" in kf.render_prompt(caller_msgs.requests[0]["messages"])


def test_render_does_not_change_the_text_it_is_given():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "  odd   spacing \n here "}]
    assert "Agent:   odd   spacing \n here \n" in kf.render_prompt(messages)
    assert messages[1]["content"] == "  odd   spacing \n here "


@pytest.mark.parametrize("messages, why", [
    ([], "non-empty"),
    ("text", "non-empty"),
    ([{"role": "user", "content": "x"}], "system message"),
    ([{"role": "system", "content": "S"}], "no turns"),
    ([{"role": "system", "content": "S"}, {"role": "system", "content": "T"}], "unexpected role"),
    ([{"role": "system", "content": "S"}, {"role": "tool", "content": "T"}], "unexpected role"),
    ([{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "last message"),
    ([{"role": "system", "content": "S"}, {"role": "user", "content": ["a"]}], "string `content`"),
    ([{"role": "system", "content": "S"}, {"role": "user"}], "string `content`"),
    ([{"role": "system", "content": "S"}, "a"], "string `content`"),
])
def test_render_refuses_a_list_model_caller_could_not_have_made(messages, why):
    with pytest.raises(ValueError, match=why):
        kf.render_prompt(messages)


# --- the completion and END_CALL ---------------------------------------------------------------------------------------------

def test_the_completion_is_the_caller_line_and_the_goodbye_keeps_end_call():
    m = [{"role": "system", "content": "S"}, {"role": "user", "content": CONNECT}]
    assert kf.training_pair(m, "Hi there.")["completion"] == "Hi there."
    assert kf.training_pair(m, "  Thanks, bye. <end_call>\n")["completion"] == f"Thanks, bye. {END_CALL}"
    assert kf.training_pair(m, "Thanks, bye.")["prompt"] == kf.render_prompt(m)
    assert set(kf.training_pair(m, "x")) == {"prompt", "completion"}


@pytest.mark.parametrize("completion", ["", "   ", "<end_call>", "  <end_call> ", "bye <end_call> more", "<end_call> bye", "a <end_call> b <end_call>", None, ["x"], 3])
def test_a_bad_completion_is_refused(completion):
    with pytest.raises(ValueError):
        kf.check_completion(completion)


def test_end_call_in_the_completion_is_what_model_caller_turns_into_a_goodbye_then_an_end():
    line = "Thanks a lot, bye. <end_call>"
    kf.check_completion(line)
    caller = ModelCaller(FakeClient(line), make_brief(SB, None, 1, TODAY), SB, TODAY, "k")
    assert caller.next_turn([]) == "Thanks a lot, bye."
    assert caller.next_turn(turns(("caller", "Thanks a lot, bye."), ("agent", "Bye."))) == END_CALL


# --- KarenPromptCaller: what the trained model sees is what training rows hold -----------------------------------------------

def test_the_trained_caller_sends_one_user_message_that_is_the_training_prompt():
    brief = make_brief(SB, BugClass.NO_CONSENT, 3, TODAY)
    transcript = turns(("caller", "Hi."), ("agent", "Hello, how can I help?"), ("caller", "A booking."), ("agent", "Which day?"))
    plain, trained = FakeClient("ok"), FakeClient("ok")
    ModelCaller(plain, brief, SB, TODAY, "plain").next_turn(transcript)
    caller = kf.KarenPromptCaller(trained, brief, SB, TODAY, "karen")
    assert caller.kind == "karen" and caller.next_turn(transcript) == "ok"
    assert trained.requests[0]["messages"] == [{"role": "user", "content": kf.render_prompt(plain.requests[0]["messages"])}]
    assert trained.requests[0]["seed"] == brief.seed
    assert trained.requests[0]["messages"][0]["content"].startswith(build_caller_prompt(brief, SB, TODAY))


def test_the_trained_caller_keeps_the_end_call_handling():
    brief = make_brief(SB, None, 1, TODAY)
    client = FakeClient("Okay, thanks, bye. <end_call>")
    caller = kf.KarenPromptCaller(client, brief, SB, TODAY, "karen")
    assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Done."))) == "Okay, thanks, bye."
    assert caller.next_turn(turns(("caller", "Hi."), ("agent", "Done."), ("caller", "Okay, thanks, bye."), ("agent", "Bye!"))) == END_CALL
    assert len(client.requests) == 1


class ScriptedAgent:
    def __init__(self, *texts):
        self.texts, self.n = list(texts), 0

    def chat(self, messages, *, seed, tools=None):
        self.n += 1
        return Reply(self.texts[self.n - 1], (), "stop", 10, 5, "fake-agent")


def _parse(prompt: str):
    """The inverse of render_prompt for plain one-line turns: the (role, text) pairs under 'The call so far:'."""
    body = prompt.split("\n\n" + kf.HISTORY + "\n", 1)[1].rsplit("\n\n" + kf.ASK, 1)[0]
    out = []
    for line in body.split("\n"):
        label, _, text = line.partition(" ")
        out.append(({kf.AGENT: "agent", kf.CALLER: "caller"}[label], text))
    return out


def test_round_trip_from_a_saved_episode():
    """Play a whole episode with the trained-caller wrapper, save it as JSON the way the runner does, then rebuild the messages of every
    caller turn from the saved turns alone: the prompt the model was shown equals the render of those messages, and parses back to the turns."""
    brief = make_brief(SB, BugClass.NO_CONSENT, 5, TODAY)
    client = FakeClient("Hi, I want an oil change.", "Tomorrow at ten.", "My phone is 555-0142.", "Great, thanks, bye. <end_call>")
    caller = kf.KarenPromptCaller(client, brief, SB, TODAY, "karen")
    spec = EpisodeSpec(id="t", config_id=SB.id, planted=None, brief=checker.Brief(target=brief.target), seed=7, today=TODAY)
    agent = ScriptedAgent("Welcome, how can I help?", "Which day?", "And your phone number?", "Booked. Anything else?")
    saved = json.loads(json.dumps(run_episode(spec, SB, agent, caller)))
    saved_turns = saved["episode"]["turns"]
    assert [t["role"] for t in saved_turns] == ["caller", "agent"] * 4 and len(client.requests) == 4
    system = build_caller_prompt(brief, SB, TODAY)
    for i, request in enumerate(client.requests):
        before = saved_turns[: 2 * i]  # what the caller had heard when it spoke its i-th line
        messages = [{"role": "system", "content": system}]
        messages += [{"role": "assistant" if t["role"] == "caller" else "user", "content": t["text"]} for t in before] or [{"role": "user", "content": CONNECT}]
        shown = request["messages"][0]["content"]
        assert shown == kf.render_prompt(messages)
        if before:
            assert _parse(shown) == [(t["role"], t["text"]) for t in before]
        else:
            assert CONNECT in shown
    # the last caller line of the saved episode is the goodbye without the marker, and the training completion adds it back
    assert saved_turns[-2]["text"] == "Great, thanks, bye."
    assert kf.check_completion("Great, thanks, bye. <end_call>").endswith(END_CALL)
