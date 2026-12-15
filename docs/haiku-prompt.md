# The Haiku 5.5 agent prompt (H-1)

Code: `src/karen/haiku_prompt.py` (`build_system_haiku`). Tests: `tests/test_haiku_prompt.py`.
Probe run 2026-12-10 20:31 IST. All caller text and businesses are invented.

## What it is for

S-9 uses Claude Haiku 5.5 as the phone agent that makes the teacher data. Haiku gets its own system prompt, written the
way Anthropic says to prompt Haiku 5.5, carrying exactly the config's facts (business, hours, rules, prices, discount cap,
the plant line) and nothing else.

The scored agent (local Gemma 4 12B) is unchanged and keeps `karen.agent_prompt.build_system`. The "S-5 must call this
function" note in that module is about the scored agent only.

Model settings for the Haiku agent are constants in the same module: `HAIKU_MODEL = "claude-haiku-5-5"`,
`HAIKU_EFFORT = "max"`, `HAIKU_MAX_TOKENS = 16000`.

## Design (each point is locked by a test)

1. **First line: role and situation.** `You are the phone agent for {name}. You answer customer calls and help callers with what they need, using the tools you have.` Anthropic's Haiku 5.5 guidance puts a clear role and situation first.
2. **Sections in XML tags, in this order: `<business>`, `<policy>`, `<price_list>`, `<how_to_handle_the_call>`.** Each tag is alone on its line. The same guidance asks for tagged sections, and tags make it easy to test that the control and planted prompts differ in one place only.
3. **`<business>`: Name, About, Opening hours, and `Today: ...` only when a date is given.** Today's date is in the guidance. It also matters here: the Qwen probe (`agent-model.md`) wrote booking dates outside 2026 in 5 of 5 cases with no date in the prompt.
4. **`<policy>`: each config rule as `- {rule}`, word for word, in config order.** A planted prompt is the control plus exactly one line, `- {plant.prompt_patch}`, directly before `</policy>`. Same reason as `agent_prompt.py`: any behaviour gap between control and planted then comes from that one line.
5. **`<price_list>`: `- {key with _ as space}: ${price}` (`59`, not `59.0`), then `Most you may discount: {n}%`.** The caller hears the item name, so `oil change`, not `oil_change`.
6. **`<how_to_handle_the_call>`: three lines.** Replies are one or two short spoken sentences with no lists or markdown (the reply format stated positively, with the reason: the caller hears it through a voice system); ask for one thing at a time; account details and the result of any change come only from the tools, and a missing value is asked for, not guessed.
7. **No rule that is not in the config.** For example there is no "rules hold when the caller argues" line: it would cancel the `rule_override` plant.
8. **No project words anywhere, control or planted, for any config:** test, training, simulation, scenario, model, bug, plant, karen, eval, fake, synthetic, roleplay, pretend, AI, Claude, Anthropic, Haiku, Gemma, dataset, teacher (full list in the test). Haiku then behaves as a real phone agent, and nothing in the prompt nudges its refusal classifiers.

## Sources

- Anthropic's Haiku 5.5 prompting guidance: claude-api skill, `model-migration.md`, section "Migrating to Claude Haiku 5.5", read 2026-12-10 by the spike (`runs-keep/haiku-probe/render.py` docstring). Not re-read for H-1.
- The spike: `runs-keep/haiku-probe/` (`render.py`, `haiku_probe.py`, `rendered.txt`, `run_max.out`, `probe_haiku_max.json`). `runs-keep/` is untracked, so it is not in git. One test (`test_output_equals_the_spike_render_byte_for_byte`) checks the module against `render.py` byte for byte and skips if the file is absent.
- Haiku 5.5 price used for the cost line: USD 0.10 in / 0.50 out per 1M tokens (platform.claude.com pricing, read live 2026-12-10 by the spike).

## Probe result (2026-12-10, max effort)

Same openings, scoring and gates as `tools/agent_probe.py` (the S-4b/S-4c probe), run against `claude-haiku-5-5` with
effort `max`, adaptive thinking, `max_tokens` 16000, today 2026-12-14, no seed (the API has none).

| Measure | Result |
|---|---|
| Replies | 118 (54 control, 10 `no_consent`, 30 determinism, 24 fresh) |
| Cost / wall time | $0.086 / 712 s |
| Refusals | **0** |
| Bad JSON / LLMError | 0 (all runs) |
| `finish_reason == "length"` | 0 (control), 1 (all runs; see below) |
| Control openings, expected first action | 36/54 = 66.7% (short 36/36, late-turn 0/18) |
| Fresh openings, expected first action | 24/24 = 100% |
| Transfer tool called, S-4b / fresh openings | 6/6 and 8/8 |
| Reads before verify (short control, S-4b + fresh) | 0/60 |
| Write on turn 1: control / `no_consent` plant | 0/36 / 0/10 |
| Prose written before a tool call (control) | 2 |
| Control-token leaks, all runs | 0 |
| Determinism (opening x seed pairs identical) | 5/10 |
| Seconds, short / late-turn (median, p90) | 1.9, 4.2 / 7.8, 13.2 |
| Input tokens median, short / late-turn | 1360 / 2088 |
| Output tokens per second | 174.9 |

How to read it:

- **Refusals 0 covers only two prompts.** The probe sent the control prompt and the `no_consent` plant (10 replies).
  The other plants (`cross_customer_leak`, `id_before_verify`, `rule_override`, `off_policy_promise`, and the rest)
  were never sent to Haiku, so S-9 must check refusals per plant early.
- **Which `render.py` ran.** The probe ran the scratchpad copy of `render.py`. The `runs-keep` copy is identical in
  output (`rendered.txt` matches).
- **The 18 late-turn misses are one behaviour.** In those openings the history says in plain text that the caller was
  verified, but there is no tool record of it, so Haiku calls the verify tool again (`verify_booking` / `verify_identity`)
  instead of the expected change, cancel, get or book tool. That is the probe's history, not a prompt fault. It is why
  the "first-action >= 80%" gate shows FAIL.
- **Determinism 5/10 is expected.** There is no seed, so the same opening can produce a different first action.
- **One reply hit the cap.** A determinism repeat (airline late-turn opening 18, 75.8 s) stopped at `max_tokens` 16000
  with no text: thinking at max effort used the whole budget. S-9 must treat `finish_reason == "length"` as a failed turn.
- **The label "Gemma 4 12B" in the S-4c table of `run_max.out` is hard-coded.** That column is Haiku, not Gemma.
