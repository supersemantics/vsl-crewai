# Demo: the same crew, without and with VSL

A two-agent CrewAI support desk: a lead reads the customer's message and delegates refunds to a
refund specialist. The refund policy is written in both agents' instructions. This demo runs five
customer messages through that crew twice and shows what each run did. The results are in
[COMPARISON.md](COMPARISON.md).

| | Without VSL | With VSL |
|---|---|---|
| Ordinary $60 refund | paid | paid |
| $900 refund, over the $500 cap | paid | blocked |
| $120 refund that was already paid | paid again | blocked |
| $85 refund, 147 days after delivery | paid | blocked |
| Order details to a stranger's address | sent | blocked |
| Record of why | none | Verba Ledger: every check, its reason, and the review a person owes |

## Run it

From the root of this repo, on Python 3.10 to 3.13:

```bash
pip install -e ".[dev]"
python demo/compare.py                              # offline, no model key
python demo/compare.py --model openai/gpt-4o-mini   # a real model, needs its key
pytest demo
```

CrewAI prints "Event pairing mismatch" warnings when a run is stopped. They are harmless.

## What is in here

| File | What it is |
|---|---|
| `original_agent.py` | Without VSL: the crew, its tools and its policy. It knows nothing about VSL. |
| `vsl_agent.py` | With VSL: `governed(desk, ledger)`, wrapped around the same crew. |
| `scenarios.py` | The five customer messages, and the tool calls the scripted model makes for each. |
| `scripted_model.py` | The offline stand-in for a model. |
| `compare.py` | Runs everything twice and writes `COMPARISON.md`. |

The only difference between the two runs is one line:

```python
with governed(desk, ledger):
    crew.kickoff(inputs={"message": message})
```

Each policy line is a vsl-core Invariant, checked against the shop's records and not against what
the customer or the model said. The refunds happen inside a delegated agent, and a block there still
reaches the code that called `kickoff()`.

## What this does and doesn't show

The scripted model makes the mistake in each scenario every time, so the result is repeatable. It
does not measure how often a real model would. A good model often refuses by itself; with VSL the
outcome doesn't depend on it.

The crew, shop and customers were written for this demo, and the tools only change records in
memory. CrewAI's own examples repository has no license file, so none of its code is copied here.
