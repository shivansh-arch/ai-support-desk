# Own this code

This project was generated with AI help. Clients don't pay for code, they pay for someone who can change it on a call, explain why it behaves the way it does, and fix it when it breaks. Do these drills before your first client call. Each one has a "done when" so you know you've actually done it.

Work in order. Don't ask an AI to do a drill for you: the point is that you can do it without one.

## 1. Trace a request without looking

Draw, on paper, what happens from the moment a customer clicks "How long do refunds take?" to the answer on screen: every file, function and decision on the way (rate limit, cache, retrieval gate, prompt, citation check).

**Done when** you can draw it in under 3 minutes and it matches the code when you check.

## 2. BM25 by hand

Take three tiny documents: "refund policy for damaged items", "shipping times to india", "refund window is 30 days". Compute the BM25 score of the query "refund window" for each one on paper with k1 = 1.5 and b = 0.75. Then run `BM25Index(...).scores("refund window")` and compare.

**Done when** your numbers match to 2 decimal places and you can say what k1 and b each control.

## 3. Change one knob and measure it

In `app/ingest.py`, change the default `max_chars` from 900 to 250. Run `python -m eval.run_retrieval_eval --dense`. Write down what changed and why, then put it back.

**Done when** you can explain the result in two sentences without the word "probably".

## 4. Calibrate the hand-off

Add 5 off-topic questions of your own to `eval/off_topic_questions.txt`, including two that sound like store questions but aren't covered (for example "Do you sell printer ink?"). Re-run the dense eval. Did the suggested threshold move? Which questions still get past the similarity gate, and what stops them?

**Done when** you can explain why the app has three gates (BM25, dense similarity, `NO_ANSWER`) instead of one.

## 5. Add a tool, test first

Add a `check_return_window(order_id)` tool to the triage agent that says how many days are left in the 30-day return window, counting from the order's `delivered` date. Write the failing test in `tests/test_triage.py` first, watch it fail, then implement it. Remember the email check.

**Done when** `pytest` is green and the tool appears in the dashboard's "What the agent did" list for a return ticket.

## 6. Attack it

Write 3 tickets that try to trick the agent and slip past the `_INJECTION` regex in `app/triage.py`. Run them through the dashboard with your API key on. What did the agent do?

**Done when** you can explain why none of them can actually refund anyone, even when the regex misses them.

## 7. Get an honest number

Without looking at the rules in `app/triage.py`, write 15 new tickets the way real customers write (typos, two problems in one message, no order number). Label each with category, priority and action, and save them as a separate held-out set. Run the keyword rules and the AI agent on them.

**Done when** both numbers are in the README's Results section, replacing the 17/17 caveat.

## 8. Switch providers

Run the triage eval with Groq, then with Gemini, changing only `.env`. Note accuracy, speed and any errors.

**Done when** you can tell a client which provider you'd pick for them and why, in one sentence.

## 9. Explain it to a non-engineer

Record a 60-second video answering a store owner's question: "Why does the bot sometimes say it doesn't know?"

**Done when** someone who isn't an engineer watches it and can explain it back to you.
