# Commerce Assist — AI E-commerce Support Agent

A product-oriented prototype for routine e-commerce support: product discovery, order status, policy lookup, and human escalation. It demonstrates an LLM tool-calling loop with a working, transparent offline demo. All inventory, orders, and policies are fictional.

## Live demo

[Open Commerce Assist on GitHub Pages](https://roshni104.github.io/ai-ecommerce-support-agent/).

The hosted browser edition (`index.html`) works without Python, installation, or API credentials. It uses deterministic tool calls and fictional data, not live LLM inference. Try product discovery, DEMO1001 order tracking, policy lookup, simulated escalation, and the 12 scenario evaluation. Download the HTML file to open it offline.

## Run locally

```bash
python -m venv .venv
# Activate .venv using the command for your operating system
python -m pip install -r requirements.txt
python app.py
```

Keep the terminal running, then open http://127.0.0.1:8051 (local only). The offline mode is available immediately, with no API account required.

Optional live mode: configure `OPENAI_API_KEY` and `OPENAI_MODEL` in the server environment using a model that supports Chat Completions function calling, then restart the app. Never commit API keys. Live calls may incur costs.

## Features
- Budget-based catalogue search, stock-aware product recommendations, demo order tracking and return/shipping/payment FAQs.
- Bounded agent loop with four schema-defined tools and server-side dispatch.
- Conversation context, validation, escalation recommendation and tool-call trace.
- REST endpoints for chat, configuration health, and scenario evaluation.
- Responsive support workspace with query examples and an evaluation panel.

## Architecture
Customer message → Flask REST endpoint → agent planner (demo or LLM API) → validated tools → grounded response + trace. The browser never receives the API key. Writes, payments and actual support tickets are intentionally out of scope.

## Evaluation
```bash
python app.py --self-test
```
The 12 scenario checks cover inventory, budgets, order status, missing and unknown IDs, policies and escalation. Additional checks cover malformed tool inputs, conversation context and HTTP endpoint behavior. Offline tests validate the deterministic adapter, not model accuracy. Live LLM mode requires a valid API account and must be evaluated separately.

## Product goals
Reduce repeat support queries while maintaining accurate product and policy information. A production version would measure first-contact resolution, escalation rate, grounded-answer accuracy, customer satisfaction and latency. It would also integrate authenticated store APIs and a help desk.

## Stack
Python, Flask, REST APIs, LLM function/tool calling, JSON, HTML, CSS, JavaScript and pytest-compatible assertions.
