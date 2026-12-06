# Design and Implementation of a Customer-Service Chatbot using Rule-Based NLP and TF-IDF

**A mini-project report**

| | |
|---|---|
| **Submitted by** | [Student Name] |
| **Roll number** | [Roll Number] |
| **Course** | [Course / Branch] |
| **Semester** | [Semester] |
| **Guide** | [Guide Name] |
| **College** | [College Name] |
| **Academic year** | [Year] |

> The company, orders and contact details used in this project are fictional.
> The report is a template: replace the bracketed fields with your own details.

---

## Abstract

Customer-support teams receive many repetitive questions about orders,
returns, refunds, shipping and account access. A conversational assistant can
answer these basic queries instantly and pass difficult cases to a human. This
project presents **Nimbus**, a customer-service chatbot for the fictional
online store NimbusCart, implemented in Python with no third-party libraries.

The system uses a hybrid of **rule-based intent patterns** and **TF-IDF cosine
similarity**. User messages are normalised, tokenised, filtered for stop words
and lightly lemmatised. Each intent in a JSON knowledge base is represented by
example phrases. The message is compared with those phrases using TF-IDF
vectors, cosine similarity and keyword overlap. A confidence threshold decides
whether to answer or fall back. The dialogue engine also supports **slot
filling** for order tracking, repeated-clarification handling and automatic
hand-off to a human after repeated failures.

The implementation contains 15 intents, a mock order repository, a command-line
interface, a small browser demo and 32 unit tests. On an in-project evaluation set of 75 labelled
utterances, the intent matcher achieved **100% accuracy and a macro F1 score of
1.000**. Because the patterns were refined during development, this result is a
sanity check rather than a claim of real-world accuracy. The project
demonstrates how classical NLP, clean software design and explicit dialogue
state can produce a useful, explainable chatbot without a large language model.

**Keywords:** chatbot, natural language processing, TF-IDF, cosine similarity,
intent classification, customer support, slot filling.

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Background and related concepts](#2-background-and-related-concepts)
3. [System analysis](#3-system-analysis)
4. [System design](#4-system-design)
5. [Implementation](#5-implementation)
6. [Testing and evaluation](#6-testing-and-evaluation)
7. [Results and discussion](#7-results-and-discussion)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Conclusion](#9-conclusion)
10. [References](#10-references)
11. [Appendix A - How to run the project](#appendix-a---how-to-run-the-project)

---

## 1. Introduction

### 1.1 Background

A chatbot is a program that holds a conversation with a user in natural
language. Customer service is one of the most common applications: users want
to know where an order is, how to return an item, why a payment failed or when
a refund will arrive. Many of these requests are short and repetitive, which
makes them a good fit for automation.

Large language models can produce fluent answers, but they are not the only
option. A small, classical NLP system is easier to explain, cheaper to run,
predictable and fully inspectable. This project explores that classical
approach.

### 1.2 Problem statement

Build a chatbot that can:

1. understand common customer-service questions expressed in different ways;
2. answer from a curated knowledge base;
3. remember a small amount of context, such as waiting for an order ID;
4. admit uncertainty instead of inventing an answer;
5. hand the conversation to a human when automation fails.

### 1.3 Objectives

- To design a modular chatbot using Python's standard library.
- To apply core NLP steps: normalisation, tokenisation, stop-word removal and
  stemming/lemmatisation.
- To implement intent matching using TF-IDF and cosine similarity.
- To support a multi-turn order-tracking flow with slot filling.
- To test the system with unit tests and a labelled evaluation set.
- To document the design, algorithm, results and limitations in a report.

### 1.4 Scope

**Included:** English text input, 15 customer-support intents, mock order
lookup, fallback handling, human hand-off, a CLI and a local browser demo.

**Excluded:** real payment or order APIs, authentication, voice input,
multilingual input, learning from user feedback and a production web
deployment.

---

## 2. Background and related concepts

### 2.1 Types of chatbots

| Type | How it works | Strength | Limitation |
|---|---|---|---|
| Rule-based | Hand-written rules or pattern matching | Predictable, easy to debug | Brittle phrasing |
| Retrieval-based | Selects a reply from a knowledge base using similarity | Controllable, data-light | Limited to known replies |
| Generative / ML | Learns from data or generates text | Flexible | Needs data/compute, can hallucinate |

Nimbus is mainly **retrieval-based with rule-based structure**: the intent
patterns act as rules, while TF-IDF provides fuzzy retrieval.

### 2.2 NLP preprocessing

Raw text is noisy. The project applies:

- **Normalisation:** lower-case, expand contractions, remove punctuation.
- **Tokenisation:** split into words and numbers.
- **Stop-word removal:** remove low-information words.
- **Lemmatisation/stemming:** reduce inflected forms to a shared form, e.g.
  `shipping`, `shipped` and `ships` -> `ship`.

The stemmer is deliberately small. A domain lexicon handles important
customer-service words correctly, and a conservative suffix stripper handles
the rest. This is easier to explain than a full Porter stemmer and avoids many
over-stemming errors.

### 2.3 TF-IDF

TF-IDF (Term Frequency - Inverse Document Frequency) gives high weight to
words that are frequent in one document but rare across the collection.

```text
tf(t, d)  = 1 + log(count(t, d))
idf(t)    = log((1 + N) / (1 + df(t))) + 1
weight    = tf(t, d) × idf(t)
```

where `N` is the number of documents and `df(t)` is the number of documents
containing term `t`.

### 2.4 Cosine similarity

Each document and the query are represented as vectors. Cosine similarity
measures the angle between them:

```text
cos(q, d) = (q · d) / (||q|| × ||d||)
```

It ignores vector length, so a short query can still match a longer pattern.
The project also adds a keyword-overlap term and a small exact-phrase bonus.

---

## 3. System analysis

### 3.1 Existing systems

Commercial support bots are often integrated with CRM systems, order
databases and human-agent dashboards. They may use large language models or
intent classifiers trained on thousands of labelled messages. They are
powerful but complex and expensive for a small demo.

### 3.2 Proposed system

Nimbus is a lightweight, local alternative:

- a JSON knowledge base instead of a database;
- TF-IDF instead of a trained neural network;
- explicit dialogue state instead of a probabilistic context model;
- a CLI plus a small standard-library web demo instead of a production
  dashboard.

This makes every decision visible, which is ideal for a college project.

### 3.3 Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Accept a text message and return a text reply. |
| FR2 | Identify the intent from a set of 15 support intents. |
| FR3 | Answer from the knowledge base with a confidence score. |
| FR4 | Ask for an order ID when the user asks about an order. |
| FR5 | Look up a mock order and show status, ETA, carrier and tracking. |
| FR6 | Fall back when confidence is low. |
| FR7 | Offer human contact details after repeated failures. |
| FR8 | Provide a one-shot mode, a demo mode, an interactive CLI and an optional browser demo. |

### 3.4 Non-functional requirements

- **Portability:** Python 3.10+ and the standard library only.
- **Explainability:** every reply can report its intent and confidence.
- **Maintainability:** data is separated from logic; each module has one job.
- **Testability:** pure functions and dependency injection make unit tests easy.
- **Privacy:** no external API calls and no data leaves the machine.

### 3.5 Feasibility

- **Technical:** Python is available on ordinary laptops; no GPU is needed.
- **Economic:** no paid services or libraries.
- **Operational:** a support team can edit JSON without touching code.
- **Time:** the core system is small enough for a semester mini-project.

---

## 4. System design

### 4.1 Architecture

```text
                 +------------------------------+
   User text --> |  main.py (CLI) / web_app.py  |
                 +--------------+---------------+
                                |
                            v
                 +----------------------+
                 |  SupportBot          |
                 |  (engine.py)         |
                 |                      |
                 |  pending order slot  |
                 |  fallback counter    |
                 |  response rotation   |
                 +--+--------+--------+--+
                    |        |        |
        +-----------+        |        +------------+
        v                    v                     v
+---------------+   +------------------+   +-----------------+
| nlp.py        |   | matcher.py       |   | orders.py       |
| normalise     |   | TF-IDF           |   | order-ID        |
| tokenise      |   | cosine ranking   |   | extraction      |
| stop words    |   | keyword overlap  |   | mock lookup     |
| stem/lemma    |   +--------+---------+   +--------+--------+
+---------------+            |                      |
                             v                      v
                    +----------------+      +----------------+
                    | intents.json   |      | orders.json    |
                    +----------------+      +----------------+
```

The CLI and the web server are thin shells. All conversation logic lives in
`SupportBot`, and all domain data lives in JSON. This separation makes it
possible to reuse the engine in both interfaces without changing the NLP code.

### 4.2 Data flow

1. The user enters a message.
2. `extract_order_id` checks for an explicit or contextual order ID.
3. If an order ID is pending, the dialogue manager treats the message as a
   slot value unless the user changes topic.
4. Otherwise, `IntentMatcher` preprocesses the text and scores every intent.
5. The engine routes the winning intent:
   - ordinary intent -> response from the knowledge base;
   - order-status intent -> ask for an ID or look it up;
   - human intent -> hand-off message;
   - low confidence -> fallback;
   - repeated fallback -> automatic hand-off.
6. A `BotReply` object returns the text, intent, confidence and hand-off flag.

### 4.3 Knowledge-base schema

```json
{
  "tag": "refunds",
  "patterns": ["where is my refund", "how long do refunds take"],
  "responses": ["Refunds go back to the original payment method ..."]
}
```

Support metadata (email, phone, hours) is stored once and injected into
response templates with `{email}`, `{phone}` and `{hours}`.

### 4.4 Dialogue state

The state is intentionally small:

```python
_pending_intent   # e.g. "order_status"
_pending_attempts # how many times the bot has asked for an order ID
_fallback_count   # consecutive low-confidence messages
_response_index   # rotates responses to avoid repetition
```

This is enough to demonstrate **multi-turn dialogue** without a complex
dialogue-state tracker.

---

## 5. Implementation

### 5.1 Development environment

| Item | Value |
|---|---|
| Language | Python 3.10+ (tested on 3.14) |
| Libraries | Standard library only |
| Interface | Command line + optional browser demo |
| Testing | `unittest` |
| Data format | JSON |

### 5.2 Module responsibilities

| Module | Responsibility |
|---|---|
| `supportbot/nlp.py` | Text normalisation, tokenisation, stop words, stemming |
| `supportbot/knowledge.py` | Load and validate `intents.json` |
| `supportbot/matcher.py` | Build TF-IDF vectors, score intents, threshold |
| `supportbot/orders.py` | Extract order IDs, load and look up orders |
| `supportbot/engine.py` | Dialogue state, routing, fallback, hand-off |
| `main.py` | CLI, one-shot mode, demo mode |
| `web_app.py` | Optional standard-library HTTP server and JSON chat API |
| `web/index.html` | Browser chat UI (HTML, CSS and JavaScript) |
| `tools/evaluate.py` | Accuracy, precision, recall, F1 and failure analysis |

### 5.3 Core algorithm

```text
function respond(message):
    text <- trim(message)
    if text is empty: return clarification

    match <- matcher.match(text)
    order_id <- extract_order_id(text, allow_bare = waiting_for_order)

    if waiting_for_order:
        if order_id: return look_up(order_id)
        if user changes topic or gives up:
            clear pending state
        else:
            increment attempts
            if attempts >= 2: return handoff()
            return ask_for_order_id()

    if order_id and (no intent or intent = order_status):
        return look_up(order_id)

    if no intent:
        fallback_count <- fallback_count + 1
        if fallback_count >= 2: return handoff()
        return fallback_response

    if intent = order_status:
        set pending order state
        return ask_for_order_id()

    return response_for(intent)
```

### 5.4 Intent scoring

For each intent:

```text
cosine  = max cosine(query, pattern) over all patterns of that intent
overlap = weighted fraction of query terms present in the intent's vocabulary
bonus   = 0.12 for an exact pattern match, 0.05 for a contained phrase
score   = 0.72 × cosine + 0.28 × overlap + bonus
```

The best score is compared with the threshold. The default threshold is 0.30
and can be changed from the CLI.

### 5.5 Order slot filling

`extract_order_id` recognises:

- `ORD-1001`
- `ORD 1001`
- `#1001`
- a bare four-digit number such as `1001`, but only while the bot is waiting
  for an order ID.

The bare-number rule avoids treating unrelated numbers as order references.
After lookup, the bot displays the item, status, detail, ETA, carrier and
tracking ID.

### 5.6 Fallback and hand-off

Two consecutive low-confidence messages produce a hand-off message with the
support email, phone number and hours. A user can also ask for a human
directly. This is a simple safety net: the bot does not pretend to know
something it does not.

### 5.7 Interfaces

The CLI supports:

```bash
python main.py                 # interactive chat
python main.py --demo          # scripted conversation
python main.py --once "..."    # one message
python main.py --debug         # show intent and confidence
```

The optional browser demo uses `http.server` from the standard library:

```bash
python web_app.py              # http://127.0.0.1:8000
```

`web_app.py` serves a single-page chat UI and a small JSON API
(`POST /api/chat`). Each browser session gets its own `SupportBot`, so order-ID
state is isolated between users. The demo keeps sessions in memory and is not
intended for production.

---

## 6. Testing and evaluation

### 6.1 Test strategy

The project uses four levels of checking:

1. **Unit tests** for pure functions (normalisation, stemming, order-ID
   extraction, repository lookup).
2. **Component tests** for the matcher (does a query map to the expected
   intent?).
3. **Dialogue tests** for the engine (slot filling, topic change, fallback,
   hand-off and reset).
4. **API tests** for the browser demo (page serving, chat endpoint, session
   isolation and request validation).

### 6.2 Unit-test results

```text
Ran 32 tests in 0.555s

OK
```

The suite covers:

- contraction expansion and punctuation cleaning;
- stop-word removal and domain lemmatisation;
- protected endings (`status`, `address`, `business`);
- explicit and contextual order-ID extraction;
- case-insensitive order lookup;
- intent matching for greetings, orders, returns, refunds, shipping, payment,
  cancellation, warranty, account, hours and human hand-off;
- multi-turn order tracking;
- unknown order IDs;
- topic change while a slot is pending;
- repeated fallbacks and hand-off;
- state reset;
- browser API page serving, chat flow, session isolation and validation.

### 6.3 Intent evaluation

The evaluation set contains **75 utterances**, five per intent, in
`data/evaluation_set.json`. It is separate from the unit tests.

```text
Examples : 75
Correct  : 75
Accuracy : 100.00%
Macro F1 : 1.000
```

All 15 intents reached precision = recall = F1 = 1.00 on this set.

| Intent | Example utterance |
|---|---|
| greeting | "Hi, I have a question" |
| goodbye | "That's all for now" |
| thanks | "Thanks for the help" |
| order_status | "When will my order get here?" |
| returns | "What is your return window?" |
| refunds | "My refund hasn't arrived" |
| shipping | "How much is delivery?" |
| payment | "Can I pay using UPI?" |
| cancel_order | "Can I still cancel?" |
| warranty | "The product broke, can it be repaired?" |
| account | "My account is locked" |
| product_info | "Is the blue shirt in stock?" |
| contact_human | "Connect me with an agent" |
| business_hours | "What time do you close?" |
| complaint | "I received the wrong item" |

### 6.4 Interpreting the result

A perfect score on a small, self-authored set is **not** evidence of perfect
real-world performance. The patterns were refined during development, and the
evaluation examples resemble the pattern vocabulary. The correct conclusion is
that the implementation behaves consistently on its own specification.

A stronger study would collect messages from real users, split them into
development and held-out test sets, and report confidence intervals. That is
listed as future work.

---

## 7. Results and discussion

### 7.1 Sample conversation

```text
You: Hi
Bot: Hi! I'm Nimbus, the NimbusCart support assistant. I can help with orders,
     returns, refunds, shipping and more. What do you need?

You: Where is my order?
Bot: I can check that for you. Please share your order ID (for example ORD-1001).

You: ORD-1002
Bot: Order ORD-1002 - Trailblazer Running Shoes
     Status: In transit
     Details: The package has left the local sorting centre.
     Estimated delivery: 2-3 business days
     Carrier: Nimbus Express | Tracking: NX-1002-IN

You: What is your return policy?
Bot: We accept returns within 30 days of delivery if the item is unused and in
     its original packaging. Start a return from Account > Orders > Return, or
     share your order ID and I will point you to the next step.

You: I need a human agent
Bot: I will connect you with a person. You can reach NimbusCart support at
     support@nimbuscart.example or +91 1800-555-0199.
     Hours: Monday-Friday, 9:00 AM-6:00 PM IST.
```

### 7.2 What works well

- The modular design keeps NLP, matching, orders and dialogue separate.
- The confidence score makes the bot's decision visible in `--debug` mode.
- The order slot demonstrates real multi-turn behaviour.
- The fallback and hand-off avoid confident nonsense.
- The system is fully local and reproducible.

### 7.3 What the evaluation does not show

- Robustness to typos, slang, code-mixed language or very long messages.
- Performance on rare intents that are not in the knowledge base.
- Whether a real user finds the replies helpful.
- Security and privacy risks of storing real conversations.

These are discussed next.

---

## 8. Limitations and future work

### 8.1 Limitations

1. **English only.** The preprocessing and patterns are English-specific.
2. **Small knowledge base.** Fifteen intents cannot cover all support cases.
3. **Vocabulary mismatch.** A synonym that is absent from the patterns may
   fall back.
4. **No learning.** The bot does not improve from corrections or logs.
5. **Mock data.** Orders are read from a JSON file, not a real commerce API.
6. **No authentication.** The demo does not verify that a user owns an order.
7. **Demo web server.** The browser UI uses in-memory sessions and has no
   TLS, authentication or production hardening; there is no mobile app.

### 8.2 Future enhancements

- Harden and deploy the browser demo (for example with FastAPI, persistent
  sessions, authentication and rate limiting).
- Connect the order repository to a real database or commerce API.
- Add authentication and rate limiting before exposing order details.
- Add a typo-tolerant fuzzy match or character n-grams.
- Replace TF-IDF with sentence embeddings or a small trained classifier and
  compare the results.
- Add multilingual support using language detection and translated patterns.
- Log conversations with consent and build a human-agent dashboard.
- Evaluate with independently collected, held-out messages.

---

## 9. Conclusion

This project demonstrates that a useful customer-service chatbot does not
require a large model. A clean NLP pipeline, TF-IDF cosine similarity, a
curated knowledge base and a small amount of dialogue state can answer common
questions, track an order across turns and hand off gracefully when unsure.
The implementation is dependency-free, tested and documented. It is a good
foundation for learning both classical NLP and practical chatbot design, and
it leaves clear paths toward web deployment, real data and learned models.

---

## 10. References

1. Jurafsky, D. and Martin, J. H. *Speech and Language Processing* (3rd ed.
   draft). Pearson.
2. Manning, C. D., Raghavan, P. and Schütze, H. *Introduction to Information
   Retrieval*. Cambridge University Press, 2008.
3. Salton, G. and McGill, M. J. *Introduction to Modern Information
   Retrieval*. McGraw-Hill, 1983.
4. Porter, M. F. "An algorithm for suffix stripping." *Program*, 14(3),
   130-137, 1980.
5. Bird, S., Klein, E. and Loper, E. *Natural Language Processing with
   Python*. O'Reilly, 2009.
6. Python Software Foundation. *The Python Standard Library*.
   https://docs.python.org/3/library/
7. Russell, S. and Norvig, P. *Artificial Intelligence: A Modern Approach*.
   Pearson, 4th edition, 2020.

---

## Appendix A - How to run the project

```bash
cd customer-service-chatbot

# Interactive chat
python main.py

# One-shot question with debug information
python main.py --once "Where is my order?" --debug

# Scripted demo
python main.py --demo

# Optional browser demo (open http://127.0.0.1:8000)
python web_app.py

# Unit tests
python -m unittest discover -s tests -v

# Intent evaluation
python tools/evaluate.py --show-failures
```

No third-party packages are required.

---

## Appendix B - Report checklist for submission

- [ ] Replace all bracketed placeholders on the title page.
- [ ] Add your college logo if required.
- [ ] Export this Markdown to PDF or Word using your college template.
- [ ] Attach screenshots of `python main.py --demo`, the browser demo and the
      test output.
- [ ] Include the project source as an appendix or submit it separately.
- [ ] Read `docs/VIVA_QUESTIONS.md` before the presentation.
