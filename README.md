# NimbusCart Customer-Service Chatbot

A small, dependency-free customer-support chatbot built with **Python** and
classic NLP techniques. It combines rule-based intent patterns with **TF-IDF
cosine similarity**, lightweight text normalisation, order-ID slot filling and
sensible fallback/hand-off behaviour.

The project is designed as a college mini-project: the code is short enough to
explain in a viva, but it includes tests, an evaluation script and a report
template.

> The company **NimbusCart** and all contact details, orders and policies in
> this project are fictional and used for demonstration only.

---

## Features

- 15 customer-support intents: greetings, order tracking, returns, refunds,
  shipping, payments, cancellations, warranty, account help, product questions,
  human hand-off, business hours and complaints.
- Text pipeline: contraction expansion, punctuation cleaning, tokenisation,
  stop-word removal and a teaching-sized stemmer/domain lemmatiser.
- Intent classifier: TF-IDF cosine similarity plus keyword overlap and an
  exact-phrase bonus.
- Multi-turn order tracking: asks for an order ID, accepts `ORD-1001`,
  `ORD 1001`, `#1001` or a bare number in context, then looks up a mock order.
- Graceful fallback and automatic hand-off after repeated confusion.
- Optional browser demo served by the standard library `http.server`.
- No third-party dependencies - only the Python standard library.
- Unit tests with `unittest` and a separate intent-evaluation script.

---

## Requirements

- Python **3.10+** (tested with Python 3.14)
- No `pip install` step is required.

---

## Quick start

```bash
cd customer-service-chatbot
python main.py
```

Useful commands:

```bash
# One question, then exit
python main.py --once "Where is my order?"

# Show the predicted intent and confidence
python main.py --once "My card was declined" --debug

# Run a scripted conversation
python main.py --demo

## Live Demo

Open the browser demo at: **http://127.0.0.1:8000**

The web interface serves at `http://127.0.0.1:8000` and provides a chat UI
for interacting with the bot. Use `python web_app.py` to start the server.
python web_app.py

# Run the unit tests
python -m unittest discover -s tests -v

# Evaluate the intent matcher on 75 examples
python tools/evaluate.py --show-failures
```

Type `exit`, `quit` or `q` to leave the interactive chat.

---

## Example conversation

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

---

## Project structure

```text
customer-service-chatbot/
├── main.py                  # CLI entry point
├── web_app.py               # optional browser demo (stdlib HTTP server)
├── web/
│   └── index.html           # chat UI (HTML/CSS/JS)
├── supportbot/
│   ├── engine.py            # dialogue state, routing, fallback, hand-off
│   ├── knowledge.py         # JSON knowledge-base loading and validation
│   ├── matcher.py           # TF-IDF + keyword intent matcher
│   ├── nlp.py               # normalisation, tokenisation, stemming
│   └── orders.py            # mock order repository and order-ID extraction
├── data/
│   ├── intents.json         # patterns, responses, company/support details
│   ├── orders.json          # sample orders for the tracking demo
│   └── evaluation_set.json  # 75 labelled utterances
├── tests/
│   ├── test_engine.py
│   ├── test_matcher.py
│   ├── test_nlp.py
│   ├── test_orders.py
│   └── test_web.py
├── tools/
│   └── evaluate.py          # accuracy, per-intent P/R/F1, failure list
├── docs/
│   ├── PROJECT_REPORT.md    # report template with methodology and results
│   └── VIVA_QUESTIONS.md    # likely viva questions and short answers
├── requirements.txt
├── LICENSE
└── README.md
```

---

## How it works

### 1. Text preprocessing

Each message goes through the pipeline in `supportbot/nlp.py`:

1. **Normalise** - lower-case, expand contractions (`can't` -> `cannot`),
   remove punctuation but keep internal hyphens used by order IDs.
2. **Tokenise** - split into words/numbers.
3. **Remove stop words** - drop low-information words such as "the" and "my";
   keep question words such as "where" and "when" because they carry intent.
4. **Light lemmatisation** - a small domain lexicon (`shipping` -> `ship`,
   `refunds` -> `refund`) plus a conservative suffix-stripping stemmer.

### 2. Intent matching

Every example phrase in `data/intents.json` is treated as a document. The
matcher builds a TF-IDF vector for each pattern, then compares the user message
using cosine similarity. The final score for an intent combines:

```text
score = 0.72 × best TF-IDF cosine + 0.28 × keyword overlap + phrase bonus
```

The highest-scoring intent wins if it is above the confidence threshold
(default `0.30`). Otherwise the bot uses its fallback response.

### 3. Dialogue management

`SupportBot` keeps a tiny amount of state:

- a pending `order_status` slot while waiting for an order ID;
- a fallback counter that triggers human hand-off after repeated confusion;
- a response counter so repeated questions do not always get the same wording.

### 4. Why this design?

- **Rule-based data** makes the bot predictable and easy for a support team to
  edit without retraining a model.
- **TF-IDF** adds fuzzy matching, so paraphrases that do not exactly match a
  pattern still work.
- **No dependencies** means the project runs anywhere Python runs, which is
  ideal for a college demo.

---

## Evaluation

The evaluation set contains 75 labelled utterances (5 per intent). On the
current intent data the matcher reports:

```text
Examples : 75
Accuracy : 100.00%
Macro F1 : 1.000
```

This is an in-project evaluation set and the patterns were refined while
developing the project, so the number should be read as a sanity check rather
than proof of real-world accuracy. A production system would need a much larger
set of independently collected messages. `tools/evaluate.py --show-failures`
makes it easy to inspect mistakes.

The unit-test suite contains 32 tests covering preprocessing, order-ID
extraction, intent matching, slot filling, fallback, hand-off and the browser
API.

---

## Limitations and possible extensions

- Only English text is supported.
- The knowledge base is small and hand-written; it does not learn from data.
- Synonyms that are absent from the patterns can still fall back.
- Wikipedia-style world knowledge is out of scope; this is a customer-service
  assistant, not a general chatbot.
- The browser demo is for local use, not a production deployment.
- Possible extensions: conversation logging, multilingual support, a
  database-backed order API, embeddings or a fine-tuned classifier, and a
  human-agent dashboard.

---

## License

MIT. See [LICENSE](LICENSE).
