# Viva Questions and Short Answers

A quick revision sheet for the project presentation. Each answer is short
enough to say aloud, with a pointer to the relevant file.

---

**1. What is a chatbot?**

A program that holds a conversation with a user in natural language. This
project builds a text-based customer-support chatbot.

**2. Is your chatbot rule-based or machine-learning based?**

It is a hybrid. Intent examples are hand-written rules, but matching uses
TF-IDF cosine similarity, which is a classical information-retrieval technique.
It does not train a neural network.

**3. Why did you not use a large language model?**

A large model needs more compute, can hallucinate, and is harder to explain.
The project goal was to demonstrate core NLP and chatbot design. A small
retrieval-based bot is predictable, private and dependency-free.

**4. What are the main modules?**

`nlp.py` (preprocessing), `matcher.py` (intent scoring), `orders.py` (order-ID
extraction and lookup), `engine.py` (dialogue management), `main.py` (CLI) and
`web_app.py` (optional browser demo). Data lives in `intents.json` and
`orders.json`.

**5. Explain your text-preprocessing pipeline.**

Normalise (lower-case, expand contractions, remove punctuation), tokenise,
remove stop words, then apply a small domain lexicon and a conservative
suffix-stripping stemmer. For example, "Where are my orders?" becomes
`["where", "order"]`.

**6. Why remove stop words?**

Words like "the", "my" and "is" appear in almost every sentence and add little
to intent discrimination. Question words such as "where" and "when" are kept
because they are useful signals.

**7. What is stemming?**

Reducing inflected words to a shared root, e.g. `shipping`, `shipped` and
`ships` -> `ship`. It reduces vocabulary size and helps match paraphrases.

**8. Is your stemmer a full Porter stemmer?**

No. It is a teaching-sized approximation: a domain lexicon for important
customer-service words plus simple suffix rules. The README and code explain
this limitation.

**9. What is TF-IDF?**

Term Frequency - Inverse Document Frequency. A word gets a high weight when
it is frequent in one document but rare across the collection. It down-weights
common words and highlights discriminative words.

**10. What is cosine similarity?**

It measures the cosine of the angle between two vectors. It ranges from 0
(no shared direction) to 1 (same direction) for non-negative term vectors. It
ignores vector length, so short queries can match longer patterns.

**11. How do you combine TF-IDF and keyword overlap?**

The final score is `0.72 × cosine + 0.28 × weighted keyword overlap`, plus a
small exact-phrase bonus. The cosine captures overall similarity; overlap
ensures that important query words are present in the intent vocabulary.

**12. How do you choose an intent?**

The intent with the highest score wins if the score is at least the threshold
(default 0.30). Otherwise the bot falls back.

**13. What happens if the threshold is too low or too high?**

Too low: unrelated messages are forced into an intent, causing wrong answers.
Too high: valid paraphrases fall back too often. The threshold is a precision
vs. coverage trade-off and can be changed with `--threshold`.

**14. What is slot filling?**

Asking for and storing a missing piece of information. Here, when the user asks
about an order, the bot asks for an order ID, remembers that it is waiting, and
uses the next message as the slot value.

**15. How do you recognise an order ID?**

A regular expression handles `ORD-1001`, `ORD 1001` and `#1001`. A bare
four-digit number is accepted only while the bot is waiting for an order ID, to
avoid misreading unrelated numbers.

**16. What happens if the user changes topic while the bot is waiting for an ID?**

The engine checks whether the new message has a different, confident intent. If
so, it clears the pending slot and handles the new topic. The user can also say
"never mind" or ask for a human.

**17. How does fallback and hand-off work?**

A low-confidence message increments a counter. After two consecutive failures,
the bot offers the support email, phone number and hours. Asking for a human
triggers the same hand-off immediately.

**18. How did you test the project?**

Thirty-two `unittest` tests cover NLP helpers, order-ID extraction, intent
matching, slot filling, fallback, hand-off, reset and the browser API. A
separate 75-utterance evaluation set reports accuracy and per-intent
precision/recall/F1.

**19. Your evaluation says 100%. Is the chatbot perfect?**

No. The evaluation set is small and was written in the same project, and the
patterns were refined during development. It shows consistency with the
specification, not real-world accuracy. Independent, held-out user messages
would be needed for a stronger claim.

**20. What is macro F1?**

The unweighted mean of the F1 score of each class. It gives every intent equal
importance, so a rare class matters as much as a frequent one.

**21. What are the limitations?**

English only, a small hand-written knowledge base, no learning from feedback,
mock orders, no authentication and only a local demo web UI. Synonyms missing
from the patterns can still cause a fallback.

**22. How would you extend it?**

Harden and deploy the web UI, connect a real order API with authentication,
add fuzzy matching or embeddings, support multiple languages, log
conversations with consent and build a human-agent dashboard.

**23. Why is the knowledge base in JSON?**

It separates data from code. A support team can add patterns and responses
without editing Python, and the file is easy to read, diff and validate.

**24. How do you add a new intent?**

Add an object to `data/intents.json` with a unique `tag`, example `patterns` and
one or more `responses`, then add tests and evaluation examples.

**25. Why does the bot return a confidence score?**

For transparency and debugging. `--debug` shows the predicted intent and score,
which helps explain mistakes during development and demos.

**26. What would you change if this were a real product?**

Authentication and authorization for order data, rate limiting, privacy and
retention rules, a real database, monitoring, human hand-off integration and a
much larger, independently evaluated training/evaluation set.
