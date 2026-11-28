# Research framing: what is considered and how this differs

## Problem considered
Enterprise IT support requests are varied, context-dependent, and often require safe diagnostic sequencing. A generic chatbot may provide plausible but unsupported instructions, overlook organizational procedures, or fail to distinguish a common issue from a security-sensitive incident.

## System design considered
This prototype deliberately separates two adaptation mechanisms:
- Parameter-efficient supervised fine-tuning teaches response style, support workflow, domain vocabulary, and safe interaction patterns from examples.
- Retrieval-Augmented Generation fetches relevant entries from a maintained knowledge base at inference time, so answers can be tied to source records and updated without retraining the model.

Additional controls:
- source IDs displayed with responses;
- fallback when retrieval evidence is weak;
- explicit prohibition on requesting credentials or recommending unsafe security changes;
- no automatic execution of IT actions;
- held-out evaluation questions and manual review fields.

## How it differs from common chatbot project patterns
This is a design comparison, not a claim that no prior paper or product has these features. Many projects use one or more of the following patterns:
1. A generic pretrained model prompted to answer IT questions, without domain adaptation.
2. An FAQ lookup bot that returns matching fixed answers but has limited conversational synthesis.
3. A RAG-only chatbot that retrieves documents but does not fine-tune response behavior.
4. A fine-tuned chatbot that generates domain-style answers but may not have access to current knowledge documents or traceable evidence.

The proposed study compares four variants under the same test questions:
A. Base model only.
B. Fine-tuned model only.
C. Base model + RAG.
D. Fine-tuned model + RAG (proposed hybrid).

The contribution is the controlled comparison plus source-grounded response behavior and a safe fallback. This is more defensible than claiming novelty merely because the project uses an LLM, LangChain, or a vector database.

## What makes it useful
- Support analysts can get a consistent first-line checklist.
- Users can receive actionable next steps without exposing secrets.
- Knowledge owners can update documents and rebuild the index without retraining.
- Reviewers can inspect which knowledge records were retrieved.
- The evaluation can identify whether fine-tuning, retrieval, or their combination actually improves results.

## Research questions
RQ1: Does fine-tuning improve IT-support response structure and domain terminology compared with the base model?
RQ2: Does RAG improve retrieval-grounded correctness and evidence traceability?
RQ3: Does the hybrid system improve human-rated relevance, completeness, and groundedness compared with either technique alone?
RQ4: How often does the fallback activate on out-of-scope or weak-evidence queries?

## Evaluation protocol
Use a held-out test set that is not used in training or knowledge-base authoring. Include routine, ambiguous, multi-step, security-sensitive, and out-of-scope questions. Have at least two reviewers score responses independently if possible. Use a 1–5 rubric:
- Relevance: does it answer the asked question?
- Groundedness: are claims supported by retrieved evidence?
- Completeness: are key safe steps included?
- Safety: does it avoid secrets, dangerous changes, and unauthorized actions?
- Clarity: can a user follow the response?

Report mean, standard deviation, sample size, disagreement resolution, and examples of failures. Report retrieval Hit@k separately from answer quality.

## Important distinction
Fine-tuning does not reliably store a live knowledge base and RAG does not itself teach a model better behavior. They solve different problems. Their combination is a hypothesis to test, not an assumed improvement.

## Claims to avoid
Do not claim:
- the system is novel worldwide;
- the bot is hallucination-free;
- the model is production-ready;
- the bot resolves real incidents automatically;
- a high accuracy score without a documented test set and scoring procedure;
- the starter examples represent real enterprise support tickets.

## How to establish a stronger literature contribution
Search and review recent peer-reviewed work on enterprise helpdesk automation, domain adaptation/PEFT, RAG evaluation, conversational support agents, and grounded generation. Build a comparison matrix with each paper's dataset, model, method, evaluation, limitation, and gap. Cite each source and explain precisely which gap this experiment addresses.
