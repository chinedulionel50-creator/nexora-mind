# Judge Q&A — Nexora Mind

### What problem are you solving?
Students manage assignments, deadlines and study time across disconnected tools. Nexora Mind brings planning, focus sessions and optional wellbeing reflection into one workspace.

### What is technically interesting?
A scikit-learn Random Forest classifier maps seven activity features to one of five planning strategies. The app evaluates it on a stratified held-out synthetic benchmark and shows the measured score and test-set size in the product. Personalised inference uses the current account's task activity and latest optional check-in.

### Is the model trained on real student data?
No. The current benchmark uses 1,800 generated scenarios and product-authored labels. The hold-out score measures reproduction of those synthetic labels, not student outcomes or wellbeing impact. A consent-based pilot with independently labelled examples is a future step.

### Does it detect burnout or diagnose mental health?
No. It does not diagnose, predict burnout or assess clinical risk. Its workload indicator is a transparent planning heuristic, and wellbeing prompts are supportive suggestions only.

### How is user data protected?
Passwords are stored as Werkzeug password hashes. The app uses signed sessions, CSRF tokens on state-changing requests and user-scoped database queries. This is a prototype and still needs a production security review, verified email, rate limiting, deletion workflows and a full privacy policy.

### What would you build next?
Run a consent-based student pilot, gather feedback on recommendation usefulness, define independently reviewed labels, evaluate on a separate real-world dataset, improve accessibility and migrate to managed PostgreSQL for a larger deployment.
