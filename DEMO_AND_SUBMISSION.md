# Nexora Mind — Hackathon Demo & Submission Pack

## One-line pitch
Nexora Mind helps students plan real study days, focus in manageable sessions and reflect on their wellbeing, using a small machine-learning model to personalise practical study-planning suggestions.

## Problem
Students often juggle deadlines, competing tasks and changing energy levels. A task list alone does not help them decide what to do next or how to make a balanced plan.

## Solution
Nexora Mind combines task planning, focus-session tracking, optional wellbeing check-ins, activity analytics and a personalised recommendation engine in one student workspace.

## What judges can test
1. Create a new account and sign in.
2. Add two or three tasks with different priorities and due dates.
3. Complete a focus session (for a fast demo, select the 15-minute preset; the app records it when the timer finishes).
4. Submit a wellbeing check-in with optional mood, energy and pressure ratings.
5. Open Overview and inspect the personalised suggestion.
6. Open Insights to see focus history and check-in trends, plus the model evaluation card.
7. Export the account's data as JSON and sign out.

## Technical implementation
- Python and Flask provide the web application and JSON API.
- SQLite stores account, task, check-in and focus-session records.
- Werkzeug password hashing protects stored passwords; signed Flask sessions manage sign-in state.
- Each task, check-in and session is scoped to the authenticated account.
- A scikit-learn Random Forest classifier uses seven activity features: open task count, overdue count, due-soon count, high-priority count, estimated minutes, latest self-reported energy and latest self-reported pressure.
- The model selects among five study-planning strategies: prioritise a deadline, split workload, short focus, recovery first or steady plan.
- A stratified hold-out evaluation is run on 1,800 generated, rule-labelled planning scenarios (75% training, 25% test). The app displays the actual measured accuracy and test-set size at runtime. In the current deterministic benchmark run, hold-out accuracy measured 99.78% on 450 synthetic test scenarios.
- The Insights page renders 14-day focus and self-reported check-in trends using browser canvas charts.

## Honest ML explanation for judges
The model is a real trained Random Forest classifier. Its benchmark data is synthetic and its labels represent predefined product strategies. The held-out score measures how well the model reproduces those labels on generated scenarios; it does not establish effectiveness with real students. It is not a mental-health model and does not diagnose or predict burnout. A next research step would be a consent-based pilot with independently labelled feedback and a separate real-world evaluation set.

## Suggested 90-second demo narration
“Students need more than another to-do list. Nexora Mind helps them make a realistic plan while keeping focus and wellbeing in view. I’ll add a couple of tasks, then show how the recommendation engine uses task load and an optional check-in to suggest a practical next step. The Focus Studio records completed sessions, while Insights shows focus activity and self-reported trends over time. The recommendation model is a scikit-learn Random Forest trained and evaluated on a disclosed synthetic planning benchmark. We are careful not to present wellbeing signals as medical diagnoses. Nexora Mind is designed to make student productivity more thoughtful, personal and balanced.”

## Submission description draft
Nexora Mind is a student wellbeing and productivity platform that brings task planning, focus sessions, optional wellbeing reflections and personalised study guidance into one workspace. Its built-in Random Forest recommendation model analyses task activity and optional self-reported check-ins to select a practical planning strategy. Students can review their focus trends, monitor task progress and export their data. Unlike a simple to-do list, Nexora Mind treats sustainable study habits and personal wellbeing as part of the same planning process.

## Screenshots to capture
- Account registration/sign-in page.
- Overview dashboard with a populated task list and recommendations.
- Focus Studio with a selected timer.
- Wellbeing check-in page.
- Insights page showing charts and model evaluation.

## Final submission checklist
- Confirm the hackathon registration and submission ID are complete.
- Test the app from a fresh account and a second account to verify data separation.
- Verify account creation, login, logout, task CRUD, check-in save, timer completion and export.
- Capture screenshots from the actual running build.
- Record a short demo showing the features end-to-end.
- Add the public demo URL and source repository URL only after they are deployed and verified.
- Do not claim that synthetic benchmark accuracy is real-world student accuracy.
