# Devpost submission copy

## Project name
Nexora Mind

## Tagline
Study smarter. Focus gently. Make room for wellbeing.

## Short description
Nexora Mind is a student wellbeing and productivity workspace that combines task planning, focus sessions, optional wellbeing check-ins and personalised study-planning recommendations.

## Inspiration
Students often have to balance deadlines, study sessions and personal wellbeing across disconnected tools. We wanted to build a single space that helps students decide what to do next without treating constant productivity as the goal.

## What it does
Students can organise tasks by priority and due date, record focus sessions, optionally reflect on mood, energy and pressure, and review activity trends. A built-in recommendation model uses task activity and the latest optional check-in to suggest a practical planning strategy.

## How we built it
The application uses Python and Flask for the backend, SQLite for persistence, HTML/CSS/JavaScript for the interface, and scikit-learn for a Random Forest recommendation model. Accounts use password hashing and signed sessions; application records are scoped to the signed-in user.

## Machine learning disclosure
The Random Forest is trained on 1,800 generated, rule-labelled planning scenarios and evaluated on a stratified 25% hold-out split. The score shown in the application is the measured result on that synthetic benchmark. It is not a real-student performance result and the model is not a mental-health or burnout predictor.

## Challenges
We focused on integrating several student workflows into one coherent product while keeping recommendations understandable and avoiding medical claims about wellbeing data.

## What's next
A consent-based student pilot, independently labelled evaluation data, accessibility improvements, account deletion and a production security review.

## Links to add before submission
- Live demo: add only after deployment and testing.
- Source code: add the public repository URL.
- Demo video: add the recorded video URL.
