from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, abort
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime, date, timedelta
from pathlib import Path
import sqlite3, os, secrets, random

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get('DATABASE_PATH', APP_DIR / 'nexora_mind.db'))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY', 'dev-only-change-this-secret-before-deployment'),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.environ.get('COOKIE_SECURE', '0') == '1',
    PERMANENT_SESSION_LIFETIME=timedelta(days=7),
    JSON_SORT_KEYS=False,
)

# The ML model is trained on generated, labelled planning scenarios. Its reported
# scores describe this synthetic benchmark only, not clinical or real-world outcomes.
MODEL = None
MODEL_METRICS = {'accuracy': 0.0, 'samples': 0, 'dataset': 'synthetic planning benchmark'}
STRATEGIES = ['prioritise_deadline', 'split_workload', 'short_focus', 'recovery_first', 'steady_plan']
FEATURES = ['open_tasks', 'overdue', 'due_soon', 'high_priority', 'planned_minutes', 'energy', 'stress']


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            title TEXT NOT NULL, subject TEXT DEFAULT '', due_date TEXT DEFAULT '',
            priority TEXT DEFAULT 'Medium', estimate INTEGER DEFAULT 30,
            status TEXT DEFAULT 'Pending', created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            mood INTEGER NOT NULL, energy INTEGER NOT NULL, stress INTEGER NOT NULL,
            note TEXT DEFAULT '', created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            minutes INTEGER NOT NULL, subject TEXT DEFAULT '', completed_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS preferences (
            user_id INTEGER NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
            PRIMARY KEY(user_id,key), FOREIGN KEY(user_id) REFERENCES users(id)
        );
        ''')
        # Existing prototype databases are upgraded safely by adding user_id columns.
        for table in ('tasks', 'checkins', 'sessions'):
            cols = {r['name'] for r in con.execute(f'PRAGMA table_info({table})')}
            if 'user_id' not in cols:
                con.execute(f'ALTER TABLE {table} ADD COLUMN user_id INTEGER')
        con.execute('CREATE INDEX IF NOT EXISTS idx_tasks_user ON tasks(user_id,status,due_date)')
        con.execute('CREATE INDEX IF NOT EXISTS idx_checkins_user ON checkins(user_id,created_at)')
        con.execute('CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id,completed_at)')


def train_model():
    global MODEL, MODEL_METRICS
    try:
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
        from sklearn.dummy import DummyClassifier
    except ImportError:
        MODEL = None
        return
    rng = random.Random(42)
    X, y = [], []
    # Labelled scenario generator encodes product design guidance, not medical labels.
    for _ in range(1800):
        tasks = rng.randint(0, 14)
        overdue = rng.randint(0, min(tasks, 5))
        due = rng.randint(0, min(tasks, 6))
        high = rng.randint(0, min(tasks, 8))
        minutes = rng.randint(0, 720)
        energy = rng.randint(1, 5)
        stress = rng.randint(1, 5)
        if overdue >= 2 or (overdue >= 1 and due >= 2): label = 'prioritise_deadline'
        elif minutes >= 240 or tasks >= 8: label = 'split_workload'
        elif energy <= 2 or stress >= 5: label = 'recovery_first'
        elif high >= 2 or due >= 2: label = 'short_focus'
        else: label = 'steady_plan'
        X.append([tasks, overdue, due, high, minutes, energy, stress]); y.append(label)
    X_train, X_test, y_train, y_test = train_test_split(
        np.asarray(X), np.asarray(y), test_size=.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=180, max_depth=10, min_samples_leaf=2,
                                   class_weight='balanced', random_state=42, n_jobs=1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    baseline = DummyClassifier(strategy='most_frequent')
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_test, pred, average='macro', zero_division=0)
    labels = [name for name in STRATEGIES if name in set(y_test)]
    matrix = confusion_matrix(y_test, pred, labels=labels).tolist()
    MODEL = model
    MODEL_METRICS = {
        'accuracy': round(float(accuracy_score(y_test, pred)), 4),
        'baseline_accuracy': round(float(accuracy_score(y_test, baseline_pred)), 4),
        'macro_precision': round(float(macro_p), 4),
        'macro_recall': round(float(macro_r), 4),
        'macro_f1': round(float(macro_f1), 4),
        'confusion_labels': labels,
        'confusion_matrix': matrix,
        'samples': int(len(y_test)),
        'train_samples': int(len(y_train)),
        'features': FEATURES,
        'classes': STRATEGIES,
        'dataset': '1,800 generated and rule-labelled planning scenarios; 75/25 stratified split',
        'classification_report': classification_report(y_test, pred, output_dict=True, zero_division=0),
        'feature_importance': {name: round(float(value), 4) for name, value in zip(FEATURES, model.feature_importances_)},
    }


init_db()
train_model()


def current_user_id():
    return session.get('user_id')


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user_id():
            if request.path.startswith('/api/'):
                return jsonify(error='Please sign in to continue.'), 401
            return redirect(url_for('login'))
        return fn(*args, **kwargs)
    return wrapper


def csrf_protect(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if request.method in ('POST', 'PATCH', 'PUT', 'DELETE'):
            token = request.headers.get('X-CSRF-Token') or (request.form.get('csrf_token') if request.form else None)
            if not token or not secrets.compare_digest(token, session.get('csrf_token', '')):
                if request.path.startswith('/api/'):
                    return jsonify(error='Security token expired. Refresh the page and try again.'), 400
                abort(400)
        return fn(*args, **kwargs)
    return wrapper


def owned_rows(sql, args=()):
    with db() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def workload_insights(uid):
    tasks = owned_rows("SELECT * FROM tasks WHERE user_id=? AND status!='Done'", (uid,))
    today = date.today(); due_soon = overdue = minutes = high = 0
    for task in tasks:
        minutes += int(task.get('estimate') or 0)
        high += task.get('priority') == 'High'
        if task.get('due_date'):
            try:
                due = date.fromisoformat(task['due_date'])
                if due < today: overdue += 1
                elif due <= today + timedelta(days=2): due_soon += 1
            except ValueError: pass
    score = min(100, overdue*24 + due_soon*12 + high*8 + max(0, minutes-180)//10)
    return {'score': int(score), 'level': 'Light' if score < 25 else 'Moderate' if score < 55 else 'Heavy',
            'open_tasks': len(tasks), 'due_soon': due_soon, 'overdue': overdue,
            'high_priority': high, 'planned_minutes': minutes}


def latest_checkin(uid):
    found = owned_rows('SELECT * FROM checkins WHERE user_id=? ORDER BY id DESC LIMIT 1', (uid,))
    return found[0] if found else None


def ml_recommendation(uid):
    ins = workload_insights(uid); checkin = latest_checkin(uid) or {'energy':3, 'stress':3}
    vector = [ins['open_tasks'], ins['overdue'], ins['due_soon'], ins['high_priority'],
              ins['planned_minutes'], checkin['energy'], checkin['stress']]
    if MODEL is None:
        strategy = 'steady_plan'
    else:
        strategy = str(MODEL.predict([vector])[0])
    options = {
        'prioritise_deadline': ('Bring one deadline into focus', f"You have {ins['overdue']} overdue item(s). Choose the most important next action and decide a realistic completion time.", 'Deadline planning'),
        'split_workload': ('Break work into smaller blocks', f"Your open work is estimated at {ins['planned_minutes']} minutes. Divide it into manageable sessions and include breaks.", 'Workload balance'),
        'short_focus': ('Try one focused sprint', 'Choose one high-priority or soon-due task. Work for 20–25 minutes, then take a short break.', 'Focus'),
        'recovery_first': ('Start gently and make space to reset', 'Your latest check-in suggests lower energy or higher pressure. Consider a lighter first task, a break, and support from someone you trust if needed.', 'Wellbeing'),
        'steady_plan': ('Keep a steady, realistic rhythm', 'Your current activity suggests a simple plan: choose one priority, complete a short focus block, and leave room for rest.', 'Personalised plan'),
    }
    title, body, tag = options[strategy]
    confidence = None
    if MODEL is not None:
        confidence = round(float(max(MODEL.predict_proba([vector])[0])), 3)
    return {'strategy': strategy, 'title': title, 'body': body, 'tag': tag,
            'confidence': confidence, 'modelled_from': 'task activity + latest optional check-in'}


def recommendations(uid):
    recs = [ml_recommendation(uid)]
    ins = workload_insights(uid)
    if ins['due_soon']:
        recs.append({'title':'Protect time for upcoming work', 'body':f"{ins['due_soon']} task(s) are due within two days. Reserve a focused block for one of them.", 'tag':'Deadline'} )
    if ins['planned_minutes'] > 180:
        recs.append({'title':'Plan a proper stopping point', 'body':'Your estimated task load is above three hours. Break it into sessions and set a realistic stopping point.', 'tag':'Balance'})
    return recs[:3]


@app.route('/')
@login_required
def home():
    return render_template('index.html', csrf_token=session.get('csrf_token', ''))


@app.route('/register', methods=['GET','POST'])
@csrf_protect
def register():
    if request.method == 'POST':
        name = (request.form.get('name') or '').strip()[:60]
        email = (request.form.get('email') or '').strip().lower()[:160]
        password = request.form.get('password') or ''
        if not name or '@' not in email or len(password) < 10:
            flash('Enter your name, a valid email and a password of at least 10 characters.')
        else:
            try:
                with db() as con:
                    cur = con.execute('INSERT INTO users(email,display_name,password_hash,created_at) VALUES(?,?,?,?)',
                                      (email,name,generate_password_hash(password),datetime.now().isoformat()))
                    session.clear(); session['user_id'] = cur.lastrowid
                    session['display_name'] = name; session['csrf_token'] = secrets.token_urlsafe(32); session.permanent = True
                return redirect(url_for('home'))
            except sqlite3.IntegrityError:
                flash('An account with that email already exists. Please sign in.')
    if not session.get('csrf_token'): session['csrf_token'] = secrets.token_urlsafe(32)
    return render_template('auth.html', mode='register', csrf_token=session['csrf_token'])


@app.route('/login', methods=['GET','POST'])
@csrf_protect
def login():
    if request.method == 'POST':
        email = (request.form.get('email') or '').strip().lower()
        password = request.form.get('password') or ''
        with db() as con:
            user = con.execute('SELECT * FROM users WHERE email=?', (email,)).fetchone()
        if user and check_password_hash(user['password_hash'], password):
            session.clear(); session['user_id'] = user['id']; session['display_name'] = user['display_name']
            session['csrf_token'] = secrets.token_urlsafe(32); session.permanent = True
            return redirect(url_for('home'))
        flash('Email or password is incorrect.')
    if not session.get('csrf_token'): session['csrf_token'] = secrets.token_urlsafe(32)
    return render_template('auth.html', mode='login', csrf_token=session['csrf_token'])


@app.post('/logout')
@login_required
@csrf_protect
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.get('/api/dashboard')
@login_required
def dashboard():
    uid = current_user_id()
    tasks = owned_rows("SELECT * FROM tasks WHERE user_id=? ORDER BY CASE status WHEN 'Pending' THEN 0 ELSE 1 END, due_date ASC, id DESC", (uid,))
    checkins = owned_rows('SELECT * FROM checkins WHERE user_id=? ORDER BY id DESC LIMIT 7', (uid,))
    sessions = owned_rows('SELECT * FROM sessions WHERE user_id=? ORDER BY id DESC LIMIT 8', (uid,))
    insight = workload_insights(uid)
    with db() as con:
        done = con.execute("SELECT COUNT(*) FROM tasks WHERE user_id=? AND status='Done'", (uid,)).fetchone()[0]
        total = con.execute('SELECT COUNT(*) FROM tasks WHERE user_id=?', (uid,)).fetchone()[0]
        week_minutes = con.execute('SELECT COALESCE(SUM(minutes),0) FROM sessions WHERE user_id=? AND completed_at>=?',
            (uid,(datetime.now()-timedelta(days=7)).isoformat())).fetchone()[0]
    return jsonify({'tasks':tasks,'checkins':checkins,'sessions':sessions,'insight':insight,
                    'recommendations':recommendations(uid),'ml':{'available':MODEL is not None,'metrics':MODEL_METRICS},
                    'stats':{'done':done,'total':total,'week_minutes':week_minutes,
                             'completion':round(done/total*100) if total else 0}})


@app.post('/api/tasks')
@login_required
@csrf_protect
def add_task():
    data=request.get_json(force=True); title=(data.get('title') or '').strip()
    if not title: return jsonify(error='Task title is required.'),400
    priority=data.get('priority','Medium')
    if priority not in ('Low','Medium','High'): priority='Medium'
    estimate=max(5,min(600,int(data.get('estimate',30) or 30)))
    with db() as con:
        cur=con.execute('INSERT INTO tasks(user_id,title,subject,due_date,priority,estimate,created_at) VALUES(?,?,?,?,?,?,?)',
          (current_user_id(),title,(data.get('subject') or '').strip()[:60],data.get('due_date',''),priority,estimate,datetime.now().isoformat()))
    return jsonify(id=cur.lastrowid)


@app.patch('/api/tasks/<int:task_id>')
@login_required
@csrf_protect
def update_task(task_id):
    data=request.get_json(force=True); allowed={'status','title','subject','due_date','priority','estimate'}
    fields={k:v for k,v in data.items() if k in allowed}
    if not fields: return jsonify(error='No valid changes supplied.'),400
    if 'status' in fields and fields['status'] not in ('Pending','Done'): return jsonify(error='Invalid status.'),400
    if 'priority' in fields and fields['priority'] not in ('Low','Medium','High'): return jsonify(error='Invalid priority.'),400
    sql=', '.join(f'{k}=?' for k in fields)
    with db() as con: con.execute(f'UPDATE tasks SET {sql} WHERE id=? AND user_id=?',(*fields.values(),task_id,current_user_id()))
    return jsonify(success=True)


@app.delete('/api/tasks/<int:task_id>')
@login_required
@csrf_protect
def delete_task(task_id):
    with db() as con: con.execute('DELETE FROM tasks WHERE id=? AND user_id=?',(task_id,current_user_id()))
    return jsonify(success=True)


@app.post('/api/checkins')
@login_required
@csrf_protect
def checkin():
    data=request.get_json(force=True)
    try: mood=max(1,min(5,int(data.get('mood',3)))); energy=max(1,min(5,int(data.get('energy',3)))); stress=max(1,min(5,int(data.get('stress',3))))
    except (ValueError,TypeError): return jsonify(error='Check-in values must be numbers.'),400
    with db() as con:
        con.execute('INSERT INTO checkins(user_id,mood,energy,stress,note,created_at) VALUES(?,?,?,?,?,?)',
          (current_user_id(),mood,energy,stress,(data.get('note') or '')[:300],datetime.now().isoformat()))
    return jsonify(success=True)


@app.post('/api/sessions')
@login_required
@csrf_protect
def add_session():
    data=request.get_json(force=True); minutes=max(1,min(240,int(data.get('minutes',25))))
    with db() as con:
        con.execute('INSERT INTO sessions(user_id,minutes,subject,completed_at) VALUES(?,?,?,?)',
          (current_user_id(),minutes,(data.get('subject') or '')[:80],datetime.now().isoformat()))
    return jsonify(success=True)


@app.post('/api/assistant')
@login_required
@csrf_protect
def assistant():
    message=(request.get_json(force=True).get('message') or '').strip().lower(); uid=current_user_id()
    insight=workload_insights(uid); tasks=owned_rows("SELECT * FROM tasks WHERE user_id=? AND status='Pending' ORDER BY CASE priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END,due_date ASC",(uid,))
    ml=ml_recommendation(uid)
    if any(w in message for w in ('plan','schedule','today','organise','organize')):
        answer=(f"Start with {tasks[0]['title']} ({tasks[0]['priority'].lower()} priority). Try a 25-minute focus block, then take a break." if tasks else 'Your task list is clear. Add one meaningful task, then protect time for rest.')
    elif any(w in message for w in ('stress','overwhelm','tired','burnout')):
        answer='Pause and reduce the next step. Consider a short break and talking with someone you trust if the pressure feels difficult to manage. This tool cannot assess or diagnose mental-health conditions.'
    elif any(w in message for w in ('focus','distract','concentrate')):
        answer='Try a 20–25 minute focus sprint on one clearly defined task, then take a proper short break.'
    elif any(w in message for w in ('progress','stats','productivity')):
        answer=f"You have {insight['open_tasks']} open tasks and {insight['planned_minutes']} estimated minutes. Your planning workload indicator is {insight['level']}."
    else: answer=f"Based on your activity, a useful next step is: {ml['title']}. {ml['body']}"
    return jsonify(answer=answer,ml_strategy=ml['strategy'])


@app.get('/api/analytics')
@login_required
def analytics():
    uid=current_user_id()
    with db() as con:
        daily=con.execute("SELECT substr(completed_at,1,10) day,SUM(minutes) minutes,COUNT(*) sessions FROM sessions WHERE user_id=? AND completed_at>=? GROUP BY day ORDER BY day",(uid,(date.today()-timedelta(days=13)).isoformat())).fetchall()
        mood=con.execute("SELECT substr(created_at,1,10) day,AVG(mood) mood,AVG(energy) energy,AVG(stress) stress FROM checkins WHERE user_id=? AND created_at>=? GROUP BY day ORDER BY day",(uid,(date.today()-timedelta(days=13)).isoformat())).fetchall()
        subjects=con.execute("SELECT CASE WHEN subject='' THEN 'General' ELSE subject END subject,SUM(minutes) minutes FROM sessions WHERE user_id=? GROUP BY subject ORDER BY minutes DESC LIMIT 6",(uid,)).fetchall()
    return jsonify({'focus_by_day':[dict(r) for r in daily],'wellbeing_by_day':[dict(r) for r in mood],'focus_by_subject':[dict(r) for r in subjects]})


@app.get('/api/ml-report')
@login_required
def ml_report():
    return jsonify({'available':MODEL is not None,'metrics':MODEL_METRICS,
                    'explanation':'A Random Forest classifier maps task-load and optional self-reported check-in features to study-planning strategies. Evaluation uses a held-out synthetic benchmark, not real student outcomes or health labels. The baseline is a majority-class DummyClassifier.'})


@app.post('/api/ml-predict')
@login_required
@csrf_protect
def ml_predict():
    if MODEL is None:
        return jsonify(error='The ML model is unavailable. Install the requirements and restart the app.'), 503
    data = request.get_json(force=True) or {}
    limits = {'open_tasks': (0, 30), 'overdue': (0, 15), 'due_soon': (0, 20),
              'high_priority': (0, 20), 'planned_minutes': (0, 1200), 'energy': (1, 5), 'stress': (1, 5)}
    vector = []
    try:
        for key, (low, high) in limits.items():
            value = int(data.get(key))
            if value < low or value > high:
                raise ValueError(f'{key} must be between {low} and {high}.')
            vector.append(value)
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc) or 'All profile values must be valid numbers.'), 400
    probabilities = MODEL.predict_proba([vector])[0]
    order = MODEL.classes_.tolist()
    ranked = sorted(zip(order, probabilities), key=lambda item: item[1], reverse=True)
    strategy = str(ranked[0][0])
    options = {
        'prioritise_deadline': ('Bring one deadline into focus', 'Choose the most urgent item and define one realistic next action.', 'Deadline planning'),
        'split_workload': ('Break work into smaller blocks', 'Divide the estimated workload into manageable sessions with breaks between them.', 'Workload balance'),
        'short_focus': ('Try one focused sprint', 'Choose one important task, work for 20–25 minutes, then take a short break.', 'Focus'),
        'recovery_first': ('Start gently and make room to reset', 'Consider a lighter first step and a short break. If pressure feels hard to manage, talk with someone you trust.', 'Wellbeing-aware planning'),
        'steady_plan': ('Keep a steady, realistic rhythm', 'Choose one priority, complete a manageable focus block, and leave room for rest.', 'Personalised plan'),
    }
    title, body, tag = options[strategy]
    return jsonify(strategy=strategy, title=title, body=body, tag=tag,
                   confidence=round(float(ranked[0][1]), 4),
                   probabilities=[{'strategy': name, 'probability': round(float(prob), 4)} for name, prob in ranked],
                   inputs=dict(zip(limits.keys(), vector)),
                   note='This is a planning suggestion from a model trained and evaluated on synthetic, rule-labelled scenarios. It is not a health assessment or validated real-world student outcome.')


@app.get('/api/export')
@login_required
def export_data():
    uid=current_user_id()
    return jsonify({'tasks':owned_rows('SELECT title,subject,due_date,priority,estimate,status,created_at FROM tasks WHERE user_id=?',(uid,)),
                    'checkins':owned_rows('SELECT mood,energy,stress,note,created_at FROM checkins WHERE user_id=?',(uid,)),
                    'sessions':owned_rows('SELECT minutes,subject,completed_at FROM sessions WHERE user_id=?',(uid,)),
                    'exported_at':datetime.now().isoformat()})


@app.get('/health')
def health():
    return jsonify(status='ok',model_available=MODEL is not None)


if __name__ == '__main__':
    app.run(host='127.0.0.1',port=int(os.environ.get('PORT',5000)),debug=False)
