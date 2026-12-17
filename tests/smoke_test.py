"""Basic authenticated API smoke test. Run: python tests/smoke_test.py"""
import os, tempfile, unittest
from pathlib import Path

TMP = tempfile.TemporaryDirectory()
os.environ['DATABASE_PATH'] = str(Path(TMP.name) / 'test.sqlite3')
os.environ['SECRET_KEY'] = 'test-only-secret-key-not-for-production'

import app as project

class NexoraSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
        cls.client = project.app.test_client()

    def csrf(self):
        with self.client.session_transaction() as sess:
            return sess.get('csrf_token')

    def test_full_account_and_task_flow(self):
        r = self.client.get('/register')
        self.assertEqual(r.status_code, 200)
        token = self.csrf()
        r = self.client.post('/register', data={
            'csrf_token': token, 'name': 'Demo Student',
            'email': 'demo@example.test', 'password': 'safe-demo-password-123'
        }, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        token = self.csrf()
        headers = {'X-CSRF-Token': token}
        r = self.client.get('/api/dashboard')
        self.assertEqual(r.status_code, 200)
        r = self.client.post('/api/tasks', json={
            'title': 'Review biology', 'subject': 'Biology',
            'priority': 'High', 'estimate': 25
        }, headers=headers)
        self.assertEqual(r.status_code, 200)
        task_id = r.get_json()['id']
        r = self.client.get('/api/ml-report')
        self.assertEqual(r.status_code, 200)
        metrics = r.get_json()['metrics']
        for key in ('macro_precision','macro_recall','macro_f1','baseline_accuracy','confusion_matrix'):
            self.assertIn(key, metrics)
        prediction = self.client.post('/api/ml-predict', json={
            'open_tasks':4,'overdue':1,'due_soon':2,'high_priority':2,
            'planned_minutes':180,'energy':3,'stress':3
        }, headers=headers)
        self.assertEqual(prediction.status_code, 200)
        self.assertIn('strategy', prediction.get_json())
        self.assertEqual(len(prediction.get_json()['probabilities']), 5)
        r = self.client.post('/api/checkins', json={'mood':4,'energy':3,'stress':2}, headers=headers)
        self.assertEqual(r.status_code, 200)
        r = self.client.get('/api/analytics')
        self.assertEqual(r.status_code, 200)
        r = self.client.patch(f'/api/tasks/{task_id}', json={'status':'Done'}, headers=headers)
        self.assertEqual(r.status_code, 200)
        r = self.client.get('/api/export')
        self.assertEqual(r.status_code, 200)
        r = self.client.post('/logout', data={'csrf_token':token}, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get('/api/dashboard').status_code, 401)

if __name__ == '__main__':
    unittest.main(verbosity=2)
