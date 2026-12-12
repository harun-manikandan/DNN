from flask import Flask, request, jsonify
from flask_cors import CORS
import requests, uuid, time, hashlib

try:
    from shamir import split_secret, combine_shares
    SHAMIR_READY = True
except:
    SHAMIR_READY = False

app = Flask(__name__)
CORS(app, origins=["*"])

SUPABASE_URL = "https://czfsnqidrmmsiprzaktx.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImN6ZnNucWlkcm1tc2lwcnpha3R4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTY5ODYzODAsImV4cCI6MjExMjU2MjM4MH0.4jBvhvRSd3iHg7OzL6u0TgPenhNzC_U1U4P3SCsrk_o"
HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=representation"
}

MONTHLY_RESET_SECONDS = 2592000 

def gen_key(): return "dnn_" + uuid.uuid4().hex[:24]
def hash_key(key): return hashlib.sha256(key.encode()).hexdigest()
def blur_email(email):
    parts = email.split('@')
    return parts[0][0] + '***@' + parts[1] if len(parts) == 2 else '***'

def db_get(table, col, val):
    r = requests.get(f"{SUPABASE_URL}/rest/v1/{table}?{col}=eq.{val}", headers=HEADERS)
    if r.status_code != 200:
        print(f"DB GET ERROR [{table}]: {r.status_code} -> {r.text}")
    return r.json() if r.status_code == 200 else []

def db_insert(table, data):
    r = requests.post(f"{SUPABASE_URL}/rest/v1/{table}", json=data, headers=HEADERS)
    if r.status_code not in [200, 201]:
        print(f"DB INSERT ERROR [{table}]: {r.status_code} -> {r.text}")
        return None
    return r.json()

def db_update(table, col, val, data):
    r = requests.patch(f"{SUPABASE_URL}/rest/v1/{table}?{col}=eq.{val}", json=data, headers=HEADERS)
    if r.status_code not in [200, 204]:
        print(f"DB UPDATE ERROR [{table}]: {r.status_code} -> {r.text}")
    return r.status_code in [200, 204]

def check_quota_reset(key):
    users = db_get('users', 'api_key', key)
    if not users: return None
    user = users[0]
    now = time.time()
    if now - user.get('cycle_start', now) > MONTHLY_RESET_SECONDS:
        db_update('users', 'api_key', key, {"cycle_start": now})
        db_update('usage_stats', 'api_key', key, {"steps_used": 0})
        user['cycle_start'] = now
    return user

@app.route('/')
def root():
    return jsonify({"message": "DNN API is live", "status": "ok"}), 200

@app.route('/health')
def health(): 
    return jsonify({"status": "ok"}), 200

@app.route('/signup', methods=['POST'])
def signup():
    data = request.json; email = data.get('email')
    if not email: return jsonify({"error": "Invalid"}), 400
    if db_get('users', 'email', email): return jsonify({"error": "Email exists"}), 400
    
    key = gen_key()
    
    # ACTUALLY CHECK IF INSERT SUCCEEDED
    user_insert = db_insert('users', {"email": email, "api_key": key, "key_hash": hash_key(key), "cycle_start": time.time()})
    if not user_insert:
        return jsonify({"error": "Database save failed. Check Render logs for Supabase error."}), 500
        
    usage_insert = db_insert('usage_stats', {"api_key": key, "steps_used": 0})
    if not usage_insert:
        return jsonify({"error": "Usage stats save failed."}), 500
        
    return jsonify({"api_key": key, "email_blurred": blur_email(email)})

@app.route('/validate')
def validate():
    key = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = check_quota_reset(key)
    if not user: return jsonify({"valid": False}), 401
    usage = db_get('usage_stats', 'api_key', key)
    steps = usage[0]['steps_used'] if usage else 0
    return jsonify({"valid": True, "user_id": blur_email(user['email']), "quota": max(0, 1000 - steps)})

@app.route('/usage')
def usage():
    key = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = check_quota_reset(key)
    if not user: return jsonify({"error": "unauthorized"}), 401
    usage = db_get('usage_stats', 'api_key', key)
    steps = usage[0]['steps_used'] if usage else 0
    return jsonify({"user_id": blur_email(user['email']), "steps_used": steps, "quota": 1000})

@app.route('/brains')
def brains():
    key = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = check_quota_reset(key)
    if not user: return jsonify({"error": "unauthorized"}), 401
    res = db_get('brains', 'owner_email', user['email'])
    out = [{"id": b['id'], "neurons": len(b['brain_data'].get('hidden', [])), "steps": b['brain_data'].get('total_steps', 0)} for b in res]
    return jsonify({"brains": out})

@app.route('/brain/<brain_id>')
def get_brain(brain_id):
    key = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = check_quota_reset(key)
    if not user: return jsonify({"error": "unauthorized"}), 401
    res = db_get('brains', 'id', brain_id)
    for b in res:
        if b.get('owner_email') == user['email']:
            return jsonify({"brain": b['brain_data']})
    return jsonify({"error": "not found"}), 404

@app.route('/brain', methods=['POST'])
def save_brain():
    key = request.headers.get('Authorization', '').replace('Bearer ', '')
    user = check_quota_reset(key)
    if not user: return jsonify({"error": "unauthorized"}), 401
    
    usage = db_get('usage_stats', 'api_key', key)
    current_steps = usage[0]['steps_used'] if usage else 0
    if current_steps >= 1000: return jsonify({"error": "Quota exceeded"}), 403
    
    data = request.json.get('brain', {})
    new_steps = current_steps + data.get('total_steps', 0)
    db_update('usage_stats', 'api_key', key, {"steps_used": new_steps})
    
    bid = uuid.uuid4().hex[:12]
    db_insert('brains', {"id": bid, "owner_email": user['email'], "brain_data": data})
    return jsonify({"brain_id": bid, "status": "saved"})

@app.route('/shamir/split', methods=['POST'])
def shamir_split():
    if not SHAMIR_READY: return jsonify({"error": "Shamir module missing"}), 500
    data = request.json
    secret = data.get('secret', '').encode()
    k, n = int(data.get('k', 3)), int(data.get('n', 5))
    if k > n: return jsonify({"error": "k must be <= n"}), 400
    shares = split_secret(secret, k, n)
    return jsonify({"shares": [s.hex() for s in shares]})

@app.route('/shamir/combine', methods=['POST'])
def shamir_combine():
    if not SHAMIR_READY: return jsonify({"error": "Shamir module missing"}), 500
    data = request.json
    shares_hex = data.get('shares', [])
    shares = [bytes.fromhex(s) for s in shares_hex]
    try:
        recovered = combine_shares(shares)
        return jsonify({"secret": recovered.decode()})
    except Exception as e:
        return jsonify({"error": "Failed to combine shares"}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
