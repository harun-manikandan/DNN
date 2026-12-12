import json, uuid, time
from http.server import HTTPServer, BaseHTTPRequestHandler

USERS = {}; API_KEYS = {}; BRAINS = {}; USAGE = {}

def gen_key(): return "dnn_" + uuid.uuid4().hex[:24]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, data, ct='application/json'):
        self.send_response(code); self.send_header('Content-Type', ct); self.end_headers()
        self.wfile.write(json.dumps(data).encode() if ct=='application/json' else data.encode())
    def _auth(self):
        a = self.headers.get('Authorization', '')
        if not a.startswith('Bearer '): return None
        return API_KEYS.get(a.replace('Bearer ', ''))
    def do_GET(self):
        if self.path == '/':
            with open('landing.html', 'r') as f: return self._send(200, f.read(), 'text/html')
        if self.path == '/dashboard':
            with open('dashboard.html', 'r') as f: return self._send(200, f.read(), 'text/html')
        if self.path == '/validate':
            u = self._auth()
            if not u: return self._send(401, {"valid": False})
            return self._send(200, {"valid": True, "user_id": u['user_id'], "quota_remaining": max(0, 1000 - USAGE.get(u['key'], 0))})
        if self.path == '/usage':
            u = self._auth()
            if not u: return self._send(401, {"error": "no"})
            return self._send(200, {"user_id": u['user_id'], "steps_used": USAGE.get(u['key'], 0), "quota": 1000})
        if self.path == '/brains':
            u = self._auth()
            if not u: return self._send(401, {"error": "no"})
            out = [{"id": bid, "neurons": len(bd['data']['hidden']), "steps": bd['data'].get('total_steps', 0)} for bid, bd in BRAINS.items() if bd['owner'] == u['key']]
            return self._send(200, {"brains": out})
        if self.path.startswith('/brain/'):
            u = self._auth()
            if not u: return self._send(401, {"error": "no"})
            bid = self.path.split('/')[-1]
            if bid in BRAINS and BRAINS[bid]['owner'] == u['key']: return self._send(200, {"brain": BRAINS[bid]['data']})
            return self._send(404, {"error": "nf"})
        self._send(404, {"error": "nf"})
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(n)) if n else {}
        if self.path == '/signup':
            e = body.get('email')
            if not e or e in USERS: return self._send(400, {"error": "bad"})
            k = gen_key(); USERS[e] = {"email": e, "key": k}; API_KEYS[k] = {"user_id": e, "key": k}; USAGE[k] = 0
            return self._send(200, {"api_key": k, "email": e})
        if self.path == '/brain':
            u = self._auth()
            if not u: return self._send(401, {"error": "no"})
            USAGE[u['key']] = USAGE.get(u['key'], 0) + body['brain'].get('total_steps', 0)
            bid = uuid.uuid4().hex[:12]; BRAINS[bid] = {"owner": u['key'], "data": body['brain']}
            return self._send(200, {"brain_id": bid, "status": "saved"})
        self._send(404, {"error": "nf"})

class Server(HTTPServer):
    allow_reuse_address = True

print("🚀 DNN Server live on http://localhost:8080")
print("   -> Landing page: http://localhost:8080/")
print("   -> Dashboard:    http://localhost:8080/dashboard")
Server(('0.0.0.0', 8080), Handler).serve_forever()
