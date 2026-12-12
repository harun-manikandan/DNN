import os

# 1. SHAMIR'S SECRET SHARING (Pure Python, Zero Dependencies)
shamir_code = """import random

PRIME = 257  # Simple prime for byte-level splitting

def _eval_poly(x, coeffs):
    y = 0
    for c in reversed(coeffs):
        y = (y * x + c) % PRIME
    return y

def split_secret(secret_bytes, k, n):
    if k > n: raise ValueError("k must be <= n")
    shares = [[] for _ in range(n)]
    for byte in secret_bytes:
        coeffs = [byte] + [random.randint(1, PRIME - 1) for _ in range(k - 1)]
        for i in range(1, n + 1):
            shares[i - 1].append(_eval_poly(i, coeffs))
    return [bytes(s) for s in shares]

def combine_shares(shares):
    k = len(shares)
    length = len(shares[0])
    result = bytearray(length)
    for i in range(length):
        xs = [j + 1 for j in range(k)]
        ys = [share[i] for share in shares]
        val = 0
        for j in range(k):
            num = 1
            den = 1
            for m in range(k):
                if j != m:
                    num = (num * -xs[m]) % PRIME
                    den = (den * (xs[j] - xs[m])) % PRIME
            val = (val + ys[j] * num * pow(den, PRIME - 2, PRIME)) % PRIME
        result[i] = val
    return bytes(result)

if __name__ == "__main__":
    secret = b"my_super_secret_api_key_123"
    shares = split_secret(secret, 3, 5)
    print(f"Split into 5 shares. Need 3 to reconstruct.")
    for i, s in enumerate(shares):
        print(f"Share {i+1}: {s.hex()}")
    
    recovered = combine_shares(shares[:3])
    print(f"Recovered: {recovered.decode()}")
"""

with open('shamir.py', 'w') as f:
    f.write(shamir_code)
print("✅ shamir.py written")

# 2. THE LANDING PAGE (Monochrome, Professional)
landing_html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DNN | Dynamic Neural Network SDK</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --bg: #ffffff; --text: #0a0a0a; --muted: #737373; --border: #e5e5e5; --surface: #fafafa; }
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: var(--bg); color: var(--text); font-family: 'Inter', -apple-system, sans-serif; -webkit-font-smoothing: antialiased; line-height: 1.5; }
.container { max-width: 1000px; margin: 0 auto; padding: 0 20px; }

/* Nav */
nav { display: flex; justify-content: space-between; align-items: center; padding: 20px 0; border-bottom: 1px solid var(--border); }
.logo { font-weight: 700; font-size: 18px; letter-spacing: -0.02em; }
.nav-links a { color: var(--muted); text-decoration: none; font-size: 14px; margin-left: 24px; transition: color 0.2s; }
.nav-links a:hover { color: var(--text); }
.btn { padding: 8px 16px; background: var(--text); color: #fff; text-decoration: none; border-radius: 6px; font-size: 14px; font-weight: 500; }

/* Hero */
.hero { text-align: center; padding: 100px 0 80px; }
.hero h1 { font-size: 48px; font-weight: 700; letter-spacing: -0.03em; line-height: 1.1; margin-bottom: 16px; }
.hero p { font-size: 18px; color: var(--muted); max-width: 600px; margin: 0 auto 32px; }
.hero-btns { display: flex; gap: 12px; justify-content: center; }
.btn-outline { background: transparent; color: var(--text); border: 1px solid var(--border); }

/* Features */
.features { padding: 80px 0; border-top: 1px solid var(--border); }
.section-title { font-size: 24px; font-weight: 600; letter-spacing: -0.02em; margin-bottom: 40px; text-align: center; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; }
.feature-card { border: 1px solid var(--border); border-radius: 8px; padding: 24px; background: var(--surface); }
.feature-card h3 { font-size: 16px; font-weight: 600; margin-bottom: 8px; }
.feature-card p { font-size: 14px; color: var(--muted); }

/* Code Block */
.code-section { padding: 80px 0; border-top: 1px solid var(--border); text-align: center; }
.code-block { background: #0a0a0a; color: #f4f4f5; padding: 24px; border-radius: 8px; text-align: left; font-family: 'SF Mono', Monaco, monospace; font-size: 13px; max-width: 600px; margin: 0 auto; overflow-x: auto; }

/* Footer */
footer { border-top: 1px solid var(--border); padding: 40px 0; text-align: center; font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<div class="container">
    <nav>
        <div class="logo">DNN</div>
        <div class="nav-links">
            <a href="#features">Features</a>
            <a href="#docs">Docs</a>
            <a href="/dashboard" class="btn">Dashboard</a>
        </div>
    </nav>

    <section class="hero">
        <h1>The World's First<br>Neuroplastic AI SDK</h1>
        <p>DNN is a dynamic neural network that grows, prunes, and adapts on the fly. No static weights. No batches. Pure, real-time machine intelligence.</p>
        <div class="hero-btns">
            <a href="/dashboard" class="btn">Get API Key</a>
            <a href="#docs" class="btn btn-outline">Read Docs</a>
        </div>
    </section>

    <section id="features" class="features">
        <h2 class="section-title">Built for the Edge</h2>
        <div class="grid">
            <div class="feature-card">
                <h3>Dynamic Architecture</h3>
                <p>Neurons spawn when the model is confused and prune when they are redundant. The network topology evolves with your data.</p>
            </div>
            <div class="feature-card">
                <h3>On-The-Fly Learning</h3>
                <p>Zero epochs. Zero batches. DNN updates its weights in milliseconds after every single observation using adaptive momentum.</p>
            </div>
            <div class="feature-card">
                <h3>Cryptographic Security</h3>
                <p>Integrated Shamir's Secret Sharing ensures your neural weights and API keys are split and secured across distributed nodes.</p>
            </div>
        </div>
    </section>

    <section id="docs" class="code-section">
        <h2 class="section-title">Install in Seconds</h2>
        <div class="code-block">
pip install dnn<br><br>
from dnn import DNNClient<br><br>
client = DNNClient(api_key="dnn_...")<br>
brain = client.create_brain(3, 3)<br>
brain.learn([0.5, 0.2, 0.8], target=0)
        </div>
    </section>

    <footer>
        &copy; 2026 HYNAWEB. All rights reserved. Built by Harun.
    </footer>
</div>
</body>
</html>"""

with open('landing.html', 'w') as f:
    f.write(landing_html)
print("✅ landing.html written")

# 3. THE DASHBOARD (Same as before, kept for /dashboard route)
dashboard_html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DNN | Dashboard</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root { --bg: #ffffff; --text: #0a0a0a; --muted: #737373; --border: #e5e5e5; --surface: #fafafa; }
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: var(--bg); color: var(--text); font-family: 'Inter', -apple-system, sans-serif; -webkit-font-smoothing: antialiased; min-height: 100vh; padding: 20px; }
.container { max-width: 800px; margin: 0 auto; }
h1 { font-size: 20px; font-weight: 600; letter-spacing: -0.02em; }
h2 { font-size: 14px; font-weight: 500; margin-bottom: 16px; }
.header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 32px; padding-bottom: 16px; border-bottom: 1px solid var(--border); }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 24px; }
.stat { border: 1px solid var(--border); border-radius: 8px; padding: 16px; }
.stat b { display: block; font-size: 20px; font-weight: 600; margin-bottom: 4px; }
.stat span { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
.card { border: 1px solid var(--border); border-radius: 8px; padding: 20px; margin-bottom: 24px; }
input { width: 100%; padding: 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 14px; margin-bottom: 12px; font-family: inherit; }
button { padding: 10px 16px; background: var(--text); color: #fff; border: none; border-radius: 6px; font-size: 14px; font-weight: 500; cursor: pointer; font-family: inherit; }
.brain-row { display: flex; justify-content: space-between; padding: 12px; border: 1px solid var(--border); border-radius: 6px; margin-bottom: 8px; cursor: pointer; }
.brain-row:hover { background: var(--surface); }
.brain-row.active { border-color: var(--text); }
.mono { font-family: 'SF Mono', Monaco, monospace; font-size: 13px; }
.text-muted { color: var(--muted); font-size: 12px; }
canvas { width: 100%; height: 280px; background: var(--surface); border-radius: 6px; display: block; }
.hidden { display: none !important; }
</style>
</head>
<body>
<div class="container">
    <div id="login-view">
        <div style="max-width: 360px; margin: 100px auto; text-align: center;">
            <h1 style="font-size: 24px; margin-bottom: 8px;">DNN</h1>
            <p class="text-muted" style="margin-bottom: 24px;">Neuroplastic AI Control Center</p>
            <input id="key-input" type="text" placeholder="dnn_...">
            <button id="login-btn" style="width: 100%;">Sign In</button>
            <p id="login-status" class="text-muted" style="margin-top: 16px; min-height: 18px;"></p>
        </div>
    </div>

    <div id="app-view" class="hidden">
        <div class="header">
            <h1>DNN</h1>
            <div style="display:flex; gap:12px; align-items:center;">
                <span id="user-email" class="text-muted" style="font-size:12px;"></span>
                <button id="logout-btn" style="background:transparent; color:var(--text); border:1px solid var(--border); padding:6px 12px; font-size:12px;">Logout</button>
            </div>
        </div>
        <div class="grid">
            <div class="stat"><b id="stat-used">0</b><span>Steps Used</span></div>
            <div class="stat"><b id="stat-left">1,000</b><span>Quota Left</span></div>
            <div class="stat"><b id="stat-brains">0</b><span>Saved Brains</span></div>
        </div>
        <div class="card">
            <h2>Saved Brains</h2>
            <div id="brain-list"><p class="text-muted" style="text-align:center;">Loading...</p></div>
        </div>
        <div class="card">
            <h2>Neural Architecture</h2>
            <canvas id="viz-canvas"></canvas>
            <p id="viz-info" class="text-muted" style="text-align:center; margin-top:12px;">Select a brain</p>
        </div>
    </div>
</div>
<script>
var KEY="",BRAIN=null,RAF=null;
document.getElementById('login-btn').onclick=function(){KEY=document.getElementById('key-input').value.trim();if(!KEY)return;document.getElementById('login-status').innerText='Authenticating...';fetch('/validate',{headers:{'Authorization':'Bearer '+KEY}}).then(r=>r.json()).then(d=>{if(d.valid){document.getElementById('user-email').innerText=d.user_id;document.getElementById('login-view').classList.add('hidden');document.getElementById('app-view').classList.remove('hidden');load();}else{document.getElementById('login-status').innerText='Invalid key';}}).catch(e=>{document.getElementById('login-status').innerText='Error: '+e.message;});};
document.getElementById('logout-btn').onclick=function(){location.reload();};
function load(){fetch('/usage',{headers:{'Authorization':'Bearer '+KEY}}).then(r=>r.json()).then(u=>{document.getElementById('stat-used').innerText=u.steps_used;document.getElementById('stat-left').innerText=u.quota-u.steps_used;});fetch('/brains',{headers:{'Authorization':'Bearer '+KEY}}).then(r=>r.json()).then(b=>{document.getElementById('stat-brains').innerText=b.brains.length;var l=document.getElementById('brain-list');l.innerHTML='';if(!b.brains.length){l.innerHTML='<p class="text-muted" style="text-align:center;">No brains.</p>';return;}b.brains.forEach(br=>{var d=document.createElement('div');d.className='brain-row';d.innerHTML='<div><span class="mono">'+br.id+'</span><div class="text-muted">'+br.neurons+' neurons · '+br.steps+' steps</div></div><span class="text-muted">→</span>';d.onclick=function(){view(br.id,d);};l.appendChild(d);});});}
function view(id,el){var it=document.querySelectorAll('.brain-row');for(var i=0;i<it.length;i++)it[i].classList.remove('active');el.classList.add('active');fetch('/brain/'+id,{headers:{'Authorization':'Bearer '+KEY}}).then(r=>r.json()).then(d=>{BRAIN=d.brain;draw();});}
function draw(){if(!BRAIN)return;var cv=document.getElementById('viz-canvas');cv.width=cv.offsetWidth;cv.height=cv.offsetHeight;var ctx=cv.getContext('2d');var L=[BRAIN.input_size,BRAIN.hidden.length,BRAIN.output_size];var X=[cv.width*0.2,cv.width*0.5,cv.width*0.8];var N=[];for(var l=0;l<3;l++){var sp=cv.height/(L[l]+1);for(var i=0;i<L[l];i++)N.push({l:l,x:X[l],y:sp*(i+1)});}document.getElementById('viz-info').innerText=L[0]+' inputs → '+L[1]+' hidden → '+L[2]+' outputs';function loop(){ctx.clearRect(0,0,cv.width,cv.height);ctx.strokeStyle='#e5e5e5';ctx.lineWidth=1;for(var i=0;i<N.length;i++)for(var j=0;j<N.length;j++)if(N[j].l===N[i].l+1){ctx.beginPath();ctx.moveTo(N[i].x,N[i].y);ctx.lineTo(N[j].x,N[j].y);ctx.stroke();}for(var k=0;k<N.length;k++){var n=N[k];ctx.fillStyle=n.l===0?'#a3a3a3':'#0a0a0a';ctx.beginPath();ctx.arc(n.x,n.y,n.l===1?4:6,0,7);ctx.fill();}RAF=requestAnimationFrame(loop);}if(RAF)cancelAnimationFrame(RAF);loop();}
</script>
</body>
</html>"""

with open('dashboard.html', 'w') as f:
    f.write(dashboard_html)
print("✅ dashboard.html written")

# 4. THE SERVER (Routes / to landing, /dashboard to dashboard)
server_code = """import json, uuid, time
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
"""

with open('api_server.py', 'w') as f:
    f.write(server_code)
print("✅ api_server.py written")
