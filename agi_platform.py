import random
import math
import time
import json
import sys
import argparse
import hashlib
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime, timedelta

# ==========================================
# SUPABASE CLIENT (Zero-dependency HTTP)
# ==========================================
class SupabaseClient:
    def __init__(self, url, key):
        self.url = url.rstrip('/')
        self.key = key
        
    def _request(self, method, endpoint, data=None):
        import urllib.request
        import urllib.error
        
        url = f"{self.url}/rest/v1/{endpoint}"
        headers = {
            'apikey': self.key,
            'Authorization': f'Bearer {self.key}',
            'Content-Type': 'application/json',
            'Prefer': 'return=representation'
        }
        
        if method == 'GET':
            req = urllib.request.Request(url, headers=headers, method='GET')
        elif method == 'POST':
            req = urllib.request.Request(url, data=json.dumps(data).encode(), headers=headers, method='POST')
        elif method == 'PATCH':
            req = urllib.request.Request(url, data=json.dumps(data).encode(), headers=headers, method='PATCH')
            
        try:
            with urllib.request.urlopen(req) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as e:
            print(f"Supabase error: {e.code} - {e.read().decode()}")
            return None

    def validate_api_key(self, key):
        result = self._request('GET', f"api_keys?key=eq.{key}&active=eq.true")
        return result[0] if result else None

    def log_usage(self, api_key, endpoint, inputs, prediction, response_time):
        data = {
            "api_key": api_key,
            "endpoint": endpoint,
            "inputs": inputs,
            "prediction": prediction,
            "response_time_ms": response_time
        }
        self._request('POST', 'usage_logs', data)
        
        # Increment usage counter
        self._request('PATCH', f"api_keys?key=eq.{api_key}", {
            "current_usage": f"current_usage + 1"
        })

    def get_brain(self):
        result = self._request('GET', 'brain_states?is_active=eq.true&order=version.desc&limit=1')
        return result[0] if result else None

    def save_brain(self, brain_data, version):
        # Deactivate old brains
        self._request('PATCH', 'brain_states?is_active=eq.true', {"is_active": False})
        
        # Save new brain
        data = {
            "version": version,
            "brain_data": brain_data,
            "is_active": True
        }
        self._request('POST', 'brain_states', data)

    def get_global_memories(self, limit=100):
        result = self._request('GET', f'global_memories?order=last_accessed.desc&limit={limit}')
        return result if result else []

    def add_global_memory(self, inputs, target, confidence=0.5):
        data = {
            "inputs": inputs,
            "target": target,
            "confidence": confidence
        }
        self._request('POST', 'global_memories', data)

# ==========================================
# NEURAL CORE (Same as before, but cloud-aware)
# ==========================================
class Neuron:
    def __init__(self, id, num_inputs):
        self.id = id
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
        self.bias = random.uniform(-0.5, 0.5)
        self.vel_w = [0.0] * num_inputs
        self.vel_b = 0.0

    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)

    def learn(self, inputs, err_sig, w_to_out, lr, mom):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        deriv = 1.0 if z > 0 else 0.0
        local_err = err_sig * w_to_out * deriv
        for i in range(len(self.weights)):
            grad = local_err * inputs[i]
            self.vel_w[i] = (mom * self.vel_w[i]) + (lr * grad)
            self.weights[i] += self.vel_w[i]
        self.vel_b = (mom * self.vel_b) + (lr * local_err)
        self.bias += self.vel_b

class OutputNeuron:
    def __init__(self, num_inputs):
        self.weights = [0.0] * num_inputs
        self.bias = 0.0
        self.vel_w = [0.0] * num_inputs
        self.vel_b = 0.0

    def add_input(self):
        self.weights.append(0.0)
        self.vel_w.append(0.0)

    def fire(self, hidden_outs):
        while len(self.weights) < len(hidden_outs): self.add_input()
        z = sum(w * h for w, h in zip(self.weights, hidden_outs)) + self.bias
        return 1.0 / (1.0 + math.exp(-max(-50, min(50, z))))

    def learn(self, hidden_outs, target, pred, lr, mom):
        err = target - pred
        deriv = pred * (1.0 - pred)
        err_sig = err * deriv
        for i in range(len(self.weights)):
            grad = err_sig * hidden_outs[i]
            self.vel_w[i] = (mom * self.vel_w[i]) + (lr * grad)
            self.weights[i] += self.vel_w[i]
        self.vel_b = (mom * self.vel_b) + (lr * err_sig)
        self.bias += self.vel_b
        return err_sig

class CloudNativeEngine:
    def __init__(self, num_inputs, supabase=None):
        self.num_inputs = num_inputs
        self.hidden = [Neuron(1, num_inputs)]
        self.out = OutputNeuron(1)
        self.next_id = 2
        self.lr = 0.05
        self.mom = 0.70
        self.max_neurons = 15
        self.ltm_by_cycle = {}
        self.max_memories_per_cycle = 15
        self.supabase = supabase
        self.version = 1

    def predict(self, inputs):
        h_outs = [n.fire(inputs) for n in self.hidden]
        return self.out.fire(h_outs)

    def _train_step(self, inputs, target):
        pred = self.predict(inputs)
        h_outs = [n.fire(inputs) for n in self.hidden]
        err_sig = self.out.learn(h_outs, target, pred, self.lr, self.mom)
        for i, n in enumerate(self.hidden):
            n.learn(inputs, err_sig, self.out.weights[i], self.lr, self.mom)

    def process_batch(self, batch, cycle_num):
        if cycle_num not in self.ltm_by_cycle:
            self.ltm_by_cycle[cycle_num] = []
        for inputs, target in batch:
            err = (target - self.predict(inputs)) ** 2
            if err > 0.01 or len(self.ltm_by_cycle[cycle_num]) < 5:
                self.ltm_by_cycle[cycle_num].append((inputs, target))
        if len(self.ltm_by_cycle[cycle_num]) > self.max_memories_per_cycle:
            self.ltm_by_cycle[cycle_num] = random.sample(self.ltm_by_cycle[cycle_num], self.max_memories_per_cycle)

        mixed_memory = []
        for c, memories in self.ltm_by_cycle.items():
            mixed_memory.extend(memories)
        for _ in range(4):
            random.shuffle(mixed_memory)
            for inputs, target in mixed_memory:
                self._train_step(inputs, target)
        batch_err = sum((t - self.predict(i))**2 for i,t in mixed_memory) / len(mixed_memory)
        if batch_err > 0.05 and len(self.hidden) < self.max_neurons:
            worst_err, worst_in, worst_out = 0, None, None
            for i, t in mixed_memory:
                err = (t - self.predict(i))**2
                if err > worst_err: worst_err, worst_in, worst_out = err, i, t
            pred = self.predict(worst_in)
            direction = 1.0 if worst_out > pred else -1.0
            new_n = Neuron(self.next_id, self.num_inputs)
            new_n.weights = [worst_in[i] * direction * 1.5 for i in range(self.num_inputs)]
            new_n.bias = 0.3 * direction
            self.hidden.append(new_n)
            self.out.add_input()
            self.out.weights[-1] = direction * 1.5
            self.next_id += 1

    def prune(self):
        kept_h, kept_w = [], []
        for i, n in enumerate(self.hidden):
            if sum(abs(w) for w in n.weights) + abs(n.bias) >= 0.02:
                kept_h.append(n)
                kept_w.append(self.out.weights[i])
        self.hidden = kept_h
        self.out.weights = kept_w

    def to_dict(self):
        return {
            "num_inputs": self.num_inputs,
            "next_id": self.next_id,
            "hidden": [{"id": n.id, "weights": n.weights, "bias": n.bias, "vel_w": n.vel_w, "vel_b": n.vel_b} for n in self.hidden],
            "out": {"weights": self.out.weights, "bias": self.out.bias, "vel_w": self.out.vel_w, "vel_b": self.out.vel_b},
            "ltm_by_cycle": {str(k): v for k, v in self.ltm_by_cycle.items()}
        }

    def from_dict(self, data):
        self.num_inputs = data["num_inputs"]
        self.next_id = data["next_id"]
        self.hidden = []
        for n_data in data["hidden"]:
            n = Neuron(n_data["id"], self.num_inputs)
            n.weights, n.bias, n.vel_w, n.vel_b = n_data["weights"], n_data["bias"], n_data["vel_w"], n_data["vel_b"]
            self.hidden.append(n)
        self.out = OutputNeuron(self.num_inputs)
        self.out.weights, self.out.bias = data["out"]["weights"], data["out"]["bias"]
        self.out.vel_w, self.out.vel_b = data["out"]["vel_w"], data["out"]["vel_b"]
        self.ltm_by_cycle = {int(k): v for k, v in data["ltm_by_cycle"].items()}

    def sync_with_cloud(self):
        if not self.supabase:
            return False
            
        # Load global memories
        global_mems = self.supabase.get_global_memories(50)
        if global_mems:
            for mem in global_mems:
                inputs = mem["inputs"]
                target = mem["target"]
                self._train_step(inputs, target)
                
        # Save current brain to cloud
        brain_data = self.to_dict()
        self.supabase.save_brain(brain_data, self.version)
        self.version += 1
        return True

# ==========================================
# API SERVER WITH AUTH & BILLING
# ==========================================
class AGIPlatformHandler(BaseHTTPRequestHandler):
    engine = None
    supabase = None
    
    def log_message(self, format, *args):
        pass

    def _authenticate(self):
        auth_header = self.headers.get('Authorization', '')
        if not auth_header.startswith('Bearer '):
            self.send_error(401, "Missing API key")
            return None
            
        api_key = auth_header.replace('Bearer ', '')
        key_data = self.supabase.validate_api_key(api_key)
        
        if not key_data:
            self.send_error(401, "Invalid API key")
            return None
            
        if key_data['current_usage'] >= key_data['monthly_quota']:
            self.send_error(429, "Monthly quota exceeded. Upgrade your plan.")
            return None
            
        return key_data

    def do_GET(self):
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy"}).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == '/predict':
            key_data = self._authenticate()
            if not key_data:
                return
                
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            payload = json.loads(post_data)
            inputs = payload.get('inputs', [])
            
            if len(inputs) != self.engine.num_inputs:
                self.send_error(400, f"Invalid input size. Expected {self.engine.num_inputs}")
                return
                
            start = time.perf_counter()
            prediction = self.engine.predict(inputs)
            end = time.perf_counter()
            response_time = (end - start) * 1000
            
            # Log usage for billing
            self.supabase.log_usage(
                key_data['key'],
                '/predict',
                inputs,
                prediction,
                response_time
            )
            
            # Add to global memory for shared learning
            confidence = abs(prediction - 0.5) * 2  # Higher confidence = further from 0.5
            if confidence > 0.7:
                self.supabase.add_global_memory(inputs, prediction, confidence)
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = {
                "prediction": round(prediction, 4),
                "confidence": round(confidence, 4),
                "inputs": inputs,
                "response_time_ms": round(response_time, 2),
                "usage_remaining": key_data['monthly_quota'] - key_data['current_usage'] - 1
            }
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_error(404)

# ==========================================
# CLI ROUTER
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="🚀 HYNAWEB AGI Platform")
    parser.add_argument('mode', choices=['train', 'serve', 'sync'], help="Run mode")
    parser.add_argument('--port', type=int, default=8000, help="Port for API server")
    parser.add_argument('--supabase-url', type=str, help="Supabase project URL")
    parser.add_argument('--supabase-key', type=str, help="Supabase anon/service key")
    args = parser.parse_args()

    # Initialize Supabase if credentials provided
    supabase = None
    if args.supabase_url and args.supabase_key:
        supabase = SupabaseClient(args.supabase_url, args.supabase_key)
        print("✅ Connected to Supabase cloud")
    else:
        print("⚠️  Running in local mode (no cloud sync)")

    if args.mode == 'train':
        print("🚀 Starting Cloud-Native Training...")
        engine = CloudNativeEngine(num_inputs=3, supabase=supabase)
        
        # Load brain from cloud if exists
        if supabase:
            cloud_brain = supabase.get_brain()
            if cloud_brain:
                engine.from_dict(cloud_brain['brain_data'])
                engine.version = cloud_brain['version'] + 1
                print(f"📥 Loaded brain v{cloud_brain['version']} from cloud")
        
        # Train locally
        for cycle in range(1, 5):
            batch = []
            for _ in range(30):
                x, y = random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)
                mass = random.uniform(0.2, 1.0)
                dist = math.sqrt(x**2 + y**2)
                target = 1.0 if dist < (mass * 0.6) else 0.0
                batch.append(([x, y, mass], target))
            engine.process_batch(batch, cycle)
            engine.prune()
            print(f"✅ Cycle {cycle} complete. Brain size: {len(engine.hidden)}")
        
        # Sync to cloud
        if supabase:
            engine.sync_with_cloud()
            print(f"☁️  Brain synced to cloud (v{engine.version})")

    elif args.mode == 'serve':
        engine = CloudNativeEngine(num_inputs=3, supabase=supabase)
        
        # Load brain from cloud
        if supabase:
            cloud_brain = supabase.get_brain()
            if cloud_brain:
                engine.from_dict(cloud_brain['brain_data'])
                print(f"📥 Loaded brain v{cloud_brain['version']} from cloud")
            else:
                print("⚠️  No brain found in cloud. Train first with: python agi_platform.py train")
                sys.exit(1)
        
        AGIPlatformHandler.engine = engine
        AGIPlatformHandler.supabase = supabase
        
        server = HTTPServer(('0.0.0.0', args.port), AGIPlatformHandler)
        print("\033[95m" + "="*50)
        print("🚀 HYNAWEB AGI PLATFORM ONLINE")
        print("="*50 + "\033[0m")
        print(f"🌐 Predict Endpoint: http://localhost:{args.port}/predict")
        print(f"🔑 Auth: Bearer <your-api-key>")
        print("\nPress Ctrl+C to stop.\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n🔌 Server shutdown.")
            server.server_close()

    elif args.mode == 'sync':
        if not supabase:
            print("❌ Supabase credentials required for sync")
            sys.exit(1)
        engine = CloudNativeEngine(num_inputs=3, supabase=supabase)
        engine.sync_with_cloud()
        print("✅ Sync complete")

if __name__ == "__main__":
    main()
