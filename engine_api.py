import random
import math
import time
import json
import sys
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler

# ==========================================
# 1. THE NEURAL CORE (V4 Balanced Lifelong)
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

class BalancedLifelongEngine:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden = [Neuron(1, num_inputs)]
        self.out = OutputNeuron(1)
        self.next_id = 2
        self.lr = 0.05
        self.mom = 0.70
        self.max_neurons = 15
        self.ltm_by_cycle = {}
        self.max_memories_per_cycle = 15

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

    # ==========================================
    # 2. BRAIN PERSISTENCE (Save/Load)
    # ==========================================
    def save_brain(self, filename="agi_brain.json"):
        data = {
            "num_inputs": self.num_inputs,
            "next_id": self.next_id,
            "hidden": [{"id": n.id, "weights": n.weights, "bias": n.bias, "vel_w": n.vel_w, "vel_b": n.vel_b} for n in self.hidden],
            "out": {"weights": self.out.weights, "bias": self.out.bias, "vel_w": self.out.vel_w, "vel_b": self.out.vel_b},
            "ltm_by_cycle": {str(k): v for k, v in self.ltm_by_cycle.items()}
        }
        with open(filename, 'w') as f:
            json.dump(data, f)

    def load_brain(self, filename="agi_brain.json"):
        with open(filename, 'r') as f:
            data = json.load(f)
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

# ==========================================
# 3. THE ENVIRONMENT (For Training)
# ==========================================
class Environment:
    def pull_batch(self, size, cycle_num):
        batch = []
        for _ in range(size):
            x, y = random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)
            mass = random.uniform(0.2, 1.0)
            dist = math.sqrt(x**2 + y**2)
            target = 1.0 if dist < (mass * 0.6) else 0.0
            x += random.uniform(-0.05, 0.05)
            y += random.uniform(-0.05, 0.05)
            batch.append(([x, y, mass], target))
        return batch

# ==========================================
# 4. THE HTTP API SERVER (Zero-Dependency)
# ==========================================
class AGIHandler(BaseHTTPRequestHandler):
    engine = None # Injected at runtime
    
    def log_message(self, format, *args):
        pass # Suppress default logs for cleaner output

    def do_GET(self):
        if self.path == '/status':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*') # Allow web requests
            self.end_headers()
            status = {
                "status": "online",
                "architect": "Harun",
                "brain_size": len(self.engine.hidden),
                "max_neurons": self.engine.max_neurons,
                "ltm_size": sum(len(m) for m in self.engine.ltm_by_cycle.values()),
                "cycles_learned": len(self.engine.ltm_by_cycle)
            }
            self.wfile.write(json.dumps(status).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == '/predict':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            payload = json.loads(post_data)
            inputs = payload.get('inputs', [])
            
            if len(inputs) != self.engine.num_inputs:
                self.send_error(400, f"Invalid input size. Expected {self.engine.num_inputs}")
                return
                
            prediction = self.engine.predict(inputs)
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            response = {"prediction": round(prediction, 4), "inputs": inputs}
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_error(404)

# ==========================================
# 5. CLI ROUTER (The Boss)
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="🚀 A.N.E. v4.0 - Autonomous Neural Engine API & CLI")
    parser.add_argument('mode', choices=['train', 'predict', 'serve'], help="Run mode: train, predict, or serve")
    parser.add_argument('--input', type=str, help="Comma-separated inputs for prediction (e.g., '0.5,0.2,0.8')")
    parser.add_argument('--port', type=int, default=8000, help="Port for API server (default: 8000)")
    parser.add_argument('--brain', type=str, default="agi_brain.json", help="Brain file to load/save")
    args = parser.parse_args()

    if args.mode == 'train':
        print("🚀 Starting Autonomous Training Loop...")
        engine = BalancedLifelongEngine(num_inputs=3)
        env = Environment()
        for cycle in range(1, 5):
            batch = env.pull_batch(30, cycle)
            engine.process_batch(batch, cycle)
            engine.prune()
            print(f"✅ Cycle {cycle} complete. Brain size: {len(engine.hidden)}")
        engine.save_brain(args.brain)
        print(f"💾 Training complete. Brain saved to {args.brain}")

    elif args.mode == 'predict':
        if not args.input:
            print("❌ Error: --input is required. Example: --input '0.5,0.2,0.8'")
            sys.exit(1)
        engine = BalancedLifelongEngine(num_inputs=3)
        engine.load_brain(args.brain)
        inputs = [float(x.strip()) for x in args.input.split(',')]
        pred = engine.predict(inputs)
        print(f"🧠 INPUT:      {inputs}")
        print(f"🎯 PREDICTION: {pred:.4f}")

    elif args.mode == 'serve':
        engine = BalancedLifelongEngine(num_inputs=3)
        engine.load_brain(args.brain)
        AGIHandler.engine = engine
        
        server = HTTPServer(('0.0.0.0', args.port), AGIHandler)
        print("\033[95m" + "="*50)
        print("🚀 A.N.E. API SERVER ONLINE")
        print("="*50 + "\033[0m")
        print(f"🌐 Predict Endpoint: http://localhost:{args.port}/predict")
        print(f"📊 Status Endpoint:  http://localhost:{args.port}/status")
        print("\nPress Ctrl+C to stop.\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n🔌 Server shutdown.")
            server.server_close()

if __name__ == "__main__":
    main()
