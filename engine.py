import random
import math
import time
import json

# ==========================================
# 1. THE NEURAL CORE (Dynamic + Momentum)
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
        return max(0.0, z) # ReLU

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
        return 1.0 / (1.0 + math.exp(-max(-50, min(50, z)))) # Sigmoid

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

class AutonomousNeuralEngine:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden = [Neuron(1, num_inputs)]
        self.out = OutputNeuron(1)
        self.next_id = 2
        self.lr = 0.1
        self.mom = 0.85
        self.max_neurons = 25
        self.memory = []

    def predict(self, inputs):
        h_outs = [n.fire(inputs) for n in self.hidden]
        return self.out.fire(h_outs)

    def _train(self, inputs, target):
        pred = self.predict(inputs)
        h_outs = [n.fire(inputs) for n in self.hidden]
        err_sig = self.out.learn(h_outs, target, pred, self.lr, self.mom)
        for i, n in enumerate(self.hidden):
            n.learn(inputs, err_sig, self.out.weights[i], self.lr, self.mom)

    def process_data(self, inputs, target):
        self.memory.append((inputs, target))
        if len(self.memory) > 30: self.memory.pop(0)
        self._train(inputs, target)
        for _ in range(2):
            m_in, m_out = random.choice(self.memory)
            self._train(m_in, m_out)
            
        batch_err = sum((t - self.predict(i))**2 for i,t in random.sample(self.memory, min(5, len(self.memory)))) / 5
        if batch_err > 0.05 and len(self.hidden) < self.max_neurons:
            pred = self.predict(inputs)
            direction = 1.0 if target > pred else -1.0
            new_n = Neuron(self.next_id, self.num_inputs)
            new_n.weights = [inputs[i] * direction * 2.0 for i in range(self.num_inputs)]
            new_n.bias = 0.5 * direction
            self.hidden.append(new_n)
            self.out.add_input()
            self.out.weights[-1] = direction * 2.0
            self.next_id += 1

    def prune(self):
        kept_h, kept_w = [], []
        for i, n in enumerate(self.hidden):
            if sum(abs(w) for w in n.weights) + abs(n.bias) >= 0.05:
                kept_h.append(n)
                kept_w.append(self.out.weights[i])
        self.hidden = kept_h
        self.out.weights = kept_w

# ==========================================
# 2. THE DATA PULLER (The Environment)
# ==========================================
class Environment:
    """Simulates pulling messy, real-world data from an API."""
    def pull_batch(self, size):
        batch = []
        for _ in range(size):
            # 3D Inputs: X, Y coordinates, and a 'Mass' variable
            x = random.uniform(-1.0, 1.0)
            y = random.uniform(-1.0, 1.0)
            mass = random.uniform(0.2, 1.0)
            
            # The hidden rule: Is the point inside the gravity well?
            dist = math.sqrt(x**2 + y**2)
            target = 1.0 if dist < (mass * 0.6) else 0.0
            
            # Add 10% real-world sensor noise
            x += random.uniform(-0.1, 0.1)
            y += random.uniform(-0.1, 0.1)
            
            batch.append(([x, y, mass], target))
        return batch

# ==========================================
# 3. THE DIAGNOSTIC SUITE (The Evaluator)
# ==========================================
class DiagnosticSuite:
    def run(self, engine):
        print("\n" + "="*50)
        print("🔬 RUNNING AUTONOMOUS DIAGNOSTICS...")
        print("="*50)
        
        # Test 1: Accuracy on unseen data
        test_data = Environment().pull_batch(50)
        correct = 0
        for inputs, target in test_data:
            pred = engine.predict(inputs)
            if (pred >= 0.5 and target == 1.0) or (pred < 0.5 and target == 0.0):
                correct += 1
        accuracy = (correct / 50) * 100
        
        # Test 2: Inference Speed
        start = time.perf_counter()
        for _ in range(1000):
            engine.predict([0.1, 0.2, 0.5])
        end = time.perf_counter()
        ms_per_pred = ((end - start) / 1000) * 1000
        
        # Test 3: Brain Health
        brain_size = len(engine.hidden)
        bloat_penalty = max(0, (brain_size - 10) * 2) # Penalize if > 10 neurons
        
        final_score = max(0, accuracy - bloat_penalty)
        
        # Print Dashboard
        acc_color = "\033[92m" if accuracy > 80 else "\033[91m"
        speed_color = "\033[92m" if ms_per_pred < 1.0 else "\033[93m"
        
        print(f"🎯 ACCURACY:    {acc_color}{accuracy:.1f}%\033[0m (Target: >80%)")
        print(f"⚡ SPEED:       {speed_color}{ms_per_pred:.3f} ms\033[0m per prediction")
        print(f"🧠 BRAIN SIZE:  {brain_size} / {engine.max_neurons} Neurons")
        print(f"🏆 ENGINE SCORE: \033[96m{final_score:.1f} / 100\033[0m")
        print("="*50 + "\n")
        
        return final_score

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    print("\033[95m" + "="*50)
    print("🚀 A.N.E. (AUTONOMOUS NEURAL ENGINE) v1.0")
    print("   Architect: Harun | Environment: Gravity Well")
    print("="*50 + "\033[0m\n")
    
    engine = AutonomousNeuralEngine(num_inputs=3)
    env = Environment()
    tester = DiagnosticSuite()
    
    # The Engine runs 3 autonomous cycles
    for cycle in range(1, 4):
        print(f"🔄 CYCLE {cycle}: Pulling data from environment...")
        batch = env.pull_batch(40)
        
        print(f"📥 Pulled {len(batch)} data points. Training engine...")
        for inputs, target in batch:
            engine.process_data(inputs, target)
            
        engine.prune()
        
        print(f"🧪 Training complete. Handing off to Diagnostic Suite...")
        score = tester.run(engine)
        
        if score >= 85:
            print("\033[92m✅ ENGINE STATUS: OPTIMAL. MISSION ACCOMPLISHED.\033[0m\n")
            break
        else:
            print("\033[93m⚠️ ENGINE STATUS: SUB-OPTIMAL. RE-ENTERING TRAINING LOOP...\033[0m\n")
            time.sleep(1) # Dramatic pause
            
    print("💾 Saving final engine state to 'engine_brain.json'...")
    # (Optional: You can add the save logic here if you want to keep the brain)
    print("\033[95m🔌 ENGINE SHUTDOWN COMPLETE.\033[0m")
