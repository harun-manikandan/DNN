import random
import math
import time

# ==========================================
# 1. THE NEURAL CORE (Optimized for Efficiency)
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

class AutonomousNeuralEngine:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden = [Neuron(1, num_inputs)]
        self.out = OutputNeuron(1)
        self.next_id = 2
        self.lr = 0.15      # Slightly higher for faster convergence
        self.mom = 0.90     # Higher momentum to blast through local minima
        self.max_neurons = 12 # HARD CAP: Force efficiency!
        self.memory = []

    def predict(self, inputs):
        h_outs = [n.fire(inputs) for n in self.hidden]
        return self.out.fire(h_outs)

    def _train_step(self, inputs, target):
        pred = self.predict(inputs)
        h_outs = [n.fire(inputs) for n in self.hidden]
        err_sig = self.out.learn(h_outs, target, pred, self.lr, self.mom)
        for i, n in enumerate(self.hidden):
            n.learn(inputs, err_sig, self.out.weights[i], self.lr, self.mom)

    def process_batch(self, batch):
        # 1. Add new data to memory
        for inputs, target in batch:
            self.memory.append((inputs, target))
        if len(self.memory) > 40:
            self.memory = self.memory[-40:] # Keep only recent 40
            
        # 2. DEEP LEARNING LOOP: Train on the whole batch multiple times
        # This gives existing neurons time to learn before we consider growing
        for _ in range(5): 
            random.shuffle(self.memory)
            for inputs, target in self.memory:
                self._train_step(inputs, target)
                
        # 3. Evaluate if we STILL need to grow after deep training
        batch_err = sum((t - self.predict(i))**2 for i,t in self.memory) / len(self.memory)
        
        if batch_err > 0.04 and len(self.hidden) < self.max_neurons:
            # Constructive growth: pick the worst performing memory to fix
            worst_err, worst_in, worst_out = 0, None, None
            for i, t in self.memory:
                err = (t - self.predict(i))**2
                if err > worst_err:
                    worst_err, worst_in, worst_out = err, i, t
                    
            pred = self.predict(worst_in)
            direction = 1.0 if worst_out > pred else -1.0
            
            new_n = Neuron(self.next_id, self.num_inputs)
            new_n.weights = [worst_in[i] * direction * 2.0 for i in range(self.num_inputs)]
            new_n.bias = 0.5 * direction
            
            self.hidden.append(new_n)
            self.out.add_input()
            self.out.weights[-1] = direction * 2.0
            self.next_id += 1

    def prune(self):
        kept_h, kept_w = [], []
        for i, n in enumerate(self.hidden):
            # Stricter pruning: if magnitude is low, it's dead weight
            if sum(abs(w) for w in n.weights) + abs(n.bias) >= 0.08:
                kept_h.append(n)
                kept_w.append(self.out.weights[i])
        self.hidden = kept_h
        self.out.weights = kept_w

# ==========================================
# 2. THE DATA PULLER (The Environment)
# ==========================================
class Environment:
    def pull_batch(self, size):
        batch = []
        for _ in range(size):
            x = random.uniform(-1.0, 1.0)
            y = random.uniform(-1.0, 1.0)
            mass = random.uniform(0.2, 1.0)
            dist = math.sqrt(x**2 + y**2)
            target = 1.0 if dist < (mass * 0.6) else 0.0
            # Add sensor noise
            x += random.uniform(-0.05, 0.05)
            y += random.uniform(-0.05, 0.05)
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
        
        test_data = Environment().pull_batch(100) # Larger test set
        correct = 0
        for inputs, target in test_data:
            pred = engine.predict(inputs)
            if (pred >= 0.5 and target == 1.0) or (pred < 0.5 and target == 0.0):
                correct += 1
        accuracy = (correct / 100) * 100
        
        start = time.perf_counter()
        for _ in range(1000):
            engine.predict([0.1, 0.2, 0.5])
        end = time.perf_counter()
        ms_per_pred = ((end - start) / 1000) * 1000
        
        brain_size = len(engine.hidden)
        # Reward efficiency: max score if <= 8 neurons, penalty if > 8
        bloat_penalty = max(0, (brain_size - 8) * 5) 
        
        final_score = max(0, accuracy - bloat_penalty)
        
        acc_color = "\033[92m" if accuracy > 85 else "\033[91m"
        brain_color = "\033[92m" if brain_size <= 8 else "\033[93m"
        
        print(f"🎯 ACCURACY:    {acc_color}{accuracy:.1f}%\033[0m (Target: >85%)")
        print(f"⚡ SPEED:       {ms_per_pred:.3f} ms per prediction")
        print(f"🧠 BRAIN SIZE:  {brain_color}{brain_size}\033[0m / {engine.max_neurons} Neurons")
        print(f"🏆 ENGINE SCORE: \033[96m{final_score:.1f} / 100\033[0m")
        print("="*50 + "\n")
        
        return final_score

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    print("\033[95m" + "="*50)
    print("🚀 A.N.E. v2.0 (DEEP EFFICIENCY ENGINE)")
    print("   Architect: Harun | Rule: Smart, Not Big")
    print("="*50 + "\033[0m\n")
    
    engine = AutonomousNeuralEngine(num_inputs=3)
    env = Environment()
    tester = DiagnosticSuite()
    
    for cycle in range(1, 5):
        print(f"🔄 CYCLE {cycle}: Pulling environment data...")
        batch = env.pull_batch(30)
        
        print(f"📥 Pulled {len(batch)} points. Running Deep Learning Loop...")
        engine.process_batch(batch)
        engine.prune()
        
        print(f"🧪 Handing off to Diagnostic Suite...")
        score = tester.run(engine)
        
        if score >= 85:
            print("\033[92m✅ ENGINE STATUS: OPTIMAL. LEAN AND MEAN. MISSION ACCOMPLISHED.\033[0m\n")
            break
        else:
            print("\033[93m⚠️ ENGINE STATUS: SUB-OPTIMAL. RE-ENTERING TRAINING LOOP...\033[0m\n")
            
    print("💾 Engine shutdown. Final architecture validated.")
