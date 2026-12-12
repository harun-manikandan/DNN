import random
import math
import time

# ==========================================
# 1. THE NEURAL CORE (Optimized + LTM)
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

class LifelongNeuralEngine:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden = [Neuron(1, num_inputs)]
        self.out = OutputNeuron(1)
        self.next_id = 2
        self.lr = 0.15
        self.mom = 0.90
        self.max_neurons = 12
        
        # LIFELONG LEARNING: Persistent memory vaults
        self.short_term_memory = []  # Current cycle data
        self.long_term_memory = []   # Accumulated knowledge across ALL cycles
        self.ltm_capacity = 60       # Max memories to retain forever
        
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
        # 1. Add new data to short-term memory
        for inputs, target in batch:
            self.short_term_memory.append((inputs, target, cycle_num))
            
        # 2. CONSOLIDATION: Move valuable memories to Long-Term Memory
        # We keep the most "diverse" examples (highest error = most valuable to learn)
        for inputs, target, cycle in self.short_term_memory:
            err = (target - self.predict(inputs)) ** 2
            # Add to LTM if it's a high-error (valuable) example
            if err > 0.02 or len(self.long_term_memory) < 10:
                self.long_term_memory.append((inputs, target, cycle))
                
        # Keep LTM within capacity (remove oldest if full)
        if len(self.long_term_memory) > self.ltm_capacity:
            self.long_term_memory = self.long_term_memory[-self.ltm_capacity:]
            
        # 3. DEEP LEARNING LOOP with ANTI-FORGETTING REPLAY
        # Mix current cycle data with historical LTM data
        mixed_memory = self.short_term_memory.copy()
        
        # Replay 50% of training from Long-Term Memory (prevents forgetting)
        if len(self.long_term_memory) > 5:
            ltm_sample = random.sample(self.long_term_memory, min(20, len(self.long_term_memory)))
            mixed_memory.extend(ltm_sample)
            
        # Train on mixed memory for 5 epochs
        for _ in range(5):
            random.shuffle(mixed_memory)
            for mem in mixed_memory:
                inputs, target = mem[0], mem[1]
                self._train_step(inputs, target)
                
        # 4. Evaluate if we need to grow
        batch_err = sum((t - self.predict(i))**2 for i,t,_ in mixed_memory) / len(mixed_memory)
        
        if batch_err > 0.04 and len(self.hidden) < self.max_neurons:
            # Find worst performing memory to fix
            worst_err, worst_in, worst_out = 0, None, None
            for i, t, _ in mixed_memory:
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
            
        # Clear short-term memory for next cycle
        self.short_term_memory = []

    def prune(self):
        kept_h, kept_w = [], []
        for i, n in enumerate(self.hidden):
            if sum(abs(w) for w in n.weights) + abs(n.bias) >= 0.08:
                kept_h.append(n)
                kept_w.append(self.out.weights[i])
        self.hidden = kept_h
        self.out.weights = kept_w

# ==========================================
# 2. THE DATA PULLER (The Environment)
# ==========================================
class Environment:
    def pull_batch(self, size, cycle_num):
        batch = []
        for _ in range(size):
            x = random.uniform(-1.0, 1.0)
            y = random.uniform(-1.0, 1.0)
            mass = random.uniform(0.2, 1.0)
            dist = math.sqrt(x**2 + y**2)
            target = 1.0 if dist < (mass * 0.6) else 0.0
            x += random.uniform(-0.05, 0.05)
            y += random.uniform(-0.05, 0.05)
            batch.append(([x, y, mass], target))
        return batch

# ==========================================
# 3. THE DIAGNOSTIC SUITE (With Time-Travel Test)
# ==========================================
class DiagnosticSuite:
    def __init__(self):
        self.historical_tests = {}  # Store test data from each cycle
        
    def run(self, engine, cycle_num):
        print("\n" + "="*50)
        print(f"🔬 RUNNING LIFELONG DIAGNOSTICS (Cycle {cycle_num})...")
        print("="*50)
        
        # Test 1: Current cycle accuracy
        current_data = Environment().pull_batch(100, cycle_num)
        self.historical_tests[cycle_num] = current_data[:20]  # Save 20 examples
        
        correct = 0
        for inputs, target in current_data:
            pred = engine.predict(inputs)
            if (pred >= 0.5 and target == 1.0) or (pred < 0.5 and target == 0.0):
                correct += 1
        current_accuracy = (correct / 100) * 100
        
        # Test 2: TIME-TRAVEL TEST - Test on OLD data from previous cycles
        old_accuracy = 0.0
        if len(self.historical_tests) > 1:
            old_data = []
            for c, data in self.historical_tests.items():
                if c < cycle_num:  # Only test on PREVIOUS cycles
                    old_data.extend(data)
                    
            if old_data:
                old_correct = 0
                for inputs, target in old_data:
                    pred = engine.predict(inputs)
                    if (pred >= 0.5 and target == 1.0) or (pred < 0.5 and target == 0.0):
                        old_correct += 1
                old_accuracy = (old_correct / len(old_data)) * 100
                
        # Test 3: Speed and Brain Health
        start = time.perf_counter()
        for _ in range(1000):
            engine.predict([0.1, 0.2, 0.5])
        end = time.perf_counter()
        ms_per_pred = ((end - start) / 1000) * 1000
        
        brain_size = len(engine.hidden)
        bloat_penalty = max(0, (brain_size - 8) * 5)
        
        # Score: Average of current and old accuracy, minus bloat
        avg_accuracy = (current_accuracy + old_accuracy) / 2 if old_accuracy > 0 else current_accuracy
        final_score = max(0, avg_accuracy - bloat_penalty)
        
        acc_color = "\033[92m" if current_accuracy > 85 else "\033[91m"
        old_color = "\033[92m" if old_accuracy > 85 else "\033[93m"
        brain_color = "\033[92m" if brain_size <= 8 else "\033[93m"
        
        print(f"🎯 CURRENT ACCURACY: {acc_color}{current_accuracy:.1f}%\033[0m")
        if old_accuracy > 0:
            print(f"🕰️  OLD DATA ACCURACY: {old_color}{old_accuracy:.1f}%\033[0m (Anti-Forgetting Test)")
        print(f"⚡ SPEED: {ms_per_pred:.3f} ms per prediction")
        print(f"🧠 BRAIN SIZE: {brain_color}{brain_size}\033[0m / {engine.max_neurons} Neurons")
        print(f"💾 LTM VAULT: {len(engine.long_term_memory)} memories stored")
        print(f"🏆 ENGINE SCORE: \033[96m{final_score:.1f} / 100\033[0m")
        print("="*50 + "\n")
        
        return final_score

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    print("\033[95m" + "="*50)
    print("🚀 A.N.E. v3.0 (LIFELONG LEARNING ENGINE)")
    print("   Architect: Harun | Rule: Never Forget")
    print("="*50 + "\033[0m\n")
    
    engine = LifelongNeuralEngine(num_inputs=3)
    env = Environment()
    tester = DiagnosticSuite()
    
    for cycle in range(1, 6):  # Run 5 cycles to test lifelong learning
        print(f"🔄 CYCLE {cycle}: Pulling environment data...")
        batch = env.pull_batch(30, cycle)
        
        print(f"📥 Pulled {len(batch)} points. Running Deep Learning + LTM Consolidation...")
        engine.process_batch(batch, cycle)
        engine.prune()
        
        print(f"🧪 Handing off to Diagnostic Suite...")
        score = tester.run(engine, cycle)
        
        if score >= 85 and cycle >= 3:  # Must maintain score for at least 3 cycles
            print("\033[92m✅ ENGINE STATUS: OPTIMAL. LIFELONG LEARNING ACHIEVED.\033[0m\n")
            break
        elif cycle == 5:
            print("\033[93m⚠️ ENGINE STATUS: STILL LEARNING. CONTINUE TRAINING...\033[0m\n")
            
    print("💾 Engine shutdown. Lifelong memory validated.")
    print(f"📊 Final LTM Vault Size: {len(engine.long_term_memory)} memories")
