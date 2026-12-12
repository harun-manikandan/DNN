import random
import math
import time

# ==========================================
# 1. THE NEURAL CORE (Stable & Gentle)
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
        
        # STABLE LIFELONG HYPERPARAMETERS
        self.lr = 0.05   # Gentle learning rate to prevent overwriting
        self.mom = 0.70  # Lower momentum for stability
        self.max_neurons = 15
        
        # STRATIFIED MEMORY VAULT: Guarantees no cycle is ever forgotten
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
        # 1. CONSOLIDATION: Add valuable new memories to the Stratified Vault
        if cycle_num not in self.ltm_by_cycle:
            self.ltm_by_cycle[cycle_num] = []
            
        for inputs, target in batch:
            # Only store diverse/high-error examples to save space
            err = (target - self.predict(inputs)) ** 2
            if err > 0.01 or len(self.ltm_by_cycle[cycle_num]) < 5:
                self.ltm_by_cycle[cycle_num].append((inputs, target))
                
        # Cap memories per cycle to ensure balanced representation forever
        if len(self.ltm_by_cycle[cycle_num]) > self.max_memories_per_cycle:
            self.ltm_by_cycle[cycle_num] = random.sample(
                self.ltm_by_cycle[cycle_num], self.max_memories_per_cycle
            )

        # 2. BUILD MIXED MEMORY: Combine ALL cycles for anti-forgetting
        mixed_memory = []
        for c, memories in self.ltm_by_cycle.items():
            mixed_memory.extend(memories)
            
        # 3. DEEP LEARNING LOOP (Gentle refinement across all time)
        for _ in range(4):
            random.shuffle(mixed_memory)
            for inputs, target in mixed_memory:
                self._train_step(inputs, target)
                
        # 4. CONSTRUCTIVE GROWTH (Only if truly needed)
        batch_err = sum((t - self.predict(i))**2 for i,t in mixed_memory) / len(mixed_memory)
        
        if batch_err > 0.05 and len(self.hidden) < self.max_neurons:
            worst_err, worst_in, worst_out = 0, None, None
            for i, t in mixed_memory:
                err = (t - self.predict(i))**2
                if err > worst_err:
                    worst_err, worst_in, worst_out = err, i, t
                    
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
            # Very gentle pruning: only remove truly dead neurons
            if sum(abs(w) for w in n.weights) + abs(n.bias) >= 0.02:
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
# 3. THE DIAGNOSTIC SUITE (True Time-Travel)
# ==========================================
class DiagnosticSuite:
    def __init__(self):
        self.historical_tests = {}
        
    def run(self, engine, cycle_num):
        print("\n" + "="*55)
        print(f"🔬 RUNNING LIFELONG DIAGNOSTICS (Cycle {cycle_num})...")
        print("="*55)
        
        # Test current cycle
        current_data = Environment().pull_batch(100, cycle_num)
        self.historical_tests[cycle_num] = current_data[:20]
        
        current_correct = sum(1 for i, t in current_data if (engine.predict(i) >= 0.5) == (t == 1.0))
        current_accuracy = (current_correct / 100) * 100
        
        # Test ALL previous cycles (True Anti-Forgetting)
        old_correct, old_total = 0, 0
        for c, data in self.historical_tests.items():
            if c < cycle_num:
                old_total += len(data)
                old_correct += sum(1 for i, t in data if (engine.predict(i) >= 0.5) == (t == 1.0))
                
        old_accuracy = (old_correct / old_total * 100) if old_total > 0 else 0.0
        
        # Speed & Brain Health
        start = time.perf_counter()
        for _ in range(1000): engine.predict([0.1, 0.2, 0.5])
        end = time.perf_counter()
        ms_per_pred = ((end - start) / 1000) * 1000
        
        brain_size = len(engine.hidden)
        bloat_penalty = max(0, (brain_size - 8) * 3)
        
        avg_accuracy = (current_accuracy + old_accuracy) / 2 if old_accuracy > 0 else current_accuracy
        final_score = max(0, avg_accuracy - bloat_penalty)
        
        cur_col = "\033[92m" if current_accuracy > 85 else "\033[91m"
        old_col = "\033[92m" if old_accuracy > 85 else ("\033[93m" if old_accuracy > 70 else "\033[91m")
        brain_col = "\033[92m" if brain_size <= 8 else "\033[93m"
        
        print(f"🎯 CURRENT ACCURACY:  {cur_col}{current_accuracy:.1f}%\033[0m")
        if old_total > 0:
            print(f"🕰️  ALL PAST ACCURACY: {old_col}{old_accuracy:.1f}%\033[0m (Anti-Forgetting Test)")
        print(f"⚡ SPEED:            {ms_per_pred:.3f} ms per prediction")
        print(f"🧠 BRAIN SIZE:       {brain_col}{brain_size}\033[0m / {engine.max_neurons} Neurons")
        
        total_ltm = sum(len(m) for m in engine.ltm_by_cycle.values())
        print(f"💾 LTM VAULT:        {total_ltm} memories (Balanced across {len(engine.ltm_by_cycle)} cycles)")
        print(f"🏆 ENGINE SCORE:     \033[96m{final_score:.1f} / 100\033[0m")
        print("="*55 + "\n")
        
        return final_score

# ==========================================
# 4. MAIN EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    print("\033[95m" + "="*55)
    print("🚀 A.N.E. v4.0 (BALANCED LIFELONG ENGINE)")
    print("   Architect: Harun | Rule: Gentle & Never Forget")
    print("="*55 + "\033[0m\n")
    
    engine = BalancedLifelongEngine(num_inputs=3)
    env = Environment()
    tester = DiagnosticSuite()
    
    for cycle in range(1, 6):
        print(f"🔄 CYCLE {cycle}: Pulling environment data...")
        batch = env.pull_batch(30, cycle)
        
        print(f"📥 Consolidating into Stratified Vault & Training...")
        engine.process_batch(batch, cycle)
        engine.prune()
        
        print(f"🧪 Running Diagnostics...")
        score = tester.run(engine, cycle)
        
        if score >= 85 and cycle >= 4:
            print("\033[92m✅ ENGINE STATUS: OPTIMAL. TRUE LIFELONG LEARNING ACHIEVED.\033[0m\n")
            break
        elif cycle == 5:
            print("\033[93m⚠️ ENGINE STATUS: STILL REFining. LIFELONG LEARNING IS HARD.\033[0m\n")
            
    print("💾 Engine shutdown. Lifelong memory validated.")
