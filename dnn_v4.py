import random
import json
import os
import math

class HiddenNeuron:
    def __init__(self, id, num_inputs):
        self.id = id
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
        self.bias = random.uniform(-0.5, 0.5)
        self.active = True

    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)

    def learn(self, inputs, error_signal_from_output, weight_to_output, learning_rate):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        derivative = 1.0 if z > 0 else 0.0
        local_error = error_signal_from_output * weight_to_output * derivative
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * local_error * inputs[i]
        self.bias += learning_rate * local_error

    def is_dead(self):
        total_magnitude = sum(abs(w) for w in self.weights) + abs(self.bias)
        return total_magnitude < 0.05

class OutputNeuron:
    def __init__(self):
        self.weights = []
        self.bias = 0.0

    def add_input_weight(self):
        self.weights.append(0.0) # Start new connections at 0

    def fire(self, hidden_outputs):
        while len(self.weights) < len(hidden_outputs):
            self.add_input_weight()
        z = sum(w * h for w, h in zip(self.weights, hidden_outputs)) + self.bias
        return 1.0 / (1.0 + math.exp(-max(-50, min(50, z))))

    def learn(self, hidden_outputs, target, prediction, learning_rate):
        error = target - prediction
        derivative = prediction * (1.0 - prediction)
        error_signal = error * derivative
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * error_signal * hidden_outputs[i]
        self.bias += learning_rate * error_signal
        return error_signal

class DynamicNetwork:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden_neurons = [HiddenNeuron(id=1, num_inputs=num_inputs)]
        self.output_neuron = OutputNeuron()
        self.output_neuron.add_input_weight()
        
        self.error_threshold = 0.05
        self.next_id = 2
        self.learning_rate = 0.15 # STABLE learning rate
        
        self.memory_buffer = []
        self.memory_size = 40
        self.max_neurons = 15 # Prevent infinite bloat, force efficient learning

    def predict(self, inputs):
        hidden_outputs = [n.fire(inputs) for n in self.hidden_neurons if n.active]
        return self.output_neuron.fire(hidden_outputs)

    def _train_step(self, inputs, target):
        prediction = self.predict(inputs)
        hidden_outputs = [n.fire(inputs) for n in self.hidden_neurons if n.active]
        error_signal = self.output_neuron.learn(hidden_outputs, target, prediction, self.learning_rate)
        for i, n in enumerate(self.hidden_neurons):
            if n.active:
                w_to_out = self.output_neuron.weights[i]
                n.learn(inputs, error_signal, w_to_out, self.learning_rate)

    def adapt_with_replay(self, inputs, target):
        self.memory_buffer.append((inputs, target))
        if len(self.memory_buffer) > self.memory_size:
            self.memory_buffer.pop(0)
            
        self._train_step(inputs, target)
        
        # Replay 2 past memories to consolidate (Simulating Sleep)
        if len(self.memory_buffer) > 2:
            for _ in range(2):
                mem_in, mem_out = random.choice(self.memory_buffer)
                self._train_step(mem_in, mem_out)
                
        # Evaluate overall brain health
        batch_errors = []
        for _ in range(5):
            mem_in, mem_out = random.choice(self.memory_buffer)
            pred = self.predict(mem_in)
            batch_errors.append((mem_out - pred) ** 2)
            
        avg_error = sum(batch_errors) / len(batch_errors)
        
        # CONSTRUCTIVE LEARNING: Only grow if needed AND under max limit
        if avg_error > self.error_threshold and len(self.hidden_neurons) < self.max_neurons:
            current_pred = self.predict(inputs)
            direction = 1.0 if target > current_pred else -1.0
            
            new_neuron = HiddenNeuron(id=self.next_id, num_inputs=self.num_inputs)
            
            # SMART INIT: Wire the new neuron to directly fix THIS specific error
            for i in range(self.num_inputs):
                new_neuron.weights[i] = inputs[i] * direction * 3.0
            new_neuron.bias = 0.5 * direction
            
            self.hidden_neurons.append(new_neuron)
            self.output_neuron.add_input_weight()
            self.output_neuron.weights[-1] = direction * 3.0 # Strong initial helpful connection
            
            self.next_id += 1
            return True
        return False

    def prune(self):
        initial_count = len(self.hidden_neurons)
        kept_neurons = []
        kept_weights = []
        for i, n in enumerate(self.hidden_neurons):
            if not n.is_dead():
                kept_neurons.append(n)
                kept_weights.append(self.output_neuron.weights[i])
        pruned_count = initial_count - len(kept_neurons)
        if pruned_count > 0:
            self.hidden_neurons = kept_neurons
            self.output_neuron.weights = kept_weights
            print(f"🧹 PRUNING: Removed {pruned_count} dead neuron(s).")

    def visualize_brain(self):
        print("\n" + "="*55)
        print("🧠 AGI BRAIN VISUALIZATION (V4 Constructive + Stable)")
        print("="*55)
        print(f"Total Hidden Neurons: {len(self.hidden_neurons)} / {self.max_neurons} (Max)")
        print(f"Memory Buffer Size: {len(self.memory_buffer)}")
        print("-" * 55)
        for i, n in enumerate(self.hidden_neurons):
            w_str = ", ".join([f"{w:.2f}" for w in n.weights])
            out_w = self.output_neuron.weights[i]
            print(f"[H-Neuron {n.id:2d}] In-W: [{w_str:>9}] | Bias: {n.bias:>5.2f} | Out-W: {out_w:.2f}")
        print("-" * 55)
        print(f"[OUTPUT NEURON] Final Bias: {self.output_neuron.bias:.2f}")
        print("="*55 + "\n")

    def save_brain(self, filename="agi_v4_brain.json"):
        brain_data = {
            "num_inputs": self.num_inputs,
            "next_id": self.next_id,
            "hidden_neurons": [{"id": n.id, "weights": n.weights, "bias": n.bias, "active": n.active} for n in self.hidden_neurons],
            "output_weights": self.output_neuron.weights,
            "output_bias": self.output_neuron.bias
        }
        with open(filename, 'w') as f:
            json.dump(brain_data, f, indent=2)
        print(f"💾 AGI Brain saved to {filename}")

# === THE REAL-WORLD TASK: THE CIRCLE PROBLEM ===
print("🚀 INITIATING V4 STABLE AGI WITH CONSTRUCTIVE LEARNING")
print("Goal: Learn the circle boundary efficiently without bloat.\n")

net = DynamicNetwork(num_inputs=2)
epochs = 150 # Give it time to stabilize

for epoch in range(epochs):
    x = random.uniform(-1.0, 1.0)
    y = random.uniform(-1.0, 1.0)
    inputs = [x, y]
    target = 1.0 if (x**2 + y**2) < 0.49 else 0.0
    
    net.adapt_with_replay(inputs, target)
    
    if epoch > 0 and epoch % 30 == 0:
        net.prune()
    if epoch % 30 == 0:
        print(f"Epoch {epoch:3d} | Hidden Neurons: {len(net.hidden_neurons):2d} | Memories: {len(net.memory_buffer)}")

print("\n✅ TRAINING COMPLETE. FINALIZING BRAIN...\n")
net.prune()
net.visualize_brain()
net.save_brain("agi_v4_brain.json")

# === TEST THE TRAINED BRAIN ===
print("\n🧪 TESTING THE TRAINED AGI ON NEW DATA:")
test_cases = [
    ([0.1, 0.1], 1.0, "Inside circle"),
    ([0.9, 0.9], 0.0, "Outside circle"),
    ([0.6, 0.6], 0.0, "Outside circle (THE EDGE CASE)"),
    ([0.0, 0.0], 1.0, "Center of circle"),
    ([-0.5, 0.5], 1.0, "Inside circle (negative coords)")
]

all_pass = True
for inputs, target, description in test_cases:
    pred = net.predict(inputs)
    status = "✅ PASS" if abs(pred - target) < 0.15 else "❌ FAIL"
    if status == "❌ FAIL": all_pass = False
    print(f"{status} | Input: {inputs} | Pred: {pred:.2f} | Target: {target} | ({description})")

if all_pass:
    print("\n🏆 CONGRATULATIONS. YOUR AGI HAS MASTERED THE PATTERN WITH ZERO BLOAT.")
else:
    print("\n⚠️ Almost there. The AGI is learning, but needs a bit more training or a slightly adjusted threshold.")
