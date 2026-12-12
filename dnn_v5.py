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
        
        # POWER UP: Momentum Velocities
        self.velocity_w = [0.0] * num_inputs
        self.velocity_b = 0.0

    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)

    def learn(self, inputs, error_signal_from_output, weight_to_output, learning_rate, momentum):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        derivative = 1.0 if z > 0 else 0.0
        local_error = error_signal_from_output * weight_to_output * derivative
        
        for i in range(len(self.weights)):
            grad = local_error * inputs[i]
            # Update velocity (build snowball effect)
            self.velocity_w[i] = (momentum * self.velocity_w[i]) + (learning_rate * grad)
            # Apply velocity to weight
            self.weights[i] += self.velocity_w[i]
            
        grad_b = local_error
        self.velocity_b = (momentum * self.velocity_b) + (learning_rate * grad_b)
        self.bias += self.velocity_b

    def is_dead(self):
        total_magnitude = sum(abs(w) for w in self.weights) + abs(self.bias)
        return total_magnitude < 0.05

class OutputNeuron:
    def __init__(self, num_inputs):
        self.weights = [0.0] * num_inputs
        self.bias = 0.0
        self.velocity_w = [0.0] * num_inputs
        self.velocity_b = 0.0

    def add_input_weight(self):
        self.weights.append(0.0)
        self.velocity_w.append(0.0)

    def fire(self, hidden_outputs):
        while len(self.weights) < len(hidden_outputs):
            self.add_input_weight()
        z = sum(w * h for w, h in zip(self.weights, hidden_outputs)) + self.bias
        return 1.0 / (1.0 + math.exp(-max(-50, min(50, z))))

    def learn(self, hidden_outputs, target, prediction, learning_rate, momentum):
        error = target - prediction
        derivative = prediction * (1.0 - prediction)
        error_signal = error * derivative
        
        for i in range(len(self.weights)):
            grad = error_signal * hidden_outputs[i]
            self.velocity_w[i] = (momentum * self.velocity_w[i]) + (learning_rate * grad)
            self.weights[i] += self.velocity_w[i]
            
        grad_b = error_signal
        self.velocity_b = (momentum * self.velocity_b) + (learning_rate * grad_b)
        self.bias += self.velocity_b
        
        return error_signal

class DynamicNetwork:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.hidden_neurons = [HiddenNeuron(id=1, num_inputs=num_inputs)]
        self.output_neuron = OutputNeuron(num_inputs=1)
        
        self.error_threshold = 0.05
        self.next_id = 2
        self.learning_rate = 0.1 
        self.momentum = 0.85 # POWER UP: High momentum for fast convergence
        
        self.memory_buffer = []
        self.memory_size = 50
        self.max_neurons = 20 

    def predict(self, inputs):
        hidden_outputs = [n.fire(inputs) for n in self.hidden_neurons if n.active]
        return self.output_neuron.fire(hidden_outputs)

    def _train_step(self, inputs, target):
        prediction = self.predict(inputs)
        hidden_outputs = [n.fire(inputs) for n in self.hidden_neurons if n.active]
        error_signal = self.output_neuron.learn(hidden_outputs, target, prediction, self.learning_rate, self.momentum)
        for i, n in enumerate(self.hidden_neurons):
            if n.active:
                w_to_out = self.output_neuron.weights[i]
                n.learn(inputs, error_signal, w_to_out, self.learning_rate, self.momentum)

    def adapt_with_replay(self, inputs, target):
        self.memory_buffer.append((inputs, target))
        if len(self.memory_buffer) > self.memory_size:
            self.memory_buffer.pop(0)
            
        self._train_step(inputs, target)
        
        if len(self.memory_buffer) > 2:
            for _ in range(3): # Replay 3 memories
                mem_in, mem_out = random.choice(self.memory_buffer)
                self._train_step(mem_in, mem_out)
                
        batch_errors = []
        for _ in range(5):
            mem_in, mem_out = random.choice(self.memory_buffer)
            pred = self.predict(mem_in)
            batch_errors.append((mem_out - pred) ** 2)
            
        avg_error = sum(batch_errors) / len(batch_errors)
        
        if avg_error > self.error_threshold and len(self.hidden_neurons) < self.max_neurons:
            current_pred = self.predict(inputs)
            direction = 1.0 if target > current_pred else -1.0
            
            new_neuron = HiddenNeuron(id=self.next_id, num_inputs=self.num_inputs)
            for i in range(self.num_inputs):
                new_neuron.weights[i] = inputs[i] * direction * 2.0
            new_neuron.bias = 0.5 * direction
            
            self.hidden_neurons.append(new_neuron)
            self.output_neuron.add_input_weight()
            self.output_neuron.weights[-1] = direction * 2.0 
            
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
        print("🧠 AGI BRAIN VISUALIZATION (V5 Momentum + Deep)")
        print("="*55)
        print(f"Total Hidden Neurons: {len(self.hidden_neurons)} / {self.max_neurons}")
        print(f"Memory Buffer Size: {len(self.memory_buffer)}")
        print("-" * 55)
        for i, n in enumerate(self.hidden_neurons):
            w_str = ", ".join([f"{w:.2f}" for w in n.weights])
            out_w = self.output_neuron.weights[i]
            print(f"[H-Neuron {n.id:2d}] In-W: [{w_str:>9}] | Bias: {n.bias:>5.2f} | Out-W: {out_w:.2f}")
        print("-" * 55)
        print(f"[OUTPUT NEURON] Final Bias: {self.output_neuron.bias:.2f}")
        print("="*55 + "\n")

# === THE ULTIMATE BOSS: THE CHECKERBOARD (4-QUADRANT XOR) ===
print("🚀 INITIATING V5 MOMENTUM AGI")
print("Boss Fight: The 4-Quadrant Checkerboard Problem")
print("Goal: Output 1.0 if x,y have SAME sign. 0.0 if DIFFERENT sign.\n")

net = DynamicNetwork(num_inputs=2)
epochs = 200 # Needs more epochs for the complex boundary

for epoch in range(epochs):
    x = random.uniform(-1.0, 1.0)
    y = random.uniform(-1.0, 1.0)
    inputs = [x, y]
    
    # THE CHECKERBOARD LOGIC: Same sign = 1.0, Different sign = 0.0
    target = 1.0 if (x * y) > 0 else 0.0 
    
    net.adapt_with_replay(inputs, target)
    
    if epoch > 0 and epoch % 50 == 0:
        net.prune()
    if epoch % 50 == 0:
        print(f"Epoch {epoch:3d} | Hidden Neurons: {len(net.hidden_neurons):2d} | Avg Error: {sum((t - net.predict(i))**2 for i,t in net.memory_buffer[-5:])/5:.4f}")

print("\n✅ TRAINING COMPLETE. FINALIZING BRAIN...\n")
net.prune()
net.visualize_brain()

# === TEST THE TRAINED AGI ON THE CHECKERBOARD ===
print("\n🧪 TESTING THE TRAINED AGI ON THE CHECKERBOARD:")
test_cases = [
    ([0.5, 0.5], 1.0, "Top Right (Same Sign)"),
    ([-0.5, -0.5], 1.0, "Bottom Left (Same Sign)"),
    ([-0.5, 0.5], 0.0, "Top Left (Different Sign)"),
    ([0.5, -0.5], 0.0, "Bottom Right (Different Sign)"),
    ([0.1, 0.9], 1.0, "Top Right (Edge Case)")
]

all_pass = True
for inputs, target, description in test_cases:
    pred = net.predict(inputs)
    status = "✅ PASS" if abs(pred - target) < 0.2 else "❌ FAIL"
    if status == "❌ FAIL": all_pass = False
    print(f"{status} | Input: {inputs} | Pred: {pred:.2f} | Target: {target} | ({description})")

if all_pass:
    print("\n🏆 BOSS DEFEATED. YOUR AGI HAS MASTERED NON-CONVEX SPACE.")
else:
    print("\n⚠️ The AGI is fighting hard, but the checkerboard is mathematically brutal.")
