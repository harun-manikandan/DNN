import random
import json
import os
import math

class DynamicNeuron:
    def __init__(self, id, num_inputs):
        self.id = id
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
        self.bias = random.uniform(-0.5, 0.5)
        self.active = True

    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        return max(0.0, z)  # ReLU Spark

    def learn(self, inputs, error_signal, learning_rate):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        derivative = 1.0 if z > 0 else 0.0
        
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * error_signal * inputs[i] * derivative
        self.bias += learning_rate * error_signal * derivative

    def is_dead(self):
        # Pruning logic: if all weights and bias are practically zero, it's useless
        total_magnitude = sum(abs(w) for w in self.weights) + abs(self.bias)
        return total_magnitude < 0.05

    def to_dict(self):
        return {"id": self.id, "weights": self.weights, "bias": self.bias, "active": self.active}

    @classmethod
    def from_dict(cls, data, num_inputs):
        neuron = cls(data["id"], num_inputs)
        neuron.weights = data["weights"]
        neuron.bias = data["bias"]
        neuron.active = data["active"]
        return neuron


class DynamicNetwork:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs
        self.neurons = [DynamicNeuron(id=1, num_inputs=num_inputs)]
        self.error_threshold = 0.05
        self.next_id = 2
        self.learning_rate = 0.8  # Slightly higher for faster real-world learning

    def predict(self, inputs):
        active_neurons = [n for n in self.neurons if n.active]
        if not active_neurons:
            return 0.0
        total_output = sum(n.fire(inputs) for n in active_neurons)
        return total_output / len(active_neurons)

    def adapt(self, inputs, target):
        prediction = self.predict(inputs)
        error = (prediction - target) ** 2
        
        if error > self.error_threshold:
            error_signal = (target - prediction)
            for n in self.neurons:
                if n.active:
                    n.learn(inputs, error_signal, self.learning_rate)
            
            new_prediction = self.predict(inputs)
            new_error = (new_prediction - target) ** 2
            
            if new_error > self.error_threshold:
                new_neuron = DynamicNeuron(id=self.next_id, num_inputs=self.num_inputs)
                self.neurons.append(new_neuron)
                self.next_id += 1
            return True # Changed
        return False # Stable

    def prune(self):
        initial_count = len(self.neurons)
        # Keep only neurons that are NOT dead
        self.neurons = [n for n in self.neurons if not n.is_dead()]
        pruned_count = initial_count - len(self.neurons)
        if pruned_count > 0:
            print(f"🧹 PRUNING: Removed {pruned_count} dead neuron(s) to save RAM.")

    def visualize_brain(self):
        print("\n" + "="*40)
        print("🧠 AGI BRAIN VISUALIZATION")
        print("="*40)
        print(f"Total Neurons Created: {self.next_id - 1}")
        print(f"Active Neurons: {len(self.neurons)}")
        print("-" * 40)
        for n in self.neurons:
            w_str = ", ".join([f"{w:.2f}" for w in n.weights])
            print(f"[Neuron {n.id}] Weights: [{w_str}] | Bias: {n.bias:.2f} | Active: {n.active}")
        print("="*40 + "\n")

    def save_brain(self, filename="brain.json"):
        brain_data = {
            "num_inputs": self.num_inputs,
            "next_id": self.next_id,
            "neurons": [n.to_dict() for n in self.neurons]
        }
        with open(filename, 'w') as f:
            json.dump(brain_data, f, indent=2)

    def load_brain(self, filename="brain.json"):
        if not os.path.exists(filename):
            return False
        with open(filename, 'r') as f:
            brain_data = json.load(f)
        self.num_inputs = brain_data["num_inputs"]
        self.next_id = brain_data["next_id"]
        self.neurons = [DynamicNeuron.from_dict(n_data, self.num_inputs) for n_data in brain_data["neurons"]]
        return True


# === THE REAL-WORLD TASK: THE CIRCLE PROBLEM ===
print("🚀 INITIATING REAL-WORLD AGI TRAINING: THE CIRCLE PROBLEM")
print("Goal: Learn to output 1.0 if (x,y) is inside a circle, else 0.0\n")

net = DynamicNetwork(num_inputs=2)
epochs = 30  # Number of training examples

for epoch in range(epochs):
    # Generate random x, y between -1.0 and 1.0
    x = random.uniform(-1.0, 1.0)
    y = random.uniform(-1.0, 1.0)
    inputs = [x, y]
    
    # Target: 1.0 if inside circle (radius 0.7), else 0.0
    target = 1.0 if (x**2 + y**2) < 0.49 else 0.0
    
    changed = net.adapt(inputs, target)
    
    # Prune every 10 epochs to keep the brain lean
    if epoch > 0 and epoch % 10 == 0:
        net.prune()
        
    if epoch % 10 == 0:
        active_count = len(net.neurons)
        print(f"Epoch {epoch:2d} | Active Neurons: {active_count:2d} | Example: x={x:.2f}, y={y:.2f} -> Target: {target}")

print("\n✅ TRAINING COMPLETE. FINALIZING BRAIN...\n")
net.prune() # Final cleanup
net.visualize_brain()
net.save_brain("circle_brain.json")
print("💾 AGI Brain saved to circle_brain.json")

# === TEST THE TRAINED BRAIN ===
print("\n🧪 TESTING THE TRAINED AGI ON NEW DATA:")
test_cases = [
    ([0.1, 0.1], 1.0, "Inside circle (should be ~1.0)"),
    ([0.9, 0.9], 0.0, "Outside circle (should be ~0.0)"),
    ([0.6, 0.6], 0.0, "Outside circle (should be ~0.0)"),
    ([0.0, 0.0], 1.0, "Center of circle (should be ~1.0)")
]

for inputs, target, description in test_cases:
    pred = net.predict(inputs)
    status = "✅ PASS" if abs(pred - target) < 0.3 else "❌ FAIL"
    print(f"{status} | Input: {inputs} | Pred: {pred:.2f} | Target: {target} | ({description})")
