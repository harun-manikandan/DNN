import random
import json
import os

class DynamicNeuron:
    def __init__(self, id, num_inputs):
        self.id = id
        # A list of weights, one for each input
        self.weights = [random.uniform(-0.1, 0.1) for _ in range(num_inputs)]
        self.bias = 0.0
        self.active = True

    def fire(self, inputs):
        # 1. Calculate weighted sum + bias
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        # 2. Apply ReLU "Spark" (The Spark: if z < 0, output 0. Else, output z)
        return max(0.0, z)

    def learn(self, inputs, error_signal, learning_rate):
        # ReLU derivative: only learn if the neuron was "sparked" (z > 0)
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        derivative = 1.0 if z > 0 else 0.0
        
        # Adjust weights and bias based on the error signal and derivative
        for i in range(len(self.weights)):
            self.weights[i] += learning_rate * error_signal * inputs[i] * derivative
        self.bias += learning_rate * error_signal * derivative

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
        self.learning_rate = 0.5

    def predict(self, inputs):
        total_output = sum(n.fire(inputs) for n in self.neurons if n.active)
        return total_output / len([n for n in self.neurons if n.active])

    def adapt(self, inputs, target):
        prediction = self.predict(inputs)
        error = (prediction - target) ** 2
        print(f"-> Pred: {prediction:.2f} | Target: {target} | Error: {error:.4f}")
        
        if error > self.error_threshold:
            print("⚠️ Error high. Training existing neurons...")
            error_signal = (target - prediction)
            
            # 1 Learning step
            for n in self.neurons:
                if n.active:
                    n.learn(inputs, error_signal, self.learning_rate)
            
            new_prediction = self.predict(inputs)
            new_error = (new_prediction - target) ** 2
            
            if new_error > self.error_threshold:
                print("🧠 Learning wasn't enough. Triggering NEUROPLASTICITY...")
                new_neuron = DynamicNeuron(id=self.next_id, num_inputs=self.num_inputs)
                # Smart init for new neuron
                new_neuron.weights = [0.5] * self.num_inputs
                new_neuron.bias = 0.5
                self.neurons.append(new_neuron)
                self.next_id += 1
                print(f"✅ Added Neuron {new_neuron.id}. Total neurons: {len(self.neurons)}")
            else:
                print("✅ Learning succeeded! Network stabilized.")
        else:
            print("✅ Error is acceptable. Network is stable.")

    def save_brain(self, filename="brain.json"):
        brain_data = {
            "num_inputs": self.num_inputs,
            "next_id": self.next_id,
            "neurons": [n.to_dict() for n in self.neurons]
        }
        with open(filename, 'w') as f:
            json.dump(brain_data, f, indent=2)
        print(f"💾 Brain saved to {filename}")

    def load_brain(self, filename="brain.json"):
        if not os.path.exists(filename):
            print("⚠️ No saved brain found. Starting fresh.")
            return False
            
        with open(filename, 'r') as f:
            brain_data = json.load(f)
            
        self.num_inputs = brain_data["num_inputs"]
        self.next_id = brain_data["next_id"]
        self.neurons = [DynamicNeuron.from_dict(n_data, self.num_inputs) for n_data in brain_data["neurons"]]
        print(f"🧠 Brain loaded from {filename}. Neurons: {len(self.neurons)}")
        return True


# --- THE ULTIMATE TEST ---
print("=== PHASE 1: TRAINING & SAVING ===")
net = DynamicNetwork(num_inputs=2) # Now accepts 2 inputs!
target = 1.0
input_data = [0.5, 0.8] # Complex multi-input data

for i in range(4):
    print(f"\n[Cycle {i+1}]")
    net.adapt(input_data, target)

# Save the brain!
net.save_brain("brain.json")

print("\n=== PHASE 2: SIMULATING A RESTART ===")
print("Imagine you closed Termux and came back the next day...")
new_net = DynamicNetwork(num_inputs=2)
new_net.load_brain("brain.json")

print("\nTesting loaded brain with SAME input:")
new_net.adapt(input_data, target)

print("\nTesting loaded brain with NEW input [0.2, 0.2]:")
new_net.adapt([0.2, 0.2], target)
