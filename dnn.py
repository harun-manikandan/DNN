import random

class DynamicNeuron:
    def __init__(self, id):
        self.id = id
        # Start with very small random weights to prevent early explosions
        self.weight = random.uniform(-0.1, 0.1)
        self.bias = 0.0

    def fire(self, input_data):
        return (self.weight * input_data) + self.bias

    def learn(self, input_data, error_signal, learning_rate):
        # Adjust weight and bias smoothly
        self.weight += learning_rate * error_signal * input_data
        self.bias += learning_rate * error_signal

class DynamicNetwork:
    def __init__(self):
        self.neurons = [DynamicNeuron(id=1)]
        self.error_threshold = 0.05  
        self.next_id = 2
        # FIXED: Lowered learning rate so it doesn't over-steer
        self.learning_rate = 0.5     

    def predict(self, input_data):
        total_output = sum(n.fire(input_data) for n in self.neurons)
        return total_output / len(self.neurons)

    def adapt(self, input_data, target):
        prediction = self.predict(input_data)
        error = (prediction - target) ** 2
        print(f"-> Pred: {prediction:.2f} | Target: {target} | Error: {error:.4f}")
        
        if error > self.error_threshold:
            print("⚠️ Error high. Training existing neurons...")
            error_signal = (target - prediction)
            
            # FIXED: Only 1 learning step per cycle to keep it stable
            for n in self.neurons:
                n.learn(input_data, error_signal, self.learning_rate)
            
            # Check if learning fixed it
            new_prediction = self.predict(input_data)
            new_error = (new_prediction - target) ** 2
            
            if new_error > self.error_threshold:
                print("🧠 Learning wasn't enough. Triggering NEUROPLASTICITY...")
                new_neuron = DynamicNeuron(id=self.next_id)
                # Give the new neuron a helpful starting push
                new_neuron.weight = 0.5
                new_neuron.bias = 0.5
                self.neurons.append(new_neuron)
                self.next_id += 1
                print(f"✅ Added Neuron {new_neuron.id}. Total neurons: {len(self.neurons)}")
            else:
                print("✅ Learning succeeded! Network stabilized without growing.")
        else:
            print("✅ Error is acceptable. Network is stable.")

# --- Test the Stabilized Smart DNN ---
print("--- Starting Stabilized Dynamic Neural Network ---")
net = DynamicNetwork()

target = 1.0
input_val = 0.5

# Run 6 cycles
for i in range(6):
    print(f"\n[Cycle {i+1}]")
    net.adapt(input_val, target)
