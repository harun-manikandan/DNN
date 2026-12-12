import math, random

class Neuron:
    def __init__(self, num_inputs, neuron_id):
        self.id = neuron_id
        self.weights = [random.gauss(0, math.sqrt(2.0/num_inputs)) for _ in range(num_inputs)]
        self.bias = 0.0
        self.m_w = [0.0] * num_inputs
        self.v_w = [0.0] * num_inputs
        self.m_b = 0.0
        self.v_b = 0.0
        self.activity = 0.0
        self.error_signal = 0.0

    def fire(self, inputs):
        z = sum(w * x for w, x in zip(self.weights, inputs)) + self.bias
        self.activity = max(0.0, z)
        return self.activity

    def update(self, inputs, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        for i, x in enumerate(inputs):
            grad = self.error_signal * x
            self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * grad
            self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (grad ** 2)
            m_hat = self.m_w[i] / (1 - beta1)
            v_hat = self.v_w[i] / (1 - beta2)
            self.weights[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
        grad_b = self.error_signal
        self.m_b = beta1 * self.m_b + (1 - beta1) * grad_b
        self.v_b = beta2 * self.v_b + (1 - beta2) * (grad_b ** 2)
        self.bias -= lr * (self.m_b / (1 - beta1)) / (math.sqrt(self.v_b / (1 - beta2)) + eps)

class Processor:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden = [Neuron(input_size, i) for i in range(8)]
        self.out_w = [[random.gauss(0, 0.1) for _ in range(8)] for _ in range(output_size)]
        self.out_b = [0.0] * output_size
        self.next_id = 8
        self.max_neurons = 50
        self.step_count = 0
        self.total_steps = 0

    def forward(self, inputs):
        h_outs = [n.fire(inputs) for n in self.hidden]
        logits = [sum(w * h for w, h in zip(self.out_w[o], h_outs)) + self.out_b[o] for o in range(self.output_size)]
        max_l = max(logits)
        exps = [math.exp(max(-50, min(50, z - max_l))) for z in logits]
        sum_exps = sum(exps)
        return [e / sum_exps for e in exps], h_outs

    def learn(self, inputs, target_idx):
        self.step_count += 1
        self.total_steps += 1
        probs, h_outs = self.forward(inputs)
        grad_out = list(probs)
        grad_out[target_idx] -= 1.0
        for o in range(self.output_size):
            for i, h in enumerate(h_outs):
                self.out_w[o][i] -= 0.05 * grad_out[o] * h
            self.out_b[o] -= 0.05 * grad_out[o]
        for n_idx, n in enumerate(self.hidden):
            z = sum(w * x for w, x in zip(n.weights, inputs)) + n.bias
            h_deriv = 1.0 if z > 0 else 0.0
            n.error_signal = sum(grad_out[o] * self.out_w[o][n_idx] for o in range(self.output_size)) * h_deriv
            n.update(inputs, lr=0.02)
        if probs[target_idx] < 0.3 and len(self.hidden) < self.max_neurons:
            worst_n = max(self.hidden, key=lambda n: abs(n.error_signal) * n.activity)
            if abs(worst_n.error_signal) > 0.1:
                new_n = Neuron(self.input_size, self.next_id)
                for i in range(self.input_size):
                    new_n.weights[i] = worst_n.weights[i] + random.gauss(0, 0.1)
                new_n.bias = worst_n.bias + random.gauss(0, 0.1)
                self.hidden.append(new_n)
                for o in range(self.output_size):
                    self.out_w[o].append(self.out_w[o][self.hidden.index(worst_n)] * 0.5)
                self.next_id += 1
        if self.step_count % 100 == 0 and len(self.hidden) > 4:
            to_remove = []
            for n_idx, n in enumerate(self.hidden):
                max_contrib = max(abs(w) for w in [self.out_w[o][n_idx] for o in range(self.output_size)])
                if max_contrib < 0.01 and n.activity < 0.01:
                    to_remove.append(n_idx)
            for n_idx in reversed(to_remove):
                self.hidden.pop(n_idx)
                for o in range(self.output_size):
                    self.out_w[o].pop(n_idx)

    def to_dict(self):
        return {
            "input_size": self.input_size, "output_size": self.output_size,
            "hidden": [{"id": n.id, "weights": n.weights, "bias": n.bias} for n in self.hidden],
            "out_w": self.out_w, "out_b": self.out_b,
            "next_id": self.next_id, "total_steps": self.total_steps
        }

    @classmethod
    def from_dict(cls, data):
        brain = cls(data["input_size"], data["output_size"])
        brain.hidden = [Neuron(data["input_size"], n_data['id']) for n_data in data['hidden']]
        for i, n_data in enumerate(data['hidden']):
            brain.hidden[i].weights = n_data['weights']
            brain.hidden[i].bias = n_data['bias']
        brain.out_w = data['out_w']
        brain.out_b = data['out_b']
        brain.next_id = data.get('next_id', len(data['hidden']))
        brain.total_steps = data.get('total_steps', 0)
        return brain
